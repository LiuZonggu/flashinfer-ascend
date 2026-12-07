"""Independent FP64 CPU reference and deterministic inputs for the fused update.

The golden mirrors the device contract exactly: per-sequence causal 4-tap
convolution over the gathered QKV columns, optional SiLU, beta extraction and
the paged/speculative conv-state rewrite. ``verify_mutation`` compares the
three caller-owned buffers after the single in-place device call.
"""

from .operator import CONV_WIDTH, HISTORY

# y, beta, conv_state; the two copies are exact bf16 round trips.
TOLERANCES = ((0.02, 0.02), (0, 0), (0, 0))


def golden(torch, packed_qkv, conv_state, weight, query_start_loc,
           conv_state_indices, num_accepted_tokens, *, num_tokens,
           max_chunk_len, use_silu, null_block_id):
    tp, capacity, packed_width = packed_qkv.shape
    blocks, slots, dim = conv_state.shape
    rank_width = dim // (3 * tp)
    rank_heads = packed_width - 3 * rank_width
    packed = packed_qkv.double()
    taps = weight.double()
    state = conv_state.double().clone()
    y = torch.zeros((num_tokens, dim), dtype=torch.float64)
    beta = torch.zeros((num_tokens, tp * rank_heads), dtype=torch.float64)
    starts = [int(value) for value in query_start_loc.tolist()]
    for seq in range(len(starts) - 1):
        start, end = starts[seq], starts[seq + 1]
        length = end - start
        if length <= 0:
            continue
        block = int(conv_state_indices[seq]) if conv_state_indices is not None else seq
        if conv_state_indices is not None and null_block_id >= 0 and block == null_block_id:
            continue
        offset = 0
        if num_accepted_tokens is not None:
            offset = min(max(int(num_accepted_tokens[seq]) - 1, 0), slots - HISTORY)
        history = state[block, offset:offset + HISTORY].clone()
        columns = torch.zeros((length, dim), dtype=torch.float64)
        for panel in range(3):
            for rank in range(tp):
                base = panel * tp * rank_width + rank * rank_width
                columns[:, base:base + rank_width] = packed[
                    rank, start:end, panel * rank_width:(panel + 1) * rank_width]
        tokens = torch.cat((history, columns), dim=0)
        conv = sum(tokens[tap:tap + length] * taps[tap] for tap in range(CONV_WIDTH))
        y[start:end] = conv * torch.sigmoid(conv) if use_silu else conv
        for rank in range(tp):
            beta[start:end, rank * rank_heads:(rank + 1) * rank_heads] = packed[
                rank, start:end, 3 * rank_width:3 * rank_width + rank_heads]
        if (num_accepted_tokens is not None and offset + 2 + length <= slots):
            state[block, offset:offset + 2 + length] = tokens[1:1 + 2 + length]
        else:
            state[block, offset:offset + HISTORY] = tokens[-HISTORY:]
    return y, beta, state


def make_cpu_inputs(torch, *, seed=20261205, tp=2, capacity=6, blocks=2,
           slots=6, rank_width=32, rank_heads=8, lengths=(1, 2),
           max_chunk_len=4, use_silu=True, use_indices=False,
           null_block_id=-1, use_accepted=False, accepted=()):
    dim = 3 * tp * rank_width
    packed_width = 3 * rank_width + rank_heads
    tokens = sum(lengths)
    assert tokens <= capacity and max(lengths) <= max_chunk_len
    rng = torch.Generator().manual_seed(seed)
    packed = torch.randn((tp, capacity, packed_width), generator=rng).bfloat16()
    state = torch.randn((blocks, slots, dim), generator=rng).bfloat16()
    weight = torch.randn((CONV_WIDTH, dim), generator=rng).bfloat16()
    prefix = [0]
    for length in lengths:
        prefix.append(prefix[-1] + length)
    query_start_loc = torch.tensor(prefix, dtype=torch.int32)
    indices = None
    if use_indices:
        values = [(seq + 1) % blocks for seq in range(len(lengths))]
        if null_block_id >= 0:
            values[0] = null_block_id
        indices = torch.tensor(values, dtype=torch.int32)
    accepted_tokens = None
    if use_accepted:
        values = list(accepted) if accepted else [2] * len(lengths)
        assert len(values) == len(lengths)
        accepted_tokens = torch.tensor(values, dtype=torch.int32)
    reference_y, reference_beta, reference_state = golden(
        torch, packed, state, weight, query_start_loc, indices, accepted_tokens,
        num_tokens=tokens, max_chunk_len=max_chunk_len, use_silu=use_silu,
        null_block_id=null_block_id)
    y = torch.zeros((tokens, dim), dtype=torch.bfloat16)
    beta = torch.zeros((tokens, tp * rank_heads), dtype=torch.bfloat16)
    args = (packed, state, weight, query_start_loc, y, beta)
    options = dict(
        conv_state_indices=indices,
        num_accepted_tokens=accepted_tokens,
        num_tokens=tokens, max_chunk_len=max_chunk_len, use_silu=use_silu,
        null_block_id=null_block_id,
    )
    expected = (reference_y.bfloat16(), reference_beta.bfloat16(), reference_state.bfloat16())
    return args, options, expected


def sample(torch, torch_npu, **configuration):
    """Framework hook: the same deterministic inputs on the NPU device."""
    del torch_npu  # Only the tensors move; the golden stays on the CPU.
    args, options, expected = make_cpu_inputs(torch, **configuration)
    return (
        tuple(tensor.npu() for tensor in args),
        {name: value.npu() if isinstance(value, torch.Tensor) else value
         for name, value in options.items()},
        expected,
    )


def verify_mutation(torch, args, expected):
    packed_qkv, conv_state, weight, query_start_loc, y, beta = args
    del packed_qkv, weight, query_start_loc
    errors = []
    for actual, reference, (atol, rtol) in zip((y, beta, conv_state), expected, TOLERANCES):
        actual = actual.cpu().double()
        reference = reference.double()
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
        errors.append(float((actual - reference).abs().max()) if actual.numel() else 0.0)
    return errors


CASE_PARAMETERS = (
    # Mixed chunk lengths through the generic path.
    dict(seed=11, lengths=(1, 2), max_chunk_len=4),
    # len == max_chunk_len == 4 selects the unrolled 4-token specialization.
    dict(seed=13, tp=2, capacity=10, blocks=2, slots=8, rank_width=64,
         rank_heads=12, lengths=(4, 4), max_chunk_len=4),
    # max_chunk_len == 8 keeps one 8-token row and one shorter row.
    dict(seed=17, capacity=14, blocks=2, slots=10, rank_width=48,
         rank_heads=10, lengths=(8, 3), max_chunk_len=8),
    # Speculative rewrite starting at num_accepted_tokens - 1.
    dict(seed=19, capacity=10, blocks=2, slots=12, lengths=(4, 3),
         max_chunk_len=4, use_accepted=True, accepted=(2, 4)),
    # The speculative offset cannot hold 2 + len rows; fall back to 3 rows.
    dict(seed=23, capacity=10, blocks=2, slots=6, lengths=(4, 3),
         max_chunk_len=4, use_accepted=True, accepted=(2, 2)),
    # Paged state with a null block that must be skipped entirely.
    dict(seed=29, capacity=8, blocks=4, slots=8, lengths=(2, 2, 1),
         max_chunk_len=4, use_indices=True, null_block_id=0),
    # Paged state without a null block.
    dict(seed=31, capacity=8, blocks=3, slots=8, lengths=(3, 2),
         max_chunk_len=4, use_indices=True),
    # No activation.
    dict(seed=37, capacity=6, lengths=(3,), max_chunk_len=4, use_silu=False),
    # Single rank: dim == 3 * rank_width.
    dict(seed=41, tp=1, capacity=6, blocks=2, slots=6, rank_width=32,
         rank_heads=4, lengths=(3, 2), max_chunk_len=4),
    # rank_heads > 16 exercises the padded 32-byte beta staging row.
    dict(seed=43, capacity=8, rank_heads=20, lengths=(2, 3), max_chunk_len=4),
    # The maximum rank panel (768 columns) keeps one sub-tile per panel.
    dict(seed=47, tp=1, capacity=4, blocks=2, slots=6, rank_width=768,
         rank_heads=16, lengths=(2,), max_chunk_len=4),
    # Six single-token sequences spread more sub-tiles than active cores.
    dict(seed=53, capacity=6, lengths=(1, 1, 1, 1, 1, 1), max_chunk_len=1),
)
