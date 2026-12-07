"""Public entry for the fused causal Conv1d update."""


def causal_conv1d_update_fused(
    packed_qkv, conv_state, weight, query_start_loc, y, beta,
    conv_state_indices=None, num_accepted_tokens=None, *,
    num_tokens, max_chunk_len=8, use_silu=True, null_block_id=-1,
    backend="auto", kernel_id=None,
) -> None:
    """Apply a 4-tap causal depthwise Conv1d update to packed QKV rows.

    ``packed_qkv[tp, capacity, 3 * rank_width + rank_heads]`` and
    ``conv_state[blocks, state_slots, dim]`` are BF16; ``weight[4, dim]`` is
    BF16; ``query_start_loc[B + 1]``, ``conv_state_indices[B]`` and
    ``num_accepted_tokens[B]`` are INT32. ``y[num_tokens, dim]`` and
    ``beta[num_tokens, tp * rank_heads]`` are caller-allocated BF16 outputs.
    The kernel writes ``y`` and ``beta`` and updates ``conv_state`` in place;
    all three buffers are mutated. Every ``query_start_loc`` difference must
    be at most ``max_chunk_len``. ``conv_state_indices`` selects a paged state
    block per sequence, and entries equal to a nonnegative ``null_block_id``
    are skipped. Eager AOT-only and not graph capturable.
    """
    import torch

    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    torch.ops.flashinfer.causal_conv1d_update_fused(
        packed_qkv, conv_state, weight, query_start_loc, y, beta,
        conv_state_indices, num_accepted_tokens,
        num_tokens=num_tokens, max_chunk_len=max_chunk_len, use_silu=use_silu,
        null_block_id=null_block_id,
        backend=getattr(backend, "value", backend), kernel_id=kernel_id,
    )
