"""CPU-only contract, tiling and golden self-checks for the fused Conv1d update."""

import math

import pytest
import torch

from flashinfer.operators.attention.causal_conv1d_update_fused import cases
from flashinfer.operators.attention.causal_conv1d_update_fused.operator import (
    CONV_WIDTH,
    HISTORY,
    MAX_CHUNK_LEN,
    TENSOR_NAMES,
    infer,
)
from flashinfer.ascendc.attention.causal_conv1d_update_fused.runner import (
    UB_BYTES,
    choose_sub_tile,
)


def arguments(**changes):
    tp, capacity, packed_width = 2, 6, 104
    slots, dim = 6, 192
    tokens = 3
    values = {
        "packed_qkv": torch.zeros((tp, capacity, packed_width), dtype=torch.bfloat16),
        "conv_state": torch.zeros((2, slots, dim), dtype=torch.bfloat16),
        "weight": torch.zeros((CONV_WIDTH, dim), dtype=torch.bfloat16),
        "query_start_loc": torch.tensor([0, 1, 3], dtype=torch.int32),
        "conv_state_indices": None,
        "num_accepted_tokens": None,
        "y": torch.zeros((tokens, dim), dtype=torch.bfloat16),
        "beta": torch.zeros((tokens, 2 * 8), dtype=torch.bfloat16),
        "num_tokens": tokens,
        "max_chunk_len": 4,
        "use_silu": True,
        "null_block_id": -1,
    }
    values.update(changes)
    return values


def test_infer_derives_no_fresh_outputs_and_keeps_attribute_order():
    values = arguments()
    invocation = infer(values, None)
    assert invocation.outputs == ()
    assert all(actual is values[name] for actual, name in zip(invocation.inputs, TENSOR_NAMES))
    assert invocation.attributes == {
        "num_tokens": 3, "max_chunk_len": 4, "use_silu": True, "null_block_id": -1,
    }
    assert invocation.inference.compute_dtype == "bfloat16"


@pytest.mark.parametrize("change", (
    {"packed_qkv": torch.zeros((2, 6, 105), dtype=torch.bfloat16)},  # odd rank_heads
    {"conv_state": torch.zeros((2, 6, 193), dtype=torch.bfloat16)},  # dim % (3*tp)
    {"conv_state": torch.zeros((2, 2, 192), dtype=torch.bfloat16)},  # slots < 3
    {"weight": torch.zeros((3, 192), dtype=torch.bfloat16)},
    {"query_start_loc": torch.tensor([0], dtype=torch.int32)},  # B must be >= 1
    {"beta": torch.zeros((3, 15), dtype=torch.bfloat16)},
    {"y": torch.zeros((4, 192), dtype=torch.bfloat16)},
    {"num_tokens": 7},
    {"num_tokens": 3.0},
    {"max_chunk_len": 0},
    {"max_chunk_len": MAX_CHUNK_LEN + 1},
    {"use_silu": 1},
    {"null_block_id": 0},  # requires conv_state_indices
    {"packed_qkv": torch.zeros((2, 6, 104), dtype=torch.float16)},
    {"query_start_loc": torch.tensor([0, 1, 3], dtype=torch.int64)},
))
def test_invalid_metadata_is_rejected(change):
    with pytest.raises(ValueError):
        infer(arguments(**change), None)


def test_strided_storage_is_rejected():
    values = arguments()
    layouts = {name: "ND" for name in TENSOR_NAMES}
    layouts["conv_state"] = "strided"
    with pytest.raises(ValueError, match="ND"):
        infer(values, layouts)


def test_sub_tile_keeps_two_slots_and_beta_inside_ub():
    assert choose_sub_tile(2, 192, 104, 4) == 32
    assert choose_sub_tile(1, 3 * 768, 3 * 768 + 16, 4) == 768
    assert choose_sub_tile(1, 3 * 32, 3 * 32 + 4, 64) == 32
    # (7 + 2 * 255) rows per slot no longer fit two slots plus beta in 224 KiB.
    assert choose_sub_tile(1, 3 * 32, 3 * 32 + 4, MAX_CHUNK_LEN) is None
    assert 2 * (7 + 2 * 255) * 128 * 2 > UB_BYTES
    assert choose_sub_tile(2, 190, 100, 4) is None  # dim not divisible by 3 * tp


def test_case_matrix_covers_the_declared_paths():
    parameters = cases.CASE_PARAMETERS
    assert any(case.get("lengths") and max(case["lengths"]) == 4 and case["max_chunk_len"] == 4
               for case in parameters)
    assert any(case["max_chunk_len"] == 8 for case in parameters)
    assert any(case.get("use_accepted") for case in parameters)
    assert any(case.get("use_indices") and case.get("null_block_id", -1) >= 0
               for case in parameters)
    assert any(case.get("use_silu") is False for case in parameters)
    assert any(case.get("tp") == 1 for case in parameters)
    assert any(case.get("rank_width") == 768 for case in parameters)
    for case in parameters:
        assert max(case["lengths"]) <= case.get("max_chunk_len", 8)


def _naive(torch, packed, state, weight, qsl, indices, accepted, *, num_tokens,
           use_silu, null_block_id):
    tp, _, packed_width = packed.shape
    _, slots, dim = state.shape
    rank_width = dim // (3 * tp)
    rank_heads = packed_width - 3 * rank_width
    taps = weight.tolist()
    blocks = state.tolist()
    panels = packed.tolist()
    starts = qsl.tolist()
    y = [[0.0] * dim for _ in range(num_tokens)]
    beta = [[0.0] * (tp * rank_heads) for _ in range(num_tokens)]
    for seq in range(len(starts) - 1):
        start, end = starts[seq], starts[seq + 1]
        if end <= start:
            continue
        block = indices[seq] if indices is not None else seq
        if indices is not None and null_block_id >= 0 and block == null_block_id:
            continue
        offset = 0
        if accepted is not None:
            offset = min(max(accepted[seq] - 1, 0), slots - HISTORY)
        token_rows = [blocks[block][offset + row] for row in range(HISTORY)]
        for token in range(start, end):
            row = []
            for panel in range(3):
                for rank in range(tp):
                    row.extend(panels[rank][token][panel * rank_width:(panel + 1) * rank_width])
            token_rows.append(row)
        for step in range(end - start):
            out = []
            for column in range(dim):
                acc = sum(taps[tap][column] * token_rows[step + tap][column]
                          for tap in range(CONV_WIDTH))
                out.append(acc / (1.0 + math.exp(-acc)) if use_silu else acc)
            y[start + step] = out
            for rank in range(tp):
                beta[start + step][rank * rank_heads:(rank + 1) * rank_heads] = \
                    panels[rank][start + step][3 * rank_width:3 * rank_width + rank_heads]
        if accepted is not None and offset + 2 + (end - start) <= slots:
            rows = token_rows[1:]
        else:
            rows = token_rows[-HISTORY:]
        for index, row in enumerate(rows):
            blocks[block][offset + index] = row
    return y, beta, blocks


def test_golden_matches_an_independent_naive_oracle():
    configurations = (
        dict(seed=71, lengths=(1, 2), max_chunk_len=4),
        dict(seed=73, capacity=10, blocks=2, slots=12, lengths=(4, 3),
             max_chunk_len=4, use_accepted=True, accepted=(2, 4)),
        dict(seed=79, capacity=8, blocks=4, slots=8, lengths=(2, 2, 1),
             max_chunk_len=4, use_indices=True, null_block_id=0),
        dict(seed=83, capacity=6, lengths=(3,), max_chunk_len=4, use_silu=False),
    )
    for configuration in configurations:
        args, options, expected = cases.make_cpu_inputs(torch, **configuration)
        packed, state, weight, qsl, _, _ = args
        y_ref, beta_ref, state_ref = expected
        y, beta, blocks = _naive(
            torch, packed, state, weight, qsl,
            options["conv_state_indices"].to(torch.int64).tolist()
            if options["conv_state_indices"] is not None else None,
            options["num_accepted_tokens"].tolist()
            if options["num_accepted_tokens"] is not None else None,
            num_tokens=options["num_tokens"], use_silu=options["use_silu"],
            null_block_id=options["null_block_id"])
        torch.testing.assert_close(y_ref.double(), torch.tensor(y, dtype=torch.float64),
                                   atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(beta_ref.double(), torch.tensor(beta, dtype=torch.float64),
                                   atol=0, rtol=0)
        torch.testing.assert_close(state_ref.double(), torch.tensor(blocks).bfloat16().double(),
                                   atol=0, rtol=0)


def test_speculative_write_starts_at_the_accepted_offset():
    configuration = dict(seed=89, capacity=10, blocks=2, slots=12, lengths=(3,),
                         max_chunk_len=4, use_accepted=True, accepted=(4,))
    args, _, expected = cases.make_cpu_inputs(torch, **configuration)
    packed, state_before, _, _, _, _ = args
    _, _, state_after = expected
    offset = 3  # accepted - 1
    tokens = torch.stack([
        torch.cat([packed[rank, token, panel * 32:(panel + 1) * 32]
                   for panel in range(3) for rank in range(2)])
        for token in range(3)])
    # The rewritten window is [history row 1, history row 2, x0, x1, x2].
    torch.testing.assert_close(state_after[0, offset:offset + 2],
                               state_before[0, offset + 1:offset + 3])
    torch.testing.assert_close(state_after[0, offset + 2:offset + 5], tokens)
    torch.testing.assert_close(state_after[0, :offset], state_before[0, :offset])
    torch.testing.assert_close(state_after[0, offset + 5:], state_before[0, offset + 5:])
    torch.testing.assert_close(state_after[1], state_before[1])
