"""UB feasibility admission and the standard typed ACLNN tensor runner."""

from flashinfer.ascendc._runtime import native_admission
from flashinfer.jit.tensor_adapter import package_tensor_runner

CONV_ROWS = 7  # 4 weight rows + 3 history rows around the chunk rows.
UB_BYTES = 224 * 1024 - 128  # 128 B tail stages the tiling payload
MAX_SUB_TILE = 768


def _align(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def choose_sub_tile(tp, dim, packed_width, max_chunk_len):
    """Largest 16-aligned rank-panel divisor that keeps two slots plus beta in UB."""
    if dim % (3 * tp) or (dim // (3 * tp)) % 16:
        return None
    rank_width = dim // (3 * tp)
    rank_heads = packed_width - 3 * rank_width
    if rank_heads < 2 or rank_heads % 2:
        return None
    beta_row = _align(rank_heads, 16)
    for sub_tile in range(min(rank_width, MAX_SUB_TILE) // 16 * 16, 15, -16):
        if rank_width % sub_tile:
            continue
        stride = _align(sub_tile, 128)
        conv = 2 * (CONV_ROWS + 2 * max_chunk_len) * stride
        beta = _align(conv, 128) + tp * max_chunk_len * beta_row + 128 \
            + max_chunk_len * tp * rank_heads
        if beta * 2 <= UB_BYTES:
            return sub_tile
    return None


def admission(recipe, signature):
    reasons = native_admission(recipe, signature)
    if reasons:
        return reasons
    attrs = dict(signature.specializations)
    try:
        max_chunk_len = int(attrs["attribute.max_chunk_len"])
        null_block_id = int(attrs["attribute.null_block_id"])
    except (KeyError, ValueError):
        return ("causal_conv1d_update_fused requires integer attributes",)
    tp, capacity, packed_width = signature.shapes[0]
    dim = signature.shapes[1][2]
    tokens = signature.shapes[6][0]
    if tokens <= 0 or tokens > capacity:
        return ("num_tokens must be in [1, capacity]",)
    if null_block_id >= 0 and signature.dtypes[4] == "none":
        return ("null_block_id requires conv_state_indices",)
    sub_tile = choose_sub_tile(tp, dim, packed_width, max_chunk_len)
    if sub_tile is None:
        return ("the two-slot conv buffer plus beta does not fit in 224 KiB of UB",)
    if signature.shapes[3][0] * (dim // sub_tile) > 2**31 - 1:
        return ("the global sub-tile count exceeds the signed 32-bit kernel loop",)
    return ()


def make_runner(module, spec, recipe):
    return package_tensor_runner(module, recipe, spec=spec)
