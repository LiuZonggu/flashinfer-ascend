"""Fused causal depthwise Conv1d state update over packed per-rank QKV rows.

The operator consumes the receive buffer of a sequence-parallel QKV
all-to-all: ``packed_qkv[tp, capacity, 3 * rank_width + rank_heads]``. For
every sequence selected by ``query_start_loc[B+1]`` it

* gathers the ``3 * tp * rank_width`` QKV columns from their per-rank panels,
* applies a 4-tap causal depthwise convolution along the sequence axis, then
  an optional SiLU,
* copies the trailing ``rank_heads`` columns of every rank into ``beta``,
* updates ``conv_state[blocks, state_slots, dim]`` in place.

``conv_state`` is an input buffer that the device kernel writes; callers must
treat it as mutated. ``y[T, dim]`` and ``beta[T, tp * rank_heads]`` are
caller-allocated buffers, where ``T = sum(diffs)`` of ``query_start_loc``.
With ``num_accepted_tokens`` the state is rewritten speculatively starting at
``num_accepted_tokens[seq] - 1`` using ``2 + chunk_len`` rows; otherwise only
the three newest rows at offset 0 are replaced. ``conv_state_indices`` selects
a paged state block per sequence, and entries equal to a nonnegative
``null_block_id`` are skipped.

``max_chunk_len`` is a caller guarantee: every ``query_start_loc`` difference
must be at most ``max_chunk_len``. It sizes the UB working set and selects the
kernel specialization. Eager AOT-only and not graph capturable; the mutation
of ``conv_state`` is not visible to Torch functionalization.
"""

from flashinfer.operators.definition import Invocation, OperatorDefinition
from flashinfer.runtime import InferenceSpec

OP = "attention.causal_conv1d_update_fused"
CONV_WIDTH = 4
HISTORY = CONV_WIDTH - 1
MAX_CHUNK_LEN = 255
MAX_TOKENS = 1 << 20
MAX_BATCH = 1 << 16
MAX_DIM = 1 << 20
MAX_RANK_HEADS = 1 << 12
MAX_TP = 1 << 12

TENSOR_NAMES = (
    "packed_qkv",
    "conv_state",
    "weight",
    "query_start_loc",
    "conv_state_indices",
    "num_accepted_tokens",
    "y",
    "beta",
)

TORCH_SCHEMA = (
    "(Tensor packed_qkv, Tensor(c!) conv_state, Tensor weight, Tensor query_start_loc, "
    "Tensor(a!) y, Tensor(b!) beta, Tensor? conv_state_indices=None, "
    "Tensor? num_accepted_tokens=None, *, int num_tokens, int max_chunk_len=8, "
    "bool use_silu=True, int null_block_id=-1, str? backend='auto', "
    "str? kernel_id=None) -> ()"
)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _shape(tensor):
    return tuple(int(dim) for dim in tensor.shape)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def infer(arguments, layouts):
    """Validate metadata only; every Tensor stays unread and unallocated."""
    packed_qkv = arguments["packed_qkv"]
    conv_state = arguments["conv_state"]
    weight = arguments["weight"]
    query_start_loc = arguments["query_start_loc"]
    indices = arguments.get("conv_state_indices")
    accepted = arguments.get("num_accepted_tokens")
    y = arguments["y"]
    beta = arguments["beta"]
    num_tokens = arguments.get("num_tokens")
    max_chunk_len = arguments.get("max_chunk_len", 8)
    use_silu = arguments.get("use_silu", True)
    null_block_id = arguments.get("null_block_id", -1)

    for name, tensor in (("packed_qkv", packed_qkv), ("conv_state", conv_state),
                         ("weight", weight), ("y", y), ("beta", beta)):
        _require(_dtype(tensor) == "bfloat16", name + " must be bfloat16")
    for name, tensor in (("query_start_loc", query_start_loc),
                         ("conv_state_indices", indices),
                         ("num_accepted_tokens", accepted)):
        if tensor is not None:
            _require(_dtype(tensor) == "int32", name + " must be int32")

    _require(len(_shape(packed_qkv)) == 3, "packed_qkv must be [tp, capacity, 3*rank_width + rank_heads]")
    _require(len(_shape(conv_state)) == 3, "conv_state must be [blocks, state_slots, dim]")
    _require(len(_shape(weight)) == 2, "weight must be [4, dim]")
    _require(len(_shape(query_start_loc)) == 1, "query_start_loc must be [B + 1]")
    _require(len(_shape(y)) == 2 and len(_shape(beta)) == 2, "y and beta must be rank-2")

    tp, capacity, packed_width = _shape(packed_qkv)
    blocks, slots, dim = _shape(conv_state)
    _require(1 <= tp <= MAX_TP, "tp must be in [1, 4096]")
    _require(1 <= capacity <= MAX_TOKENS, "capacity must be in [1, 1048576]")
    _require(1 <= blocks <= MAX_TOKENS, "blocks must be in [1, 1048576]")
    _require(HISTORY <= slots <= 65535, "state_slots must be in [3, 65535]")
    _require(48 <= dim <= MAX_DIM and dim % 16 == 0, "dim must be a multiple of 16 in [48, 1048576]")
    _require(_shape(weight) == (CONV_WIDTH, dim), "weight must be [4, dim]")
    _require(dim % (3 * tp) == 0, "dim must be divisible by 3 * tp")
    rank_width = dim // (3 * tp)
    _require(rank_width % 16 == 0, "dim / (3 * tp) must be a multiple of 16")
    rank_heads = packed_width - 3 * rank_width
    _require(2 <= rank_heads <= MAX_RANK_HEADS and rank_heads % 2 == 0,
             "packed_qkv width must provide an even rank_heads = width - 3 * rank_width")
    _require(_shape(beta)[1] == tp * rank_heads, "beta must be [num_tokens, tp * rank_heads]")
    _require(_shape(y)[1] == dim, "y must be [num_tokens, dim]")

    batch = _shape(query_start_loc)[0] - 1
    _require(1 <= batch <= MAX_BATCH, "query_start_loc must be [B + 1] with B in [1, 65536]")
    for name, tensor in (("conv_state_indices", indices), ("num_accepted_tokens", accepted)):
        if tensor is not None:
            _require(_shape(tensor) == (batch,), name + " must be [B]")

    _require(type(num_tokens) is int and 1 <= num_tokens <= MAX_TOKENS,
             "num_tokens must be an integer in [1, 1048576]")
    _require(num_tokens <= capacity, "num_tokens must not exceed packed_qkv capacity")
    _require(_shape(y)[0] == num_tokens and _shape(beta)[0] == num_tokens,
             "y and beta must have num_tokens rows")
    _require(type(max_chunk_len) is int and 1 <= max_chunk_len <= MAX_CHUNK_LEN,
             "max_chunk_len must be an integer in [1, 255]")
    _require(type(use_silu) is bool, "use_silu must be a bool")
    _require(type(null_block_id) is int and -1 <= null_block_id < 2**31,
             "null_block_id must be -1 or a nonnegative int32 block id")
    _require(null_block_id < 0 or indices is not None,
             "null_block_id requires conv_state_indices")

    if layouts is not None:
        for name in TENSOR_NAMES:
            if name in layouts and layouts[name] not in (None, "ND"):
                raise ValueError(name + " requires contiguous ND storage")

    attributes = {
        "num_tokens": num_tokens,
        "max_chunk_len": max_chunk_len,
        "use_silu": use_silu,
        "null_block_id": null_block_id,
    }
    return Invocation(
        tuple(arguments[name] for name in TENSOR_NAMES),
        (),
        attributes,
        InferenceSpec(compute_dtype="bfloat16"),
    )


def _launch(packed_qkv, conv_state, weight, query_start_loc, y, beta,
            conv_state_indices=None, num_accepted_tokens=None,
            *, num_tokens, max_chunk_len=8, use_silu=True, null_block_id=-1,
            backend="auto", kernel_id=None):
    from dataclasses import replace

    from flashinfer.operators.runtime import _invocation_options
    from flashinfer.runtime import build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import resolve_operator_runner, selection_options

    arguments = {
        "packed_qkv": packed_qkv,
        "conv_state": conv_state,
        "weight": weight,
        "query_start_loc": query_start_loc,
        "conv_state_indices": conv_state_indices,
        "num_accepted_tokens": num_accepted_tokens,
        "y": y,
        "beta": beta,
        "num_tokens": int(num_tokens),
        "max_chunk_len": int(max_chunk_len),
        "use_silu": bool(use_silu),
        "null_block_id": int(null_block_id),
    }
    invocation = infer(arguments, None)
    tensors = invocation.inputs
    options = _invocation_options(invocation)
    specializations = dict(options)
    specializations["tensor_contract"] = "supported"
    specializations["tensor_contiguity"] = "".join(
        "x" if tensor is None else "1" if tensor.is_contiguous() else "0" for tensor in tensors)
    request = build_signature(OP, tensors, specializations=specializations,
                              inference=invocation.inference)
    # Absent optional Tensors are declared as dtype "none" for admission.
    request = replace(request, dtypes=tuple(
        "none" if tensor is None else dtype
        for tensor, dtype in zip(tensors, request.dtypes)))
    selected = selection_options(options.items())
    facts = (invocation.outputs, invocation.inference, selected) if selected is not None else None
    kid, runner = resolve_operator_runner(
        OP, (), arguments, request, hardware=current_hardware(), facts=facts,
        backend=getattr(backend, "value", backend), kernel_id=kernel_id, select=dispatch,
    )
    from flashinfer.runtime import GraphCapability, SchemaError, get_global_registry
    import torch_npu

    if (torch_npu.npu.is_current_stream_capturing()
            and get_global_registry().get(kid).graph_capability == GraphCapability.NOT_CAPTURABLE):
        raise SchemaError("causal_conv1d_update_fused graph_capability=NOT_CAPTURABLE")
    runner(*tensors, **invocation.attributes)


def _meta(packed_qkv, conv_state, weight, query_start_loc, y, beta,
          conv_state_indices=None, num_accepted_tokens=None, *,
          num_tokens, max_chunk_len=8, use_silu=True, null_block_id=-1,
          backend="auto", kernel_id=None) -> None:
    infer({
        "packed_qkv": packed_qkv,
        "conv_state": conv_state,
        "weight": weight,
        "query_start_loc": query_start_loc,
        "conv_state_indices": conv_state_indices,
        "num_accepted_tokens": num_accepted_tokens,
        "y": y,
        "beta": beta,
        "num_tokens": num_tokens,
        "max_chunk_len": max_chunk_len,
        "use_silu": use_silu,
        "null_block_id": null_block_id,
    }, None)


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    return (
        AscendCOp(
            "flashinfer::causal_conv1d_update_fused",
            TORCH_SCHEMA,
            _launch,
            _meta,
            ("conv_state", "y", "beta"),
        ),
    )


OPERATOR = OperatorDefinition(
    name="causal_conv1d_update_fused",
    domain="attention",
    op=OP,
    public_entry="flashinfer.attention.causal_conv1d:causal_conv1d_update_fused",
    infer=infer,
    torch_declarations=torch_declarations,
    tensor_shapes=(
        ("tp", "capacity", "packed_width"),
        ("blocks", "state_slots", "dim"),
        ("width", "dim"),
        ("batch_plus_one",),
        ("batch",),
        ("batch",),
        ("tokens", "dim"),
        ("tokens", "beta_width"),
    ),
    description=(
        "Fused causal depthwise Conv1d state update over packed per-rank QKV "
        "rows. packed_qkv[tp, capacity, 3*rank_width + rank_heads] BF16 holds "
        "one Q/K/V panel plus beta per rank. For every query_start_loc[B+1] "
        "sequence the kernel gathers the 3*tp*rank_width QKV columns, applies "
        "a 4-tap causal depthwise convolution with optional SiLU into "
        "y[num_tokens, dim], copies the trailing rank_heads columns of every "
        "rank into beta[num_tokens, tp*rank_heads], and updates "
        "conv_state[blocks, state_slots, dim] in place (callers must treat it "
        "as mutated). With num_accepted_tokens the state is rewritten from "
        "num_accepted_tokens[seq] - 1 with 2 + chunk_len rows; otherwise only "
        "the three newest rows at offset 0 are replaced. conv_state_indices "
        "selects a paged state block and entries equal to a nonnegative "
        "null_block_id are skipped. Every query_start_loc difference must be "
        "at most max_chunk_len (caller guarantee; it sizes the UB working "
        "set). Eager AOT-only and not graph capturable."
    ),
)
