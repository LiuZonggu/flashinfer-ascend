"""Ascend950 AIV-only implementation of the fused causal Conv1d update."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.attention.causal_conv1d_update_fused.operator import (
    CONV_WIDTH,
    MAX_BATCH,
    MAX_CHUNK_LEN,
    MAX_DIM,
    MAX_RANK_HEADS,
    MAX_TOKENS,
    MAX_TP,
    OPERATOR,
)
from flashinfer.operators.author_api import Support
from flashinfer.runtime import CapabilityCase
from .runner import admission, make_runner

KERNEL_ID = "ascendc/attention/causal_conv1d_update_fused/native/Ascend950"
DTYPE_SIGNATURE = (
    "bfloat16", "bfloat16", "bfloat16", "int32", "int32", "int32", "bfloat16", "bfloat16",
)

IMPLEMENTATION = AscendCImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    support=Support(
        soc_models=("Ascend950",),
        dtype=("bfloat16", "int32", "none"),
        contiguous=True,
        cases=(
            CapabilityCase(
                name="packed_qkv_conv1d_update",
                compute_dtypes=("bfloat16",),
            ),
        ),
    ),
    build=BuildConfig(
        device="op_kernel/causal_conv1d_update_fused.cpp",
        host=("op_host/causal_conv1d_update_fused.cpp",),
        op_type="CausalConv1dUpdateFused",
        tiling="FiCausalConv1dUpdateFusedTiling",
        includes=("include",),
        task_type="aiv_only",
        sync_policy="compiler_default",
        device_entry="causal_conv1d_update_fused",
        workspace_bytes="dynamic",
        # Same device-code flags as the vllm-ascend reference build.
        definitions=("__ASC_FTZ__",),
        compile_options=("-O3",),
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter("packed_qkv", "input", "bfloat16",
                            ("tp", "capacity", "packed_width")),
            TensorParameter("conv_state", "input", "bfloat16",
                            ("blocks", "state_slots", "dim")),
            TensorParameter("weight", "input", "bfloat16", ("width", "dim")),
            TensorParameter("query_start_loc", "input", "int32", ("batch_plus_one",)),
            TensorParameter("conv_state_indices", "input", "int32", ("batch",), optional=True),
            TensorParameter("num_accepted_tokens", "input", "int32", ("batch",), optional=True),
            TensorParameter("y", "output", "bfloat16", ("tokens", "dim")),
            TensorParameter("beta", "output", "bfloat16", ("tokens", "beta_width")),
        ),
        dimensions=(
            ShapeConstraint("tp", 1, MAX_TP),
            ShapeConstraint("capacity", 1, MAX_TOKENS),
            ShapeConstraint("packed_width", 4, MAX_DIM),
            ShapeConstraint("blocks", 1, MAX_TOKENS),
            ShapeConstraint("state_slots", 3, 65535),
            ShapeConstraint("dim", 48, MAX_DIM, 16),
            ShapeConstraint("width", CONV_WIDTH, CONV_WIDTH),
            ShapeConstraint("batch_plus_one", 2, MAX_BATCH + 1),
            ShapeConstraint("batch", 1, MAX_BATCH),
            ShapeConstraint("tokens", 1, MAX_TOKENS),
            ShapeConstraint("beta_width", 1, MAX_RANK_HEADS * MAX_TP),
        ),
        dtype_signatures=(DTYPE_SIGNATURE,),
        attributes=(
            # Declaration order must match the OpDef Attr order.
            AttributeParameter("num_tokens", "int64", 1, 1, MAX_TOKENS),
            AttributeParameter("max_chunk_len", "int64", 8, 1, MAX_CHUNK_LEN),
            AttributeParameter("use_silu", "bool", True),
            AttributeParameter("null_block_id", "int64", -1, -1, 2**31 - 1),
        ),
    ),
    runner_factory=make_runner,
    admission=admission,
    # The kernel only consumes the CANN system workspace; the host tiler
    # reports the exact size at launch time.
    workspace_bound=16 * 1024 * 1024 + 64 * 1024,
)

NATIVE = IMPLEMENTATION.native
descriptor = IMPLEMENTATION.bind
