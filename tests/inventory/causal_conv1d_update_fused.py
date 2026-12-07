"""Reviewed Ascend950 target for the fused causal Conv1d state update."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec
from tests.inventory import ReviewedKernel

DTYPES = ("bfloat16", "int32", "none")

KERNELS = (
    ReviewedKernel(
        "ascendc/attention/causal_conv1d_update_fused/native/Ascend950",
        CapabilitySpec(
            op="attention.causal_conv1d_update_fused",
            soc_models=("Ascend950",),
            dtypes=DTYPES,
            physical_layouts=("ND",),
            cases=(
                CapabilityCase(
                    name="packed_qkv_conv1d_update",
                    dtype_signatures=(
                        ("bfloat16", "bfloat16", "bfloat16", "int32", "int32", "int32",
                         "bfloat16", "bfloat16"),
                    ),
                    compute_dtypes=("bfloat16",),
                ),
            ),
        ),
        backend="ascendc",
        native_recipe=("causal_conv1d_update_fused", "native"),
    ),
)
