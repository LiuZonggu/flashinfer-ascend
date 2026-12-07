/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "flashinfer_ascend/causal_conv1d_update_fused_tiling.h"
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "arch35/causal_conv1d_update_fused.h"
#else
#error "causal_conv1d_update_fused currently requires arch35 (__CCE_AICORE__ == 310)"
#endif

extern "C" __global__ __aicore__ void causal_conv1d_update_fused(
    GM_ADDR packed_qkv, GM_ADDR conv_state, GM_ADDR weight, GM_ADDR query_start_loc,
    GM_ADDR conv_state_indices, GM_ADDR num_accepted_tokens, GM_ADDR y, GM_ADDR beta,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(FiCausalConv1dUpdateFusedTilingData);
    (void)workspace;
    if (TILING_KEY_IS(1)) {
        ProcessCausalConv1dUpdateFused<4>(
            packed_qkv, conv_state, weight, query_start_loc, conv_state_indices,
            num_accepted_tokens, y, beta, tiling);
    } else if (TILING_KEY_IS(2)) {
        ProcessCausalConv1dUpdateFused<8>(
            packed_qkv, conv_state, weight, query_start_loc, conv_state_indices,
            num_accepted_tokens, y, beta, tiling);
    } else if (TILING_KEY_IS(3)) {
        ProcessCausalConv1dUpdateFused<0>(
            packed_qkv, conv_state, weight, query_start_loc, conv_state_indices,
            num_accepted_tokens, y, beta, tiling);
    }
}
