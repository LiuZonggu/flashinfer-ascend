/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file causal_conv1d_update_fused_tiling.h
 * \brief Versioned POD tiling payload shared by host and device.
 */

#ifndef CAUSAL_CONV1D_UPDATE_FUSED_TILING_H
#define CAUSAL_CONV1D_UPDATE_FUSED_TILING_H

#include <cstdint>

struct FiCausalConv1dUpdateFusedTilingData {
    uint32_t version;
    uint32_t batch;
    uint32_t tp_size;
    uint32_t capacity;
    uint32_t packed_width;
    uint32_t dim;
    uint32_t rank_width;
    uint32_t rank_heads;
    uint32_t total_tokens;
    uint32_t state_slots;
    uint32_t sub_tile_dim;
    uint32_t ub_stride;
    uint32_t sub_tiles_per_seq;
    uint32_t max_chunk_len;
    uint32_t use_silu;
    int32_t null_block_id;
    uint32_t beta_ub_base;
    uint32_t beta_row_elems;
    uint32_t beta_out_width;
};

#endif  // CAUSAL_CONV1D_UPDATE_FUSED_TILING_H
