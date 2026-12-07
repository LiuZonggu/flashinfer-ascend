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
 * \file causal_conv1d_update_fused.cpp
 * \brief OpDef, shape inference and host tiling for the fused causal Conv1d update.
 *
 * The device loop is adapted from vllm-ascend-kimi-k31
 * csrc/attention/kda_packed_conv/packed_conv1d.asc (Apache-2.0, commit
 * eefd7029f62e294ade8b269ad5f038504ed882df). The native ABI, tiling,
 * optional inputs and bounds are FlashInfer's; see THIRD_PARTY_NOTICES.md.
 */

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "flashinfer_ascend/causal_conv1d_update_fused_tiling.h"

#include <algorithm>
#include <limits>

#define FI_STRING_INNER(x) #x
#define FI_STRING(x) FI_STRING_INNER(x)
#define FI_REGISTER(x) OP_ADD(x)

namespace {
constexpr int64_t kConvWidth = 4;
constexpr int64_t kHistory = kConvWidth - 1;
constexpr int64_t kSlotsPerTile = 7;  // 4 weight rows + 3 history rows + chunk rows.
constexpr int64_t kMaxSubTile = 768;
constexpr int64_t kUbBytes = 224 * 1024 - 128;  // 128 B tail stages the tiling payload
constexpr int64_t kMaxDim = 1 << 20;

int64_t Align(int64_t value, int64_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

bool DenseShape(const gert::StorageShape *shape, size_t rank)
{
    if (!shape || shape->GetStorageShape().GetDimNum() != rank ||
        shape->GetOriginShape().GetDimNum() != rank) {
        return false;
    }
    for (size_t axis = 0; axis < rank; ++axis) {
        if (shape->GetStorageShape().GetDim(axis) != shape->GetOriginShape().GetDim(axis)) {
            return false;
        }
    }
    return true;
}

int64_t ChooseSubTile(int64_t rank_width, int64_t tp, int64_t rank_heads, int64_t max_len)
{
    for (int64_t tile = std::min(rank_width, kMaxSubTile) / 16 * 16; tile >= 16; tile -= 16) {
        if (rank_width % tile != 0) {
            continue;
        }
        const int64_t stride = Align(tile, 128);
        const int64_t conv = 2 * (kSlotsPerTile + 2 * max_len) * stride;
        const int64_t total = Align(conv, 128) + tp * max_len * Align(rank_heads, 16) + 128 +
                              max_len * tp * rank_heads;
        if (total * 2 <= kUbBytes) {
            return tile;
        }
    }
    return 0;
}
}  // namespace

ge::graphStatus FiCausalConv1dUpdateFusedTiling(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape *packed = context->GetInputShape(0);
    const gert::StorageShape *state = context->GetInputShape(1);
    const gert::StorageShape *weight = context->GetInputShape(2);
    const gert::StorageShape *qsl = context->GetInputShape(3);
    const gert::StorageShape *indices = context->GetOptionalInputShape(4);
    const gert::StorageShape *accepted = context->GetOptionalInputShape(5);
    const gert::StorageShape *y = context->GetOutputShape(0);
    const gert::StorageShape *beta = context->GetOutputShape(1);
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (!DenseShape(packed, 3) || !DenseShape(state, 3) || !DenseShape(weight, 2) ||
        !DenseShape(qsl, 1) || !DenseShape(y, 2) || !DenseShape(beta, 2) || attrs == nullptr ||
        (indices != nullptr && !DenseShape(indices, 1)) ||
        (accepted != nullptr && !DenseShape(accepted, 1))) {
        return ge::GRAPH_FAILED;
    }
    const int64_t *num_tokens = attrs->GetAttrPointer<int64_t>(0);
    const int64_t *max_chunk_len = attrs->GetAttrPointer<int64_t>(1);
    const bool *use_silu = attrs->GetAttrPointer<bool>(2);
    const int64_t *null_block_id = attrs->GetAttrPointer<int64_t>(3);
    if (num_tokens == nullptr || max_chunk_len == nullptr || use_silu == nullptr ||
        null_block_id == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &ps = packed->GetStorageShape();
    const auto &ss = state->GetStorageShape();
    const auto &ws = weight->GetStorageShape();
    const auto &ys = y->GetStorageShape();
    const auto &bs = beta->GetStorageShape();
    const int64_t tp = ps.GetDim(0), capacity = ps.GetDim(1), packed_width = ps.GetDim(2);
    const int64_t blocks = ss.GetDim(0), slots = ss.GetDim(1), dim = ss.GetDim(2);
    const int64_t batch = qsl->GetStorageShape().GetDim(0) - 1;
    if (tp < 1 || tp > 4096 || capacity < 1 || capacity > (1 << 20) || packed_width < 4 ||
        packed_width > kMaxDim || blocks < 1 || blocks > (1 << 20) || slots < kHistory ||
        slots > 65535 || dim < 48 || dim > kMaxDim || dim % 16 != 0 || ws.GetDim(0) != kConvWidth ||
        ws.GetDim(1) != dim || batch < 1 || batch > 65536 || *num_tokens < 1 ||
        *num_tokens > capacity || *max_chunk_len < 1 || *max_chunk_len > 255 ||
        *null_block_id < -1 || *null_block_id > std::numeric_limits<int32_t>::max() ||
        (*null_block_id >= 0 && indices == nullptr) ||
        (indices != nullptr && indices->GetStorageShape().GetDim(0) != batch) ||
        (accepted != nullptr && accepted->GetStorageShape().GetDim(0) != batch)) {
        return ge::GRAPH_FAILED;
    }
    if (dim % (3 * tp) != 0 || (dim / (3 * tp)) % 16 != 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rank_width = dim / (3 * tp);
    const int64_t rank_heads = packed_width - 3 * rank_width;
    if (rank_heads < 2 || rank_heads % 2 != 0 || rank_heads > 4096 ||
        ys.GetDim(0) != *num_tokens || ys.GetDim(1) != dim ||
        bs.GetDim(0) != *num_tokens || bs.GetDim(1) != tp * rank_heads) {
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDesc(0)->GetDataType() != ge::DT_BF16 ||
        context->GetInputDesc(1)->GetDataType() != ge::DT_BF16 ||
        context->GetInputDesc(2)->GetDataType() != ge::DT_BF16 ||
        context->GetInputDesc(3)->GetDataType() != ge::DT_INT32 ||
        (indices != nullptr && context->GetInputDesc(4)->GetDataType() != ge::DT_INT32) ||
        (accepted != nullptr && context->GetInputDesc(5)->GetDataType() != ge::DT_INT32) ||
        context->GetOutputDesc(0)->GetDataType() != ge::DT_BF16 ||
        context->GetOutputDesc(1)->GetDataType() != ge::DT_BF16) {
        return ge::GRAPH_FAILED;
    }

    const int64_t sub_tile = ChooseSubTile(rank_width, tp, rank_heads, *max_chunk_len);
    if (sub_tile == 0 || static_cast<int64_t>(batch) * (dim / sub_tile) >
                             std::numeric_limits<int32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAiv();
    auto *data = context->GetTilingData<FiCausalConv1dUpdateFusedTilingData>();
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (cores == 0 || data == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t ub_stride = static_cast<uint32_t>(Align(sub_tile, 128));
    const uint32_t conv_elems =
        static_cast<uint32_t>(2 * (kSlotsPerTile + 2 * *max_chunk_len) * ub_stride);
    *data = {
        1,
        static_cast<uint32_t>(batch),
        static_cast<uint32_t>(tp),
        static_cast<uint32_t>(capacity),
        static_cast<uint32_t>(packed_width),
        static_cast<uint32_t>(dim),
        static_cast<uint32_t>(rank_width),
        static_cast<uint32_t>(rank_heads),
        static_cast<uint32_t>(*num_tokens),
        static_cast<uint32_t>(slots),
        static_cast<uint32_t>(sub_tile),
        ub_stride,
        static_cast<uint32_t>(dim / sub_tile),
        static_cast<uint32_t>(*max_chunk_len),
        *use_silu ? 1u : 0u,
        static_cast<int32_t>(*null_block_id),
        static_cast<uint32_t>(Align(conv_elems, 128)),
        static_cast<uint32_t>(Align(rank_heads, 16)),
        static_cast<uint32_t>(tp * rank_heads),
    };
    // Idle cores still pay the tiling read on entry; match the launched width
    // to the subtile count like the reference launcher does.
    const int64_t scheduled = batch * (dim / sub_tile);
    context->SetBlockDim(static_cast<uint32_t>(
        scheduled < static_cast<int64_t>(cores) ? scheduled : cores));
    // 1: unrolled 4-token chunk, 2: unrolled 8-token chunk, 0: runtime length.
    context->SetTilingKey(*max_chunk_len <= 4 ? 1 : (*max_chunk_len <= 8 ? 2 : 3));
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(CausalConv1dUpdateFused)
    .Tiling(FiCausalConv1dUpdateFusedTiling);

namespace {
ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *packed = context->GetInputShape(0);
    const gert::Shape *state = context->GetInputShape(1);
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    gert::Shape *y = context->GetOutputShape(0);
    gert::Shape *beta = context->GetOutputShape(1);
    const int64_t *num_tokens = attrs != nullptr ? attrs->GetInt(0) : nullptr;
    if (!packed || !state || !y || !beta || num_tokens == nullptr ||
        packed->GetDimNum() != 3 || state->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    const int64_t tp = packed->GetDim(0), packed_width = packed->GetDim(2), dim = state->GetDim(2);
    if (tp < 1 || dim % (3 * tp) != 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rank_heads = packed_width - 3 * (dim / (3 * tp));
    y->SetDimNum(2);
    y->SetDim(0, *num_tokens);
    y->SetDim(1, dim);
    beta->SetDimNum(2);
    beta->SetDim(0, *num_tokens);
    beta->SetDim(1, tp * rank_heads);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace ops {
class FI_PACKAGE_OP_TYPE : public OpDef {
public:
    explicit FI_PACKAGE_OP_TYPE(const char *name) : OpDef(name)
    {
        Input("packed_qkv").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // Mutated in place: never let ACLNN substitute a contiguous copy.
        Input("conv_state").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND}).IgnoreContiguous();
        Input("weight").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Input("query_start_loc").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Input("conv_state_indices").ParamType(OPTIONAL).DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND});
        Input("num_accepted_tokens").ParamType(OPTIONAL).DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        Output("beta").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        Attr("num_tokens").AttrType(REQUIRED).Int(1);
        Attr("max_chunk_len").AttrType(OPTIONAL).Int(8);
        Attr("use_silu").AttrType(OPTIONAL).Bool(true);
        Attr("null_block_id").AttrType(OPTIONAL).Int(-1);

        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().AddConfig(FI_STRING(FI_COMPUTE_UNIT));
    }
};
FI_REGISTER(FI_PACKAGE_OP_TYPE);
}  // namespace ops
