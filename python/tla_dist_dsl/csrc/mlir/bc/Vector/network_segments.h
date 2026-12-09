// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

// One physical byte-segment iterator serves immediate and batched copies.
// Typed wrappers only decode the existing GM memref ABI.
template <typename T, uint64_t MaxBytes, typename Consumer>
CATLASS_DEVICE void forEachTileSegment(
    memref_t<__gm__ T, 2>* src, memref_t<__gm__ T, 2>* dst, const TensorDesc& srcDesc, const TensorDesc& dstDesc,
    Consumer consumer)
{
    uint64_t rows = srcDesc.originShape0 < dstDesc.originShape0 ? srcDesc.originShape0 : dstDesc.originShape0;
    uint64_t columns = srcDesc.originShape1 < dstDesc.originShape1 ? srcDesc.originShape1 : dstDesc.originShape1;
    if (!rows || !columns)
        return;
    if (srcDesc.stride0 == static_cast<int64_t>(columns) && dstDesc.stride0 == static_cast<int64_t>(columns)) {
        columns *= rows;
        rows = 1;
    }
    int64_t srcOffset = srcDesc.coord0 * srcDesc.stride0 + srcDesc.coord1 * srcDesc.stride1;
    int64_t dstOffset = dstDesc.coord0 * dstDesc.stride0 + dstDesc.coord1 * dstDesc.stride1;
    auto source = basePtr(src) + srcOffset;
    auto target = basePtr(dst) + dstOffset;
    constexpr uint64_t maxElements = MaxBytes / sizeof(T);
    for (uint64_t row = 0; row < rows; ++row) {
        auto from = source + row * srcDesc.stride0;
        auto to = target + row * dstDesc.stride0;
        for (uint64_t offset = 0; offset < columns;) {
            uint64_t remaining = columns - offset;
            uint32_t count = static_cast<uint32_t>(remaining < maxElements ? remaining : maxElements);
            consumer(
                reinterpret_cast<__gm__ uint8_t*>(to + offset), reinterpret_cast<__gm__ uint8_t*>(from + offset),
                count * sizeof(T));
            offset += count;
        }
    }
}
