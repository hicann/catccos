// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Reuse the pinned upstream TLA device ABI instead of duplicating it here.
#include "dma_common.h"

#include "catlass/arch/arch.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catccos/comm/tile/tile_remote_copy.hpp"
#include "catccos/detail/remote_copy_type.hpp"
#include "shmem.h"
#include "udma_batch.h"
#include "network_segments.h"

template <bool Get, bool Rdma>
struct ImmediateSegment {
    __ubuf__ uint8_t* scratch;
    int32_t pe, qp, event;
    CATLASS_DEVICE void operator()(__gm__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes)
    {
        if constexpr (Rdma && Get)
            aclshmemx_roce_qp_get_nbi<uint8_t>(dst, src, scratch, bytes, pe, qp, event);
        else if constexpr (Rdma)
            aclshmemx_roce_qp_put_nbi<uint8_t>(dst, src, scratch, bytes, pe, qp, event);
        else if constexpr (Get)
            aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_MTE3>(dst, src, scratch, bytes, pe, qp, event);
        else
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3>(dst, src, scratch, bytes, pe, qp, event);
    }
};

template <typename T, bool Get, bool Rdma>
CATLASS_DEVICE void submitTile(
    memref_t<__gm__ T, 2>* src, memref_t<__gm__ T, 2>* dst, const TensorDesc& srcDesc, const TensorDesc& dstDesc,
    __ubuf__ uint8_t* scratch, int32_t pe, int32_t qp_idx, int32_t event)
{
    forEachTileSegment<T, Rdma ? UINT32_MAX : 256ULL * 1024 * 1024>(
        src, dst, srcDesc, dstDesc, ImmediateSegment<Get, Rdma>{scratch, pe, qp_idx, event});
}

template <typename T, Catccos::detail::CopyDirect Direction, Catccos::detail::CopyTransport Transport>
CATLASS_DEVICE void shmemRemoteCopyGmRowMajorToGmRowMajor(
    memref_t<__gm__ T, 2>* src, memref_t<__gm__ T, 2>* dst, memref_t<__ubuf__ T, 1>* ub, const TensorDesc& srcDesc,
    const TensorDesc& dstDesc, const TensorDesc& ubDesc, int32_t pe, int32_t copyEventId)
{
    using ArchTag = Catlass::Arch::Ascend950;
    using Layout = Catlass::layout::RowMajor;
    using RemoteType = Catlass::Gemm::GemmType<T, Layout>;
    using TileRemoteCopy =
        Catccos::Comm::Tile::TileRemoteCopy<ArchTag, true, RemoteType, RemoteType, void, Direction, Transport>;

    int64_t ubOffset = ubDesc.coord0 * ubDesc.stride0 + ubDesc.coord1 * ubDesc.stride1;
    uint32_t ubAddress = localAddr(ub) + static_cast<uint32_t>(ubOffset * sizeof(T));
    int64_t srcOffset = srcDesc.coord0 * srcDesc.stride0 + srcDesc.coord1 * srcDesc.stride1;
    int64_t dstOffset = dstDesc.coord0 * dstDesc.stride0 + dstDesc.coord1 * dstDesc.stride1;

    AscendC::GlobalTensor<T> srcTensor;
    srcTensor.SetGlobalBuffer(basePtr(src) + srcOffset);
    AscendC::GlobalTensor<T> dstTensor;
    dstTensor.SetGlobalBuffer(basePtr(dst) + dstOffset);

    uint32_t rows = srcDesc.originShape0 < dstDesc.originShape0 ? srcDesc.originShape0 : dstDesc.originShape0;
    uint32_t columns = srcDesc.originShape1 < dstDesc.originShape1 ? srcDesc.originShape1 : dstDesc.originShape1;
    if (rows == 0 || columns == 0)
        return;
    Layout srcLayout(rows, columns, srcDesc.stride0);
    Layout dstLayout(rows, columns, dstDesc.stride0);
    AscendC::LocalTensor<T> ubTensor(AscendC::TPosition::VECCALC, ubAddress, elementCount(ub));

    TileRemoteCopy tileRemoteCopy;
    Catlass::MatrixCoord copyShape(rows, columns);

    // The caller supplies one tile and guarantees that ubTensor is large
    // enough. TileRemoteCopy synchronizes MTE2->MTE3 internally. Completion
    // and scratch reuse are explicitly synchronized by the caller.
    tileRemoteCopy(
        dstTensor, dstLayout, srcTensor, srcLayout, copyShape, ubTensor, static_cast<uint32_t>(copyEventId),
        static_cast<uint32_t>(pe));
}

template <typename T>
CATLASS_DEVICE void shmemRemoteGetGmToUb(
    memref_t<__gm__ T, 2>* src, memref_t<__ubuf__ T, 1>* dst, const TensorDesc& srcDesc, const TensorDesc& dstDesc,
    int32_t pe)
{
    uint32_t rows = srcDesc.originShape0 < dstDesc.originShape0 ? srcDesc.originShape0 : dstDesc.originShape0;
    uint32_t columns = srcDesc.originShape1 < dstDesc.originShape1 ? srcDesc.originShape1 : dstDesc.originShape1;
    if (rows == 0 || columns == 0)
        return;
    int64_t srcOffset = srcDesc.coord0 * srcDesc.stride0 + srcDesc.coord1 * srcDesc.stride1;
    int64_t dstOffset = dstDesc.coord0 * dstDesc.stride0 + dstDesc.coord1 * dstDesc.stride1;
    AscendC::GlobalTensor<T> remote;
    remote.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(aclshmem_ptr(basePtr(src) + srcOffset, pe)));
    AscendC::LocalTensor<T> local(
        AscendC::TPosition::VECCALC, localAddr(dst) + static_cast<uint32_t>(dstOffset * sizeof(T)), elementCount(dst));
    AscendC::DataCopyExtParams params(
        rows, columns * sizeof(T), (srcDesc.stride0 - columns) * sizeof(T),
        (dstDesc.stride0 - columns) / (32 / sizeof(T)), 0);
    aclshmemi_copy_gm2ub(local, remote, params);
}

template <typename T, bool Compact = false>
CATLASS_DEVICE void shmemRemotePutUbToGm(
    memref_t<__ubuf__ T, 1>* src, memref_t<__gm__ T, 2>* dst, const TensorDesc& srcDesc, const TensorDesc& dstDesc,
    int32_t pe)
{
    uint32_t rows = srcDesc.originShape0 < dstDesc.originShape0 ? srcDesc.originShape0 : dstDesc.originShape0;
    uint32_t columns = srcDesc.originShape1 < dstDesc.originShape1 ? srcDesc.originShape1 : dstDesc.originShape1;
    if (rows == 0 || columns == 0)
        return;
    int64_t srcOffset = srcDesc.coord0 * srcDesc.stride0 + srcDesc.coord1 * srcDesc.stride1;
    int64_t dstOffset = dstDesc.coord0 * dstDesc.stride0 + dstDesc.coord1 * dstDesc.stride1;
    AscendC::GlobalTensor<T> remote;
    remote.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(aclshmem_ptr(basePtr(dst) + dstOffset, pe)));
    AscendC::LocalTensor<T> local(
        AscendC::TPosition::VECCALC, localAddr(src) + static_cast<uint32_t>(srcOffset * sizeof(T)), elementCount(src));
    AscendC::DataCopyExtParams params(
        rows, columns * sizeof(T), Compact ? 0 : (srcDesc.stride0 - columns) / (32 / sizeof(T)),
        (dstDesc.stride0 - columns) * sizeof(T), 0);
    if constexpr (Compact) {
        // Compact rows consume exactly blockLen bytes from UB, rather than a
        // rounded 32B block. GM stride remains byte-addressed in both modes.
        AscendC::DataCopyPad<T, AscendC::PaddingMode::Compact>(remote, local, params);
    } else {
        aclshmemi_copy_ub2gm(remote, local, params);
    }
}

extern "C" {

#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))

#define REGISTER_SHMEM_REMOTE_COPY(Name, Direction, Transport, DType)                                                \
    [aicore]                                                                                                         \
        __attribute__((always_inline)) void _mlir_ciface_shmem_remote_##Name##_gm_row_major_to_gm_row_major_##DType( \
            memref_t<__gm__ DType, 2>* src, memref_t<__gm__ DType, 2>* dst, memref_t<__ubuf__ DType, 1>* ub,         \
            DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst), DESC_ABI_PARAMS(ub), int32_t pe, int32_t copyEventId)        \
    {                                                                                                                \
        shmemRemoteCopyGmRowMajorToGmRowMajor<                                                                       \
            DType, Catccos::detail::CopyDirect::Direction, Catccos::detail::CopyTransport::Transport>(               \
            src, dst, ub, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), TENSOR_DESC_12(ub), pe, copyEventId);            \
    }

REGISTER_SHMEM_REMOTE_COPY(get, Get, Mte, float)
REGISTER_SHMEM_REMOTE_COPY(put, Put, Mte, float)
REGISTER_SHMEM_REMOTE_COPY(get, Get, Mte, bfloat16_t)
REGISTER_SHMEM_REMOTE_COPY(put, Put, Mte, bfloat16_t)
REGISTER_SHMEM_REMOTE_COPY(get, Get, Mte, int32_t)
REGISTER_SHMEM_REMOTE_COPY(put, Put, Mte, int32_t)
REGISTER_SHMEM_REMOTE_COPY(get, Get, Mte, uint32_t)
REGISTER_SHMEM_REMOTE_COPY(put, Put, Mte, uint32_t)

#undef REGISTER_SHMEM_REMOTE_COPY

#define REGISTER_NETWORK_COPY(Name, Type, Get, Rdma)                                                                \
    [aicore] __attribute__((always_inline)) void _mlir_ciface_##Name(                                               \
        memref_t<__gm__ Type, 2>* src, memref_t<__gm__ Type, 2>* dst, memref_t<__ubuf__ uint8_t, 1>* ub,            \
        DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst), int32_t pe, int32_t qpIdx, int32_t event)                       \
    {                                                                                                               \
        submitTile<Type, Get, Rdma>(                                                                                \
            src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), reinterpret_cast<__ubuf__ uint8_t*>(localAddr(ub)), \
            pe, qpIdx, event);                                                                                      \
    }

REGISTER_NETWORK_COPY(shmem_udma_get, float, true, false)
REGISTER_NETWORK_COPY(shmem_udma_put, float, false, false)
REGISTER_NETWORK_COPY(shmem_udma_get_bfloat16_t, bfloat16_t, true, false)
REGISTER_NETWORK_COPY(shmem_udma_put_bfloat16_t, bfloat16_t, false, false)

#if TLA_DIST_ENABLE_RDMA
REGISTER_NETWORK_COPY(shmem_rdma_get, float, true, true)
REGISTER_NETWORK_COPY(shmem_rdma_put, float, false, true)
REGISTER_NETWORK_COPY(shmem_rdma_get_bfloat16_t, bfloat16_t, true, true)
REGISTER_NETWORK_COPY(shmem_rdma_put_bfloat16_t, bfloat16_t, false, true)
#endif

#undef REGISTER_NETWORK_COPY

[aicore] __attribute__((always_inline)) void _mlir_ciface_shmem_udma_batch_begin(
    void* opaque, memref_t<__ubuf__ uint8_t, 1>* ub, int64_t pe, int64_t qp, int32_t capacity, int32_t event)
{
    beginBatch(
        *reinterpret_cast<UDMABatchState*>(opaque), reinterpret_cast<__ubuf__ uint8_t*>(localAddr(ub)), pe, qp,
        capacity, event);
}

#define REGISTER_BATCH_COPY(Name, Type, Get)                                                             \
    [aicore] __attribute__((always_inline)) void _mlir_ciface_##Name(                                    \
        memref_t<__gm__ Type, 2>* src, memref_t<__gm__ Type, 2>* dst, void* state, DESC_ABI_PARAMS(src), \
        DESC_ABI_PARAMS(dst))                                                                            \
    {                                                                                                    \
        forEachTileSegment<Type, 256ULL * 1024 * 1024>(                                                  \
            src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst),                                          \
            BatchSegment<Get>{*reinterpret_cast<UDMABatchState*>(state)});                               \
    }
REGISTER_BATCH_COPY(shmem_udma_batch_get, float, true)
REGISTER_BATCH_COPY(shmem_udma_batch_put, float, false)
REGISTER_BATCH_COPY(shmem_udma_batch_get_bfloat16_t, bfloat16_t, true)
REGISTER_BATCH_COPY(shmem_udma_batch_put_bfloat16_t, bfloat16_t, false)
#undef REGISTER_BATCH_COPY

[aicore] __attribute__((always_inline)) void shmem_udma_batch_end_get(void* state)
{
    endBatch<true>(*reinterpret_cast<UDMABatchState*>(state));
}
[aicore] __attribute__((always_inline)) void shmem_udma_batch_end_put(void* state)
{
    endBatch<false>(*reinterpret_cast<UDMABatchState*>(state));
}

#define REGISTER_SHMEM_DIRECT_COPY(T)                                                                                 \
    [aicore] __attribute__((always_inline)) void _mlir_ciface_shmem_remote_get_gm_row_major_to_ub_row_major_##T(      \
        memref_t<__gm__ T, 2>* src, memref_t<__ubuf__ T, 1>* dst, DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst),         \
        int32_t pe)                                                                                                   \
    {                                                                                                                 \
        shmemRemoteGetGmToUb(src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), pe);                                 \
    }                                                                                                                 \
    [aicore] __attribute__((always_inline)) void _mlir_ciface_shmem_remote_put_ub_row_major_to_gm_row_major_##T(      \
        memref_t<__ubuf__ T, 1>* src, memref_t<__gm__ T, 2>* dst, DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst),         \
        int32_t pe)                                                                                                   \
    {                                                                                                                 \
        shmemRemotePutUbToGm(src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), pe);                                 \
    }                                                                                                                 \
    [aicore]                                                                                                          \
        __attribute__((always_inline)) void _mlir_ciface_shmem_remote_put_ub_row_major_to_gm_row_major_##T##_compact( \
            memref_t<__ubuf__ T, 1>* src, memref_t<__gm__ T, 2>* dst, DESC_ABI_PARAMS(src), DESC_ABI_PARAMS(dst),     \
            int32_t pe)                                                                                               \
    {                                                                                                                 \
        shmemRemotePutUbToGm<T, true>(src, dst, TENSOR_DESC_12(src), TENSOR_DESC_12(dst), pe);                        \
    }

REGISTER_SHMEM_DIRECT_COPY(float)
REGISTER_SHMEM_DIRECT_COPY(bfloat16_t)
REGISTER_SHMEM_DIRECT_COPY(int32_t)
REGISTER_SHMEM_DIRECT_COPY(uint32_t)
#undef REGISTER_SHMEM_DIRECT_COPY

#endif
}
