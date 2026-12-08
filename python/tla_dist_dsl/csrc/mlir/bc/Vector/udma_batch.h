// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once

#include <cstddef>
#include "shmem.h"

// Pinned SHMEM 3ed85a9c adapter. All internal metadata access lives here.
// Revalidate this adapter when changing the SHMEM revision.
struct alignas(8) UDMABatchState {
    aclshmemx_submit_state_t native;
    uint64_t tail_src;
    uint64_t tail_dst;
    uint32_t tail_bytes;
    uint32_t has_tail;
    int32_t pe;
    uint32_t qp;
    uint32_t event;
    uint32_t capacity;
    uint64_t scratch;
    uint32_t closed;
    uint32_t direction;
};
static_assert(sizeof(aclshmemx_submit_state_t) == 8);
static_assert(sizeof(UDMABatchState) == 64 && alignof(UDMABatchState) == 8);
static_assert(offsetof(UDMABatchState, native) == 0);
static_assert(offsetof(UDMABatchState, tail_src) == 8);
static_assert(offsetof(UDMABatchState, tail_dst) == 16);
static_assert(offsetof(UDMABatchState, tail_bytes) == 24);
static_assert(offsetof(UDMABatchState, has_tail) == 28);
static_assert(offsetof(UDMABatchState, pe) == 32);
static_assert(offsetof(UDMABatchState, qp) == 36);
static_assert(offsetof(UDMABatchState, event) == 40);
static_assert(offsetof(UDMABatchState, capacity) == 44);
static_assert(offsetof(UDMABatchState, scratch) == 48);
static_assert(offsetof(UDMABatchState, closed) == 56);
static_assert(offsetof(UDMABatchState, direction) == 60);

#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))
CATLASS_DEVICE void validateBatchQueue(int64_t pe, int64_t qp)
{
    if constexpr (ACLSHMEM_RELAY_SUPPORTED || !ACLSHMEM_UDMA_SUPPORTED) {
        aclshmemi_kernel_abort("RMA batch requires Ascend950 direct UDMA without relay\n");
        return;
    }
    auto* device = aclshmemi_get_state();
    if (!device || !device->is_aclshmem_initialized || !device->heap_base ||
        device->npes <= 0 || pe < 0 || pe >= device->npes || pe == device->mype) {
        aclshmemi_kernel_abort("RMA batch: uninitialized runtime or invalid WORLD PE=%lld\n", static_cast<long long>(pe));
        return;
    }
    // No PE/QP-indexed lookup may precede these release checks.
    auto* info = aclshmemi_udma_qp_info_fetch();
    if (!info || !info->qp_num || qp < 0 || static_cast<uint64_t>(qp) >= info->qp_num ||
        !info->direct.sq_ptr || !info->direct.scq_ptr || !info->direct.mem_ptr) {
        aclshmemi_kernel_abort("RMA batch: uninitialized UDMA queues or invalid QP=%lld\n", static_cast<long long>(qp));
        return;
    }
}

CATLASS_DEVICE void beginBatch(
    UDMABatchState& state, __ubuf__ uint8_t* scratch, int64_t pe, int64_t qp, int32_t capacity, int32_t event)
{
    validateBatchQueue(pe, qp);
    if (capacity < 1 || capacity > 32757 || event < 0 || event >= 8 ||
        (reinterpret_cast<uint64_t>(scratch) & 31)) {
        aclshmemi_kernel_abort("RMA batch: invalid capacity, scratch alignment or event\n");
        return;
    }
    state = UDMABatchState{}; // including the actual native object's reserved field
    state.pe = static_cast<int32_t>(pe);
    state.qp = static_cast<uint32_t>(qp);
    state.capacity = capacity;
    state.event = event;
    state.scratch = reinterpret_cast<uint64_t>(scratch);
}

template <bool Get, bool Submit>
CATLASS_DEVICE void publishBatchTail(UDMABatchState& state)
{
    auto* dst = reinterpret_cast<__gm__ uint8_t*>(state.tail_dst);
    auto* src = reinterpret_cast<__gm__ uint8_t*>(state.tail_src);
    auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(state.scratch);
    if constexpr (Get && Submit)
        aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_MTE3>(dst, src, scratch, state.tail_bytes,
            state.pe, state.qp, state.event, aclshmemx_submit_t{state.native});
    else if constexpr (Get)
        aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>(dst, src, scratch,
            state.tail_bytes, state.pe, state.qp, state.event, aclshmemx_defer_t{state.native});
    else if constexpr (Submit)
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3>(dst, src, scratch, state.tail_bytes,
            state.pe, state.qp, state.event, aclshmemx_submit_t{state.native});
    else
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE>(dst, src, scratch,
            state.tail_bytes, state.pe, state.qp, state.event, aclshmemx_defer_t{state.native});
}

template <bool Get>
struct BatchSegment {
    UDMABatchState& state;
    CATLASS_DEVICE void operator()(__gm__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes)
    {
        constexpr uint32_t direction = Get ? 1 : 2;
        if (state.closed || (state.direction && state.direction != direction)) {
            aclshmemi_kernel_abort("RMA batch: closed state or mixed direction\n");
            return;
        }
        state.direction = direction;
        if (state.has_tail) publishBatchTail<Get, false>(state);
        state.tail_src = reinterpret_cast<uint64_t>(src);
        state.tail_dst = reinterpret_cast<uint64_t>(dst);
        state.tail_bytes = bytes;
        state.has_tail = 1;
        if (state.native.pending_count + 1 == state.capacity) {
            publishBatchTail<Get, true>(state);
            state.has_tail = 0;
        }
    }
};

template <bool Get>
CATLASS_DEVICE void endBatch(UDMABatchState& state)
{
    if (state.closed) {
        aclshmemi_kernel_abort("RMA batch: duplicate finalization\n");
        return;
    }
    if (state.has_tail) publishBatchTail<Get, true>(state);
    state.has_tail = 0;
    state.closed = 1;
}
#endif
