/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CATCCOS_COMM_TILE_PEER_PROGRESS_HPP
#define CATCCOS_COMM_TILE_PEER_PROGRESS_HPP

#include "catccos/catccos.hpp"
#include "shmem.h"

namespace Catccos::Comm::Tile {

enum class PeerProgressMode { LocalPublish, RemoteAtomic };

#if !defined(CATCCOS_ALLTOALLV_REMOTE_ATOMIC) || CATCCOS_ALLTOALLV_REMOTE_ATOMIC
constexpr PeerProgressMode DEFAULT_PEER_PROGRESS = PeerProgressMode::RemoteAtomic;
#else
constexpr PeerProgressMode DEFAULT_PEER_PROGRESS = PeerProgressMode::LocalPublish;
#endif

template <PeerProgressMode Mode, uint32_t MaxRanks>
class TilePeerProgress {
public:
    static constexpr uint32_t SLOT_BYTES = 64;
    static constexpr uint32_t SLOT_WORDS = SLOT_BYTES / sizeof(int32_t);
    static constexpr uint32_t SLOT_COUNT = Mode == PeerProgressMode::LocalPublish ? MaxRanks : 1;

    CATLASS_DEVICE
    TilePeerProgress(GM_ADDR slots, uint32_t rank) : slots(reinterpret_cast<__gm__ int32_t*>(slots)), rank(rank) {}

    // Called by the sync core before the initialization barrier. Only reset local memory.
    CATLASS_DEVICE
    void Reset(uint32_t rankSize) const
    {
        const uint32_t count = Mode == PeerProgressMode::LocalPublish ? rankSize : 1;
        for (uint32_t i = 0; i < count; ++i) {
            aclshmemx_signal_op(slots + i * SLOT_WORDS, 0, ACLSHMEM_SIGNAL_SET, rank);
        }
    }

    // The caller fences each completed PUT before publishing its block.
    CATLASS_DEVICE
    void AddBlock(uint32_t peer) const
    {
        if constexpr (Mode == PeerProgressMode::LocalPublish) {
            aclshmemx_signal_op(slots + peer * SLOT_WORDS, 1, ACLSHMEM_SIGNAL_ADD, rank);
        } else {
            aclshmemx_signal_op(slots, 1, ACLSHMEM_SIGNAL_ADD, peer);
        }
    }

    // One AIV owns the GETs from this source. Publish once after fencing the whole round.
    CATLASS_DEVICE
    void FinishRound(uint32_t peer, int32_t epoch) const
    {
        if constexpr (Mode == PeerProgressMode::LocalPublish) {
            aclshmemx_signal_op(slots + peer * SLOT_WORDS, epoch, ACLSHMEM_SIGNAL_SET, rank);
        } else {
            aclshmemx_signal_op(slots, 1, ACLSHMEM_SIGNAL_ADD, peer);
        }
    }

    // LocalPublish checks each peer directly. RemoteAtomic collects the expected
    // contributions here and checks their sum in WaitTotal after the peer loop.
    CATLASS_DEVICE
    void ExpectBlocks(uint32_t peer, uint32_t blocks)
    {
        if constexpr (Mode == PeerProgressMode::LocalPublish) {
            expected[peer] += blocks;
            WaitPeer(peer, expected[peer]);
        } else {
            expected[0] += blocks;
        }
    }

    CATLASS_DEVICE
    void ExpectRound(uint32_t peer, int32_t epoch)
    {
        if constexpr (Mode == PeerProgressMode::LocalPublish) {
            WaitPeer(peer, epoch);
        } else {
            ++expected[0];
        }
    }

    CATLASS_DEVICE
    void WaitTotal() const
    {
        if constexpr (Mode == PeerProgressMode::RemoteAtomic) {
            // The next round cannot contribute until this rank publishes its next ready flag.
            aclshmem_signal_wait_until(slots, ACLSHMEM_CMP_GE, expected[0]);
        }
    }

private:
    CATLASS_DEVICE
    void WaitPeer(uint32_t peer, int32_t value) const
    {
        auto slot = static_cast<__gm__ int32_t*>(aclshmem_ptr(slots + rank * SLOT_WORDS, peer));
        aclshmem_signal_wait_until(slot, ACLSHMEM_CMP_GE, value);
    }

    __gm__ int32_t* slots;
    uint32_t rank;
    uint32_t expected[SLOT_COUNT]{};
};

} // namespace Catccos::Comm::Tile
#endif
