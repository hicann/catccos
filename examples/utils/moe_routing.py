#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Deterministic host-side MoE routing helpers without torch dependencies."""


def generate_balanced_expert_idx_list(m, expert_num, top_k, ep):
    """Return ``ep`` rank-local [m, top_k] expert-id lists.

    Flattening ranks/tokens/routes produces a round-robin expert stream.  This
    guarantees unique experts for every token and exact global balance whenever
    the total number of routes is divisible by ``expert_num``.
    """
    for name, value in (("m", m), ("expert_num", expert_num), ("top_k", top_k), ("ep", ep)):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    if top_k > expert_num:
        raise ValueError(f"top_k ({top_k}) must not exceed expert_num ({expert_num})")

    ranks = []
    for rank in range(ep):
        rank_routes = []
        for token in range(m):
            base = (rank * m + token) * top_k
            rank_routes.append([(base + route) % expert_num for route in range(top_k)])
        ranks.append(rank_routes)
    return ranks
