# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Transport-specific parameters for remote copies."""

from __future__ import annotations

from dataclasses import dataclass

from catlass import params as _catlass_params
from catlass.core_api import IndexLike
from catlass.tla.typing import Tensor


class RemoteCopyParams:
    """Base type for the transport-specific get_nbi and put_nbi parameters."""


@dataclass
class MTERemoteCopyParams(RemoteCopyParams):
    atomic_mode: _catlass_params.AtomicMode = _catlass_params.AtomicMode.NONE
    compact: bool = False
    ub_workspace: Tensor | None = None
    event_id: int | None = None


@dataclass
class UDMARemoteCopyParams(RemoteCopyParams):
    atomic_mode: _catlass_params.AtomicMode = _catlass_params.AtomicMode.NONE
    qp_idx: IndexLike = 0
    ub_workspace: Tensor | None = None
    event_id: int | None = None


@dataclass
class RDMARemoteCopyParams(RemoteCopyParams):
    atomic_mode: _catlass_params.AtomicMode = _catlass_params.AtomicMode.NONE
    qp_idx: IndexLike = 0
    ub_workspace: Tensor | None = None
    event_id: int | None = None


__all__ = [
    "MTERemoteCopyParams",
    "RDMARemoteCopyParams",
    "RemoteCopyParams",
    "UDMARemoteCopyParams",
]
