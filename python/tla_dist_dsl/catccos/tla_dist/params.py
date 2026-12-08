# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Remote-copy parameters and the upstream compute parameter surface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from catlass import params as _params
from catlass.core_api import IndexLike
from catlass.params import AtomicMode
from catlass.tla.typing import Tensor


class RemoteCopyParams:
    """Base type for the transport-specific get_nbi and put_nbi parameters."""


@dataclass
class MTERemoteCopyParams(RemoteCopyParams):
    atomic_mode: AtomicMode = AtomicMode.NONE
    compact: bool = False
    ub_workspace: Tensor | None = None
    event_id: int | None = None


@dataclass
class UDMARemoteCopyParams(RemoteCopyParams):
    atomic_mode: AtomicMode = AtomicMode.NONE
    qp_idx: IndexLike = 0
    ub_workspace: Tensor | None = None
    event_id: int | None = None


@dataclass
class RDMARemoteCopyParams(RemoteCopyParams):
    atomic_mode: AtomicMode = AtomicMode.NONE
    qp_idx: IndexLike = 0
    ub_workspace: Tensor | None = None
    event_id: int | None = None


def __getattr__(name: str) -> Any:
    return getattr(_params, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_params)))


__all__ = [
    "AtomicMode",
    "MTERemoteCopyParams",
    "RDMARemoteCopyParams",
    "RemoteCopyParams",
    "UDMARemoteCopyParams",
]
