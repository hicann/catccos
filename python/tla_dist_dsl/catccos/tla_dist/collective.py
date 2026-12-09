# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Collective device communication operations."""

from __future__ import annotations

from catlass import core_api as _core
from catlass import runtime as _runtime
from catlass._mlir import ir as mlir_ir  # type: ignore[import-not-found]
from catlass.base_dsl.op import dsl_user_op
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError

from ._comm import _as_integer_value, _create_dist_op

__all__ = ["barrier", "barrier_all", "sync", "sync_all"]


def _collective(name, transport, team, loc):
    _core._require_frontend_state(name)
    _runtime._require_enclosing_region(name, "vector")
    if _runtime._has_enclosing_region("vec.func"):
        raise TlaLoweringError(f"{name} requires the scalar body of tla.vector()")
    if not isinstance(transport, str):
        if team is not None or name.endswith("_all"):
            raise TlaLoweringError(f"{name} expects a transport name")
        team, transport = transport, "auto"  # sync(team) and barrier(team)
    transport = transport.lower()
    supported = ("auto", "rdma", "mte") if name.startswith("tla_dist.sync") else ("auto", "rdma")
    if transport not in supported:
        raise TlaLoweringError(f"{name} requires transport in {supported}, got {transport!r}")
    if team is None and not name.endswith("_all"):
        name += "_all"
    operands = [] if team is None else [_as_integer_value(team, 32, loc=loc)]
    attrs = {} if transport == "auto" else {"transport": mlir_ir.StringAttr.get(transport)}
    _create_dist_op(name, operands=operands, attributes=attrs, loc=loc)


@dsl_user_op
def sync(transport: str | IndexLike = "auto", team: IndexLike | None = None, *, loc=None) -> None:
    """Synchronize AIVs of team (default WORLD) using auto, mte or rdma."""
    _collective("tla_dist.sync", transport, team, loc)


@dsl_user_op
def sync_all(transport: str = "auto", *, loc=None) -> None:
    """Synchronize AIVs of all ranks using auto, mte or rdma."""
    _collective("tla_dist.sync_all", transport, None, loc)


@dsl_user_op
def barrier(transport: str | IndexLike = "auto", team: IndexLike | None = None, *, loc=None) -> None:
    """Complete pending communication and synchronize the team (default WORLD)."""
    _collective("tla_dist.barrier", transport, team, loc)


@dsl_user_op
def barrier_all(transport: str = "auto", *, loc=None) -> None:
    """Complete pending communication and synchronize all ranks using auto or rdma."""
    _collective("tla_dist.barrier_all", transport, None, loc)
