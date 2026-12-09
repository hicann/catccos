# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""One-sided remote memory access operations."""

from __future__ import annotations

from contextlib import AbstractContextManager
from contextvars import ContextVar
from dataclasses import dataclass, replace

from catlass import core_api as _core
from catlass import runtime as _runtime
from catlass._mlir import ir as mlir_ir  # type: ignore[import-not-found]
from catlass.base_dsl.op import dsl_user_op
from catlass.base_dsl.typing import Numeric
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError
from catlass.params import AtomicMode
from catlass.tla.typing import Tensor

from ._comm import (
    _as_integer_value,
    _build_scratch_operands,
    _create_dist_op,
    _event_id_attr,
    _tensor_descriptor,
)
from .params import (
    MTERemoteCopyParams,
    RDMARemoteCopyParams,
    RemoteCopyParams,
    UDMARemoteCopyParams,
)

__all__ = ["batch", "get_nbi", "put_nbi"]

_active_batch: ContextVar[RmaBatch | None] = ContextVar("tla_dist_rma_batch", default=None)


def _build_nbi(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: RemoteCopyParams,
    mode: str,
    loc: mlir_ir.Location | None,
    *,
    _batch_copy: bool = False,
) -> None:
    operation_name = f"tla_dist.{mode}_nbi"
    if _active_batch.get() is not None and not _batch_copy:
        raise TlaLoweringError("use batch.put_nbi/get_nbi inside an RMA batch")
    if isinstance(params, MTERemoteCopyParams):
        transport = "mte"
        qp_idx = 0
        compact = params.compact
        if not isinstance(compact, bool):
            raise TlaLoweringError(f"{operation_name}: compact must be a bool")
        if compact and params.atomic_mode != AtomicMode.NONE:
            raise TlaLoweringError(f"{operation_name}: compact copy does not support atomic ADD")
    elif isinstance(params, (UDMARemoteCopyParams, RDMARemoteCopyParams)):
        transport = "udma" if isinstance(params, UDMARemoteCopyParams) else "rdma"
        qp_idx = params.qp_idx
        compact = False
        if params.atomic_mode != AtomicMode.NONE:
            raise TlaLoweringError(f"{operation_name}: atomic ADD is only supported for MTE")
    else:
        raise TlaLoweringError(
            f"{operation_name} requires MTERemoteCopyParams, UDMARemoteCopyParams or RDMARemoteCopyParams"
        )
    if params.atomic_mode not in (AtomicMode.NONE, AtomicMode.ADD):
        raise TlaLoweringError(f"{operation_name}: atomic_mode must be AtomicMode.NONE or AtomicMode.ADD")
    _core._require_category(operation_name, "dst", dst, "tensor", 0)
    _core._require_category(operation_name, "src", src, "tensor", 1)
    _core._require_frontend_state(operation_name)
    _runtime._require_enclosing_region(operation_name, "vector")
    dst_value, src_value = map(_core._as_value, (dst, src))
    dst_desc, src_desc = map(_tensor_descriptor, (dst_value, src_value))
    if dst_desc is None or src_desc is None:
        raise TlaLoweringError(f"{operation_name} requires tensor descriptors")
    route = (src_desc.addrspace.lower(), dst_desc.addrspace.lower())
    if route not in (("gm", "gm"), ("gm", "ub"), ("ub", "gm")):
        raise TlaLoweringError(f"{operation_name} requires GM -> GM, GM -> UB, or UB -> GM")
    if route != ("gm", "gm"):
        if transport != "mte":
            raise TlaLoweringError(f"{operation_name}: GM <-> UB is only supported for MTE")
        required_mode = "get" if route == ("gm", "ub") else "put"
        if mode != required_mode:
            route_name = "GM -> UB" if required_mode == "get" else "UB -> GM"
            raise TlaLoweringError(f"{operation_name}: {route_name} requires {required_mode}_nbi")
    if str(src_desc.element_type) != str(dst_desc.element_type):
        raise TlaLoweringError(f"{operation_name} requires identical src/dst dtypes")
    if (
        src_desc.layout_tag.replace("_", "").lower() != "rowmajor"
        or dst_desc.layout_tag.replace("_", "").lower() != "rowmajor"
    ):
        raise TlaLoweringError(f"{operation_name} currently requires row-major tensors")
    for name, desc in (("src", src_desc), ("dst", dst_desc)):
        column_stride = _core._flatten_tla_tuple(desc.stride)[-1]
        # Dynamic metadata is checked against the materialized SSA descriptor
        # by communication lowering; a RowMajor tag alone is insufficient.
        if column_stride is not None and column_stride != 1:
            raise TlaLoweringError(f"{operation_name} requires {name} column stride of 1")
    if str(src_desc.element_type) not in ("bf16", "f32", "i32", "u32", "ui32"):
        raise TlaLoweringError(f"{operation_name} supports only bf16, f32, i32 and ui32 tensors")
    if transport != "mte" and str(src_desc.element_type) not in ("bf16", "f32"):
        raise TlaLoweringError(f"{operation_name}: RDMA/UDMA support only bf16 and f32 tensors")
    if compact and route != ("ub", "gm"):
        raise TlaLoweringError(f"{operation_name}: compact requires UB -> GM")
    if params.atomic_mode == AtomicMode.ADD and str(src_desc.element_type) != "f32":
        raise TlaLoweringError(f"{operation_name}: atomic ADD currently requires f32 tensors")
    if params.atomic_mode == AtomicMode.ADD and route[1] != "gm":
        raise TlaLoweringError(f"{operation_name}: atomic ADD requires a GM destination")

    if _batch_copy:
        mlir_ir.Operation.create(
            f"tla_dist.batch_{mode}_nbi", operands=[dst_value, src_value], loc=loc
        )
        return

    operands = [
        dst_value,
        src_value,
        _as_integer_value(pe, 32, loc=loc),
        _as_integer_value(qp_idx, 32, loc=loc),
    ]
    operands.extend(
        _build_scratch_operands(
            operation_name,
            route == ("gm", "gm"),
            params.ub_workspace,
            params.event_id,
            src_desc.element_type if transport == "mte" else None,
        )
    )

    attributes: dict[str, mlir_ir.Attribute] = {
        "transport": mlir_ir.StringAttr.get(transport),
    }
    if params.event_id is not None:
        attributes["event_id"] = _event_id_attr(operation_name, params.event_id)
    if params.atomic_mode == AtomicMode.ADD:
        attributes["atomic_add"] = mlir_ir.UnitAttr.get()
    if compact:
        attributes["compact"] = mlir_ir.UnitAttr.get()
    _create_dist_op(
        operation_name,
        operands=operands,
        attributes=attributes,
        loc=loc,
    )


@dsl_user_op
def get_nbi(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: RemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Read src on the target PE into local dst using the transport and workspace specified by params."""
    _build_nbi(dst, src, pe, params, "get", loc)


@dsl_user_op
def put_nbi(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: RemoteCopyParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Write local src to dst on the target PE using the transport and workspace specified by params."""
    _build_nbi(dst, src, pe, params, "put", loc)


def _batch_queue_operand(value, name, loc):
    resolved = _core._resolve_bound_value(value)
    constant = resolved.value if isinstance(resolved, Numeric) else resolved
    if isinstance(constant, int) and not -(1 << 31) <= constant < (1 << 31):
        raise TlaLoweringError(f"rma.batch: constant {name} is outside the Int32 rank/QP range")
    # Preserve dynamic IndexLike width until release validation. In particular,
    # 2**32+1 must never wrap to a valid rank or queue index.
    return _as_integer_value(value, 64, loc=loc)


@dataclass(init=False, repr=False, eq=False)
class RmaBatch:
    """Build-time owner of one lexical batch's actual device resources.

    Catlass accepts structured captures that contain a TLA tensor handle.
    Declaring the captured resources exposes the real params.ub_workspace
    tensor to that protocol; methods emit IR rather than execute transfers
    during tracing. Runtime pending state remains in the private device slot.
    """

    _pe: IndexLike
    _params: UDMARemoteCopyParams
    _max_wqes: int
    _loc: mlir_ir.Location | None

    def __init__(self, pe, params, max_wqes, loc):
        self._pe, self._params, self._max_wqes, self._loc = pe, params, max_wqes, loc
        self._live = False
        self._used = False
        self._direction = None

    def __enter__(self):
        from ._batch_scope import validate_caller_scope

        if self._used or _active_batch.get() is not None:
            raise TlaLoweringError(
                "nested or reused RMA batch scopes are not supported"
            )
        validate_caller_scope(TlaLoweringError)
        # Snapshot the caller-owned mutable dataclass exactly once at entry.
        self._params = replace(self._params)
        if self._params.atomic_mode != AtomicMode.NONE:
            raise TlaLoweringError("rma.batch does not support atomic operations")
        _core._require_frontend_state("tla_dist.rma_batch")
        _runtime._require_enclosing_region("tla_dist.rma_batch", "vector")
        operands = [
            _batch_queue_operand(self._pe, "pe", self._loc),
            _batch_queue_operand(self._params.qp_idx, "qp_idx", self._loc),
        ]
        operands.extend(
            _build_scratch_operands(
                "tla_dist.rma_batch",
                True,
                self._params.ub_workspace,
                self._params.event_id,
            )
        )
        i32 = mlir_ir.IntegerType.get_signless(32)
        self._op = mlir_ir.Operation.create(
            "tla_dist.rma_batch",
            operands=operands,
            attributes={
                "transport": mlir_ir.StringAttr.get("udma"),
                "max_wqes": mlir_ir.IntegerAttr.get(i32, self._max_wqes),
                "event_id": _event_id_attr("tla_dist.rma_batch", self._params.event_id),
            },
            regions=1,
            loc=self._loc,
        )
        block = self._op.regions[0].blocks.append()
        self._ip = mlir_ir.InsertionPoint(block)
        self._ip.__enter__()
        self._token = _active_batch.set(self)
        self._live = self._used = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                mlir_ir.Operation.create("tla_dist.batch_end", loc=self._loc)
        finally:
            self._live = False
            _active_batch.reset(self._token)
            self._ip.__exit__(exc_type, exc, traceback)
        return False

    def _copy(self, dst, src, mode, loc):
        if not self._live or _active_batch.get() is not self:
            raise TlaLoweringError("RMA batch handle cannot escape its scope")
        if self._direction is not None and self._direction != mode:
            raise TlaLoweringError("an RMA batch must use one direction")
        self._direction = mode
        _build_nbi(dst, src, self._pe, self._params, mode, loc, _batch_copy=True)

    @dsl_user_op
    def put_nbi(
        self, dst: Tensor, src: Tensor, *, loc: mlir_ir.Location | None = None
    ) -> None:
        """Enqueue one local-to-remote tile in this batch."""
        self._copy(dst, src, "put", loc)

    @dsl_user_op
    def get_nbi(
        self, dst: Tensor, src: Tensor, *, loc: mlir_ir.Location | None = None
    ) -> None:
        """Enqueue one remote-to-local tile in this batch."""
        self._copy(dst, src, "get", loc)


def batch(
    pe: IndexLike,
    params: UDMARemoteCopyParams,
    *,
    max_wqes: int = 4,
    loc: mlir_ir.Location | None = None,
) -> AbstractContextManager[RmaBatch]:
    """Batch one PE/QP's GET or PUT requests; exit submits, quiet completes.

    Each physical batch holds at most max_wqes WQEs, using 64 bytes of UB per
    WQE. Different requests may have different supported dtypes. Keep PUT
    sources stable and do not read GET destinations until matching quiet.
    """
    if not isinstance(params, UDMARemoteCopyParams):
        raise TlaLoweringError("rma.batch requires UDMARemoteCopyParams")
    if params.atomic_mode != AtomicMode.NONE:
        raise TlaLoweringError("rma.batch does not support atomic operations")
    if (
        isinstance(max_wqes, bool)
        or not isinstance(max_wqes, int)
        or not 1 <= max_wqes <= 32757
    ):
        raise TlaLoweringError("max_wqes must be a compile-time integer in [1, 32757]")
    return RmaBatch(pe, params, max_wqes, loc)
