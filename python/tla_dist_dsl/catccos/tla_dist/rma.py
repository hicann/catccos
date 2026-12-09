# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""One-sided remote memory access operations."""

from __future__ import annotations

from catlass import core_api as _core
from catlass import runtime as _runtime
from catlass._mlir import ir as mlir_ir  # type: ignore[import-not-found]
from catlass.base_dsl.op import dsl_user_op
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

__all__ = ["get_nbi", "put_nbi"]


def _build_nbi(
    dst: Tensor,
    src: Tensor,
    pe: IndexLike,
    params: RemoteCopyParams,
    mode: str,
    loc: mlir_ir.Location | None,
) -> None:
    operation_name = f"tla_dist.{mode}_nbi"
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
