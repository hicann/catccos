# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared operand and attribute builders for device communication."""

from __future__ import annotations

from typing import Any

from catlass import core_api as _core
from catlass._mlir import ir as mlir_ir  # type: ignore[import-not-found]
from catlass.base_dsl.typing import Numeric
from catlass.execution_lowering import TlaLoweringError
from catlass.tla.typing import Tensor

from .compiler import _native_pipeline


def _create_dist_op(name: str, *, loc: mlir_ir.Location | None = None, **kwargs: Any) -> mlir_ir.Operation:
    context = loc.context if loc is not None else mlir_ir.Context.current
    if not context.is_registered_operation(name):
        _native_pipeline().load_dist_dialect(context)
    return mlir_ir.Operation.create(name, loc=loc, **kwargs)


def _as_integer_value(value: Any, width: int, *, loc: mlir_ir.Location | None) -> mlir_ir.Value:
    """Normalize a PE or count operand to the integer width used by the dialect."""
    resolved = _core._resolve_bound_value(value)
    signed = True
    if isinstance(resolved, Numeric):
        if not type(resolved).is_integer:
            raise TlaLoweringError(f"expected an integer communication operand, got {type(resolved).__name__}")
        signed = type(resolved).signed
        resolved = resolved.value if isinstance(resolved.value, (bool, int)) else resolved.ir_value(loc=loc)

    result_type = mlir_ir.IntegerType.get_signless(width)
    if isinstance(resolved, (bool, int)):
        # IntegerAttr.get takes an int64_t. Preserve the bits of uint64 literals.
        if width == 64 and 1 << 63 <= resolved < 1 << 64:
            resolved -= 1 << 64
        return mlir_ir.Operation.create(
            "arith.constant",
            results=[result_type],
            attributes={"value": mlir_ir.IntegerAttr.get(result_type, int(resolved))},
            loc=loc,
        ).results[0]
    if isinstance(resolved, mlir_ir.Value):
        if isinstance(resolved.type, mlir_ir.IndexType):
            return mlir_ir.Operation.create(
                "arith.index_cast", operands=[resolved], results=[result_type], loc=loc
            ).results[0]
        if mlir_ir.IntegerType.isinstance(resolved.type):
            source_type = mlir_ir.IntegerType(resolved.type)
            if not source_type.is_signless:
                # Preserve signedness for extension before converting to signless bits.
                signed = source_type.is_signed
                resolved = mlir_ir.Operation.create(
                    "builtin.unrealized_conversion_cast",
                    operands=[resolved],
                    results=[mlir_ir.IntegerType.get_signless(source_type.width)],
                    loc=loc,
                ).results[0]
            if resolved.type == result_type:
                return resolved
            cast_name = "arith.trunci"
            if source_type.width < width:
                cast_name = "arith.extsi" if signed else "arith.extui"
            return mlir_ir.Operation.create(cast_name, operands=[resolved], results=[result_type], loc=loc).results[0]
    raise TlaLoweringError(f"expected an i{width}-like communication operand, got {type(value).__name__}")


def _tensor_descriptor(value: mlir_ir.Value) -> Any | None:
    try:
        return _core._tla_tensor_type_for_mlir_value(value)
    except TlaLoweringError:
        return None


def _build_scratch_operands(
    operation_name: str,
    required: bool,
    ub_workspace: Tensor | None,
    event_id: int | None,
    element_type: Any | None = None,
) -> list[mlir_ir.Value]:
    if required and (ub_workspace is None or event_id is None):
        raise TlaLoweringError(f"{operation_name} requires both a UB scratch tensor and event_id")
    if not required and (ub_workspace is not None or event_id is not None):
        raise TlaLoweringError(f"{operation_name}: this route does not accept ub_workspace or event_id")

    operands = []
    if ub_workspace is not None:
        _core._require_category(operation_name, "ub_workspace", ub_workspace, "tensor", 3)
        ub_value = _core._as_value(ub_workspace)
        ub_desc = _tensor_descriptor(ub_value)
        if ub_desc is None:
            raise TlaLoweringError(f"{operation_name} requires a UB tensor descriptor")
        if ub_desc.addrspace.lower() != "ub":
            raise TlaLoweringError(f"{operation_name} requires its scratch tensor in UB")
        if element_type is not None and str(ub_desc.element_type) != str(element_type):
            raise TlaLoweringError(f"{operation_name} requires identical src/UB dtypes")
        operands.append(ub_value)

    return operands


def _event_id_attr(operation_name: str, event_id: int) -> mlir_ir.IntegerAttr:
    value = _core._resolve_bound_value(event_id)
    if isinstance(value, Numeric) and type(value).is_integer:
        value = value.value
    if not isinstance(value, int) or isinstance(value, bool):
        raise TlaLoweringError(f"{operation_name}: event_id must be a compile-time integer")
    if not 0 <= value < 8:
        raise TlaLoweringError(f"{operation_name}: event_id must be in range 0..7")
    return mlir_ir.IntegerAttr.get(mlir_ir.IntegerType.get_signless(32), value)
