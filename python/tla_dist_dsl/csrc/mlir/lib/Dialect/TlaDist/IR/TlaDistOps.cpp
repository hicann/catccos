// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "Dialect/TlaDist/IR/TlaDistOps.h"

#include "Dialect/Tla/IR/TlaOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

#define GET_OP_CLASSES
#include "tla_dist/Ops.cpp.inc"

mlir::LogicalResult tla_dist::ShmemPtrOp::verify()
{
    auto src = getPtr().getType();
    auto dst = getRemote().getType();
    if (src.getAddrspace() != ::AddressSpace::gm || dst.getAddrspace() != ::AddressSpace::gm)
        return emitOpError("requires GM input and result pointers");
    if (src.getPointee() != dst.getPointee())
        return emitOpError("result pointee type must match the input pointee type");
    if (!dst.getAlignment() || dst.getAlignment() != src.getAlignment())
        return emitOpError("result alignment must be positive and match the input alignment");
    if (!getOperation()->getParentOfType<::tla::VectorOp>() || getOperation()->getParentOfType<::tla::VecFuncOp>())
        return emitOpError("requires the scalar body of a tla.vector region");
    return mlir::success();
}

namespace {

mlir::LogicalResult verifyPeQuery(mlir::Operation* op)
{
    if (!op->getParentOfType<tla::VectorOp>() || op->getParentOfType<tla::VecFuncOp>())
        return op->emitOpError("requires the scalar body of a tla.vector region");
    return mlir::success();
}

mlir::LogicalResult verifySignalOrWait(mlir::Operation* op, tla::PtrType ptrType, mlir::Type valueType, bool signal)
{
    if (!op->getParentOfType<tla::VectorOp>() || op->getParentOfType<tla::VecFuncOp>())
        return op->emitOpError("requires the scalar body of a tla.vector region");
    if (ptrType.getAddrspace() != ::AddressSpace::gm)
        return op->emitOpError("requires a GM pointer");
    mlir::Type pointeeType = ptrType.getPointee();
    if (signal && !pointeeType.isSignlessInteger(32))
        return op->emitOpError("requires an Int32 signal word");
    if (pointeeType.isF32() && valueType.isF32())
        return mlir::success();
    if (auto integerType = llvm::dyn_cast<mlir::IntegerType>(pointeeType)) {
        unsigned width = integerType.getWidth();
        if ((width == 8 || width == 16 || width == 32 || width == 64) && valueType.isSignlessInteger(width))
            return mlir::success();
    }
    return op->emitOpError("requires a matching integer or Float32 comparison value");
}

} // namespace

mlir::LogicalResult tla_dist::MyPeOp::verify() { return verifyPeQuery(getOperation()); }

mlir::LogicalResult tla_dist::NPesOp::verify() { return verifyPeQuery(getOperation()); }

mlir::LogicalResult tla_dist::TeamMyPeOp::verify() { return verifyPeQuery(getOperation()); }

mlir::LogicalResult tla_dist::TeamNPesOp::verify() { return verifyPeQuery(getOperation()); }

mlir::LogicalResult tla_dist::SignalOp::verify()
{
    return verifySignalOrWait(getOperation(), getAddr().getType(), getValue().getType(), true);
}

mlir::LogicalResult tla_dist::SignalWaitOp::verify()
{
    return verifySignalOrWait(getOperation(), getAddr().getType(), getValue().getType(), true);
}

mlir::LogicalResult tla_dist::WaitOp::verify()
{
    return verifySignalOrWait(getOperation(), getAddr().getType(), getValue().getType(), false);
}

mlir::LogicalResult tla_dist::WaitUntilOp::verify()
{
    return verifySignalOrWait(getOperation(), getAddr().getType(), getValue().getType(), false);
}
