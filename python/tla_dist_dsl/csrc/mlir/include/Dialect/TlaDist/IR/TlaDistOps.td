// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This file is a part of the CANN Open Software.
// Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "Dialect/TlaDist/IR/TlaDistDialect.td"

class TlaDist_Op<string mnemonic, list<Trait> traits = []>
    : Op<TlaDistDialect, mnemonic, traits>;

def TlaDist_Ptr : Type<CPred<"::llvm::isa<::tla::PtrType>($_self)">,
                       "!tla.ptr", "::tla::PtrType">;

def TlaDist_ShmemPtrOp : TlaDist_Op<"shmem_ptr", [MemoryEffects<[MemRead]>]> {
  let summary = "Translate a symmetric GM pointer to its pointer on a PE";
  let arguments = (ins TlaDist_Ptr:$ptr, I32:$pe);
  let results = (outs TlaDist_Ptr:$remote);
  let assemblyFormat = [{
    $ptr `,` $pe attr-dict `:` qualified(type($ptr)) `->` qualified(type($remote))
  }];
  let hasVerifier = 1;
}

class TlaDist_PeQuery<string name, dag args> : TlaDist_Op<name, [MemoryEffects<[MemRead]>]> {
  let arguments = args;
  let results = (outs I32:$value);
  let hasVerifier = 1;
}

def TlaDist_MyPeOp : TlaDist_PeQuery<"my_pe", (ins)>;
def TlaDist_NPesOp : TlaDist_PeQuery<"n_pes", (ins)>;
def TlaDist_TeamMyPeOp : TlaDist_PeQuery<"team_my_pe", (ins I32:$team)>;
def TlaDist_TeamNPesOp : TlaDist_PeQuery<"team_n_pes", (ins I32:$team)>;

class TlaDist_NbiOp<string mnemonic>
    : TlaDist_Op<mnemonic, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins AnyType:$dst, AnyType:$src, I32:$pe, I32:$qp_idx,
                       Optional<AnyType>:$ub_tensor,
                       OptionalAttr<ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<7>]>>:$event_id,
                       StrAttr:$transport,
                       OptionalAttr<UnitAttr>:$atomic_add,
                       OptionalAttr<UnitAttr>:$compact);
  let assemblyFormat = [{
    $dst `,` $src `,` $pe `,` $qp_idx (`,` $ub_tensor^)? attr-dict
    `:` type($dst) `,` type($src) `,` type($pe) `,` type($qp_idx)
    (`,` type($ub_tensor)^)?
  }];
}

def TlaDist_GetNbiOp : TlaDist_NbiOp<"get_nbi"> {
  let summary = "Read a tile from the source PE into the local destination asynchronously";
}

def TlaDist_PutNbiOp : TlaDist_NbiOp<"put_nbi"> {
  let summary = "Write a local tile to the destination PE asynchronously";
}

// A lexical submission boundary; completion remains an explicit quiet.
def TlaDist_RmaBatchOp : TlaDist_Op<"rma_batch", [SingleBlock]> {
  let arguments = (ins I64:$pe, I64:$qp_idx, AnyType:$ub_tensor,
      ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<7>]>:$event_id,
      I32Attr:$max_wqes, StrAttr:$transport);
  let regions = (region AnyRegion:$body);
  let hasVerifier = 1;
}

def TlaDist_BatchEndOp : TlaDist_Op<"batch_end", [Terminator]> {
  let hasVerifier = 1;
}

class TlaDist_BatchNbiOp<string name>
    : TlaDist_Op<name, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins AnyType:$dst, AnyType:$src);
  let hasVerifier = 1;
}

def TlaDist_BatchGetNbiOp : TlaDist_BatchNbiOp<"batch_get_nbi">;
def TlaDist_BatchPutNbiOp : TlaDist_BatchNbiOp<"batch_put_nbi">;

def TlaDist_QuietOp
    : TlaDist_Op<"quiet", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Wait for requests submitted to one PE";
  let arguments = (ins I32:$pe, I32:$qp_idx, Optional<AnyType>:$ub_tensor,
                       OptionalAttr<ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<7>]>>:$event_id,
                       StrAttr:$transport);
  let assemblyFormat = [{
    $pe `,` $qp_idx (`,` $ub_tensor^)? attr-dict `:` type($pe) `,` type($qp_idx)
    (`,` type($ub_tensor)^)?
  }];
}

class TlaDist_WorldCollective<string name>
    : TlaDist_Op<name, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins DefaultValuedStrAttr<StrAttr, "auto">:$transport);
  let assemblyFormat = "attr-dict";
}

class TlaDist_TeamCollective<string name>
    : TlaDist_Op<name, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins I32:$team, DefaultValuedStrAttr<StrAttr, "auto">:$transport);
  let assemblyFormat = "$team attr-dict";
}

def TlaDist_SyncOp : TlaDist_TeamCollective<"sync">;
def TlaDist_SyncAllOp : TlaDist_WorldCollective<"sync_all">;
def TlaDist_BarrierOp : TlaDist_TeamCollective<"barrier">;
def TlaDist_BarrierAllOp : TlaDist_WorldCollective<"barrier_all">;

class TlaDist_SignalOrWaitOp<string name, dag args>
    : TlaDist_Op<name, [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = args;
  let hasVerifier = 1;
}

def TlaDist_SignalOp : TlaDist_SignalOrWaitOp<"signal_op",
    (ins TlaDist_Ptr:$addr, I32:$value, I32:$op, I32:$pe)>;

def TlaDist_SignalWaitOp : TlaDist_SignalOrWaitOp<"signal_wait",
    (ins TlaDist_Ptr:$addr, I32:$cmp, I32:$value)> {
  let results = (outs I32:$observed);
}

def TlaDist_WaitOp : TlaDist_SignalOrWaitOp<"wait",
    (ins TlaDist_Ptr:$addr, AnyType:$value)>;

def TlaDist_WaitUntilOp : TlaDist_SignalOrWaitOp<"wait_op",
    (ins TlaDist_Ptr:$addr, I32:$cmp, AnyType:$value)>;
