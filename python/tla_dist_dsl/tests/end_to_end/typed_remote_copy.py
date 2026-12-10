# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run with torchrun on two or more ranks. Check padded rows and guard regions bit for bit."""

import argparse
from dataclasses import dataclass

from catccos import tla_dist  # isort: skip
from catlass import tla


@dataclass(frozen=True)
class Case:
    dtype: type
    mode: str
    transport: str


@tla.kernel
def copy_chunks(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32, case: tla.Constexpr[Case]):
    if tla.const_expr(case.transport == "mte"):
        row_elements = 32 // (case.dtype.width // 8)
        row_pitch = (13 + row_elements - 1) // row_elements * row_elements
        base = tla.allocate(2 * row_pitch, case.dtype, tla.AddressSpace.ub, 32)
        scratch = tla.make_tensor(
            base,
            tla.make_layout(tla.make_shape(2, row_pitch), tla.make_stride(row_pitch, 1), layoutTag=tla.arch.RowMajor),
        )
        reuse = tla.flag("reuse", tla.pipes.MTE3, tla.pipes.MTE2, id=0)
    else:
        base = tla.allocate(256, tla.UInt8, tla.AddressSpace.ub, 32)
        scratch = tla.make_tensor(
            base, tla.make_layout(tla.make_shape(1, 256), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor)
        )
    with tla.cube():
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        tla_dist.barrier_all()
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            for part in tla.range(2):
                start = tla.make_coord(1 + part * 2, 32)
                shape = tla.make_shape(2, 13)
                source = tla.get_tile(src, start, shape)
                target = tla.get_tile(dst, start, shape)
                if tla.const_expr(case.transport == "mte"):
                    params = tla_dist.params.MTERemoteCopyParams(ub_workspace=scratch, event_id=0)
                elif tla.const_expr(case.transport == "rdma"):
                    params = tla_dist.params.RDMARemoteCopyParams(qp_idx=part, ub_workspace=scratch, event_id=0)
                else:
                    params = tla_dist.params.UDMARemoteCopyParams(qp_idx=part, ub_workspace=scratch, event_id=0)
                if tla.const_expr(case.mode == "get"):
                    tla_dist.get_nbi(target, source, peer, params)
                else:
                    tla_dist.put_nbi(target, source, peer, params)
                if tla.const_expr(case.transport == "mte"):
                    tla.set_flag(reuse)
                    tla.wait_flag(reuse)
                else:
                    tla_dist.quiet(peer, params)
        tla_dist.barrier_all()


def source_bits(torch, rank, dtype):
    limits = torch.iinfo(dtype)
    words = [limits.min, limits.max, -1, 0, 1, 1 << (limits.bits - 3), rank + 7]
    if dtype == torch.int64:
        # Raw binary64 words for +infinity and a quiet NaN with a payload.
        words.extend((0x7FF0000000000000, 0x7FF8000000000123))
    indices = torch.arange(6 * 64).reshape(6, 64)
    return torch.tensor(words, dtype=dtype)[(indices + rank) % len(words)]


def run(runtime, case):
    torch = runtime.torch
    # Compare raw signed storage on the host. This also covers unsigned values
    # above INT64_MAX without relying on NPU unsigned arithmetic.
    storage = getattr(torch, f"int{case.dtype.width}")
    peer = (runtime.rank + 1) % runtime.world_size
    owner = peer if case.mode == "get" else (runtime.rank - 1) % runtime.world_size
    with runtime.allocations() as allocate:
        src = allocate((6, 64), storage)
        dst = allocate((6, 96), storage)
        src.copy_(source_bits(torch, runtime.rank, storage))
        initial = torch.full((6, 96), 3, dtype=storage)
        dst.copy_(initial)
        args = [tla.from_dlpack(t, element_type=case.dtype, layout_tag=tla.arch.RowMajor) for t in (dst, src)]
        args.append(tla.Int32(peer))
        artifact = runtime.compile(copy_chunks, *args, case)
        runtime.launch(artifact, *args)
        expected = initial.clone()
        expected[1:5, 32:45] = source_bits(torch, owner, storage)[1:5, 32:45]
        runtime.assert_equal(dst, expected)
        runtime.assert_equal(src, source_bits(torch, runtime.rank, storage))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", required=True, choices=("mte", "udma", "rdma"))
    args = parser.parse_args()
    if args.transport == "mte":
        from test_remote_copy_mte import initialized_runtime
    elif args.transport == "rdma":
        from test_remote_copy_rdma import initialized_runtime
    else:
        from test_remote_copy_udma import initialized_runtime
    with initialized_runtime() as runtime:
        if runtime.world_size < 2:
            raise ValueError("typed_remote_copy requires at least two ranks")
        types = ["Float16", "BFloat16", "Float32", "Float64", "Char"]
        types.extend(f"{sign}{bits}" for bits in (8, 16, 32, 64) for sign in ("Int", "UInt"))
        for name in types:
            dtype = tla_dist.Char if name == "Char" else getattr(tla, name)
            for mode in ("get", "put"):
                run(runtime, Case(dtype, mode, args.transport))
            if runtime.rank == 0:
                print(f"{name} {args.transport} GET/PUT passed", flush=True)


if __name__ == "__main__":
    main()
