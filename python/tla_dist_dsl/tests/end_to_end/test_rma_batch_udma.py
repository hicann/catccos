# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""UDMA batch correctness; --list needs no native imports.

Launch on an idle Ascend950 direct pair, or three ranks for multi-pe. Disable
Shared Jetty and relay. No kernel-side collective follows quiet: GET consumes
its destination and PUT overwrites its source before host rank coordination.
"""

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    name: str
    mode: str = "put"
    dtype: str = "float32"
    count: int = 5
    capacity: int | None = 3  # None exercises the public default argument.
    rows: int = 1
    columns: int = 16
    stride: int = 16
    mixed: bool = False
    empty_tail: bool = False
    mixed_dtype: bool = False
    queues: int = 1
    multi_pe: bool = False
    rounds: int = 1
    sparse: bool = False
    middle_empty: bool = False
    observe: bool = False
    reuse: bool = False
    long_short: bool = False
    parallel: bool = False
    dst_stride: int = 0
    scopes: int = 1

    @property
    def output_stride(self):
        return self.dst_stride or self.stride

    def total_rows(self, world=2):
        peers = world - 1 if self.multi_pe else 1
        return max(1, self.count * self.rows * self.queues * peers * self.scopes)

    @property
    def large(self):
        return self.columns * (2 if self.dtype == "bfloat16" else 4) > 256 * 1024 * 1024

    def live(self, index, modulus=3, phase=1):
        return not ((self.sparse or self.middle_empty) and index % modulus == phase)


def iter_cases():
    for mode in ("get", "put"):
        for dtype in ("float32", "bfloat16"):
            completion = {"observe": mode == "get", "reuse": mode == "put"}
            for mixed in (False, True):
                for count in (0, 1, 3, 4, 11):
                    yield Case(
                        f"basic/{mode}/{dtype}/{'mix' if mixed else 'aiv'}/{count}",
                        mode,
                        dtype,
                        count,
                        mixed=mixed,
                    )
                yield Case(
                    f"completion/{mode}/{dtype}/{'mix' if mixed else 'aiv'}",
                    mode,
                    dtype,
                    mixed=mixed,
                    **completion,
                )
            yield Case(
                f"padded/{mode}/{dtype}",
                mode,
                dtype,
                rows=2,
                columns=13,
                stride=24,
                dst_stride=32,
                **completion,
            )
            yield Case(f"empty-tail/{mode}/{dtype}", mode, dtype, empty_tail=True)
            yield Case(
                f"sparse/{mode}/{dtype}",
                mode,
                dtype,
                count=11,
                sparse=True,
                **completion,
            )
            yield Case(
                f"middle-empty/{mode}/{dtype}",
                mode,
                dtype,
                count=11,
                middle_empty=True,
                **completion,
            )
            for capacity in (None, 1, 3, 4, 8):
                label = "default" if capacity is None else str(capacity)
                yield Case(
                    f"capacity/{mode}/{dtype}/{label}",
                    mode,
                    dtype,
                    count=17,
                    capacity=capacity,
                    **completion,
                )
            yield Case(
                f"parallel-qp/{mode}/{dtype}",
                mode,
                dtype,
                queues=2,
                parallel=True,
                **completion,
            )
            for large in (False, True):
                # One logical long request, followed by a genuine short tail.
                # The large request itself produces two physical WQEs.
                size = (256 if large else 4) * 1024 * 1024 + 64
                columns = size // (2 if dtype == "bfloat16" else 4)
                yield Case(
                    f"{'large-segment' if large else 'long-short'}/{mode}/{dtype}",
                    mode,
                    dtype,
                    count=1,
                    columns=columns,
                    stride=columns + 32,
                    long_short=True,
                    **completion,
                )
        yield Case(f"mixed-dtype/{mode}", mode, mixed_dtype=True)
        yield Case(f"multi-qp/{mode}", mode, queues=2)
        yield Case(
            f"scope-reuse/{mode}",
            mode,
            scopes=3,
            observe=mode == "get",
            reuse=mode == "put",
        )
        yield Case(f"multi-pe/{mode}", mode, multi_pe=True, queues=2)
        yield Case(f"sq-wrap/{mode}", mode, count=32770)
        yield Case(f"cq-rounds/{mode}", mode, count=8193, rounds=12)


def make_kernel():
    # The pinned AST planner recognizes DSL modules in function globals.
    # Lazy global imports keep --list portable without capturing module aliases.
    global tla, tla_dist
    from catlass import tla

    from catccos import tla_dist

    @tla.jit
    def copy_local(dst, src, local, load, store, first, rows, columns):
        # Separate MTE resources observe or destroy payload immediately after
        # quiet. Completion flags finish this copy before kernel exit.
        shape = tla.make_shape(1, 2048)
        for row in tla.range(first, first + rows):
            for column in tla.range((columns + 2047) // 2048):
                coord = tla.make_coord(row, column)
                source = tla.tile_view(src, shape, coord)
                target = tla.tile_view(dst, shape, coord)
                tla.copy(local, source)
                tla.set_flag(load)
                tla.wait_flag(load)
                tla.copy(target, local)
                tla.set_flag(store)
                tla.wait_flag(store)

    @tla.kernel
    def kernel(
        dst: tla.Tensor,
        src: tla.Tensor,
        dst_bf: tla.Tensor,
        src_bf: tla.Tensor,
        observed: tla.Tensor,
        replacement: tla.Tensor,
        count: tla.Int32,
        peer: tla.Int32,
        rank: tla.Int32,
        world: tla.Int32,
        modulus: tla.Int32,
        phase: tla.Int32,
        case: tla.Constexpr[Case],
    ):
        capacity = 4 if case.capacity is None else case.capacity
        # A 32-byte-aligned UB subview, with 64*capacity bytes after its offset.
        ptr = tla.allocate(32 * capacity, tla.Float32, tla.AddressSpace.ub, 32)
        root = tla.make_tensor(
            ptr,
            tla.make_layout(
                tla.make_shape(2, 16 * capacity),
                tla.make_stride(16 * capacity, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        control = tla.tile_view(
            root, tla.make_shape(1, 16 * capacity), tla.make_coord(1, 0)
        )
        dtype = tla.BFloat16 if case.dtype == "bfloat16" else tla.Float32
        local_ptr = tla.allocate(2048, dtype, tla.AddressSpace.ub, 32)
        local = tla.make_tensor(
            local_ptr,
            tla.make_layout(
                tla.make_shape(1, 2048),
                tla.make_stride(2048, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        load = tla.flag("batch_observe_load", tla.pipes.MTE2, tla.pipes.MTE3, id=1)
        store = tla.flag("batch_observe_store", tla.pipes.MTE3, tla.pipes.MTE2, id=1)
        shape = tla.make_shape(case.rows, case.columns)
        options = {} if case.capacity is None else {"max_wqes": case.capacity}
        if tla.const_expr(case.mixed):
            with tla.cube():
                tla.pipe_barrier(tla.pipes.ALL)
        with tla.vector():
            block = tla.arch.block_idx()
            first_q = block if case.parallel else 0
            end_q = block + 1 if case.parallel else case.queues
            for repetition in tla.range(case.rounds):
                if (  # noqa: SIM102 - DSL predicate boundary
                    block < (2 if case.parallel else 1)
                    and tla.arch.sub_block_idx() == 0
                ):
                    if not case.multi_pe or rank == 0:
                        peers = world - 1 if case.multi_pe else 1
                        for p in tla.range(peers):
                            selected = p + 1 if case.multi_pe else peer
                            for q in tla.range(first_q, end_q):
                                params = tla_dist.params.UDMARemoteCopyParams(
                                    qp_idx=q, ub_workspace=control, event_id=0
                                )
                                for scope in tla.range(case.scopes):
                                    with tla_dist.rma.batch(
                                        selected, params, **options
                                    ) as batch:
                                        for index in tla.range(count):
                                            if (
                                                not case.sparse
                                                or index % modulus != phase
                                            ):
                                                offset = (
                                                    (p * case.queues + q) * case.scopes
                                                    + scope
                                                ) * count + index
                                                # tile_view coordinates are tile units:
                                                # rows=2 starts at 2*offset, without overlap.
                                                row = (
                                                    offset
                                                    if not case.middle_empty
                                                    or index % modulus != phase
                                                    else count
                                                    * peers
                                                    * case.queues
                                                    * case.scopes
                                                )
                                                coord = tla.make_coord(row, 0)
                                                target = tla.tile_view(
                                                    dst, shape, coord
                                                )
                                                source = tla.tile_view(
                                                    src, shape, coord
                                                )
                                                if tla.const_expr(case.mode == "get"):
                                                    batch.get_nbi(target, source)
                                                else:
                                                    batch.put_nbi(target, source)
                                                if tla.const_expr(case.mixed_dtype):
                                                    other_dst = tla.tile_view(
                                                        dst_bf, shape, coord
                                                    )
                                                    other_src = tla.tile_view(
                                                        src_bf, shape, coord
                                                    )
                                                    if tla.const_expr(
                                                        case.mode == "get"
                                                    ):
                                                        batch.get_nbi(
                                                            other_dst, other_src
                                                        )
                                                    else:
                                                        batch.put_nbi(
                                                            other_dst, other_src
                                                        )
                                        if tla.const_expr(case.empty_tail):
                                            empty_coord = tla.make_coord(count, 0)
                                            if tla.const_expr(case.mode == "get"):
                                                batch.get_nbi(
                                                    tla.tile_view(
                                                        dst, shape, empty_coord
                                                    ),
                                                    tla.tile_view(
                                                        src, shape, empty_coord
                                                    ),
                                                )
                                            else:
                                                batch.put_nbi(
                                                    tla.tile_view(
                                                        dst, shape, empty_coord
                                                    ),
                                                    tla.tile_view(
                                                        src, shape, empty_coord
                                                    ),
                                                )
                                        if tla.const_expr(case.long_short):
                                            small = tla.make_shape(1, 16)
                                            tail = tla.make_coord(0, case.columns // 16)
                                            if tla.const_expr(case.mode == "get"):
                                                batch.get_nbi(
                                                    tla.tile_view(dst, small, tail),
                                                    tla.tile_view(src, small, tail),
                                                )
                                            else:
                                                batch.put_nbi(
                                                    tla.tile_view(dst, small, tail),
                                                    tla.tile_view(src, small, tail),
                                                )
                        for wait_peer in tla.range(peers):
                            wait_target = wait_peer + 1 if case.multi_pe else peer
                            for wait_qp in tla.range(first_q, end_q):
                                wait_params = tla_dist.params.UDMARemoteCopyParams(
                                    qp_idx=wait_qp
                                )
                                tla_dist.quiet(wait_target, wait_params)
                        # No barrier/collective intervenes here or follows these
                        # observations. Parallel AIVs touch disjoint queue rows.
                        first = (
                            first_q * count * case.rows * case.scopes
                            if case.parallel
                            else 0
                        )
                        rows = (
                            count * case.rows * case.scopes
                            if case.parallel
                            else count * case.rows * peers * case.queues * case.scopes
                        )
                        if tla.const_expr(case.observe):
                            copy_local(
                                observed,
                                dst,
                                local,
                                load,
                                store,
                                first,
                                rows,
                                case.output_stride,
                            )
                        if tla.const_expr(case.reuse):
                            copy_local(
                                src,
                                replacement,
                                local,
                                load,
                                store,
                                first,
                                rows,
                                case.stride,
                            )

    return kernel


PAYLOAD_ADDRESS_BITS = 27
PAYLOAD_MAX_RANKS = 8
PAYLOAD_SLOTS = 4


def _payload_domain(rank, bits, slot):
    if bits not in (16, 32):
        raise ValueError("payload requires 16-bit or 32-bit storage words")
    if not 0 <= rank < PAYLOAD_MAX_RANKS or not 0 <= slot < PAYLOAD_SLOTS:
        raise ValueError("payload domain requires rank < 8 and slot < 4")
    return (rank << PAYLOAD_ADDRESS_BITS) | (slot << 30)


def payload_word(index, rank, bits, slot=0):
    """Reference word; adjacent BF16 words encode one full 32-bit tag.

    Tag fields are address[26:0], rank[29:27], slot[31:30]. The two
    signed-zero/NaN words are explicit exceptions to address uniqueness.
    """
    domain = _payload_domain(rank, bits, slot)
    address = index if bits == 32 else index // 2
    if index < 0 or address >= 1 << PAYLOAD_ADDRESS_BITS:
        raise ValueError("payload address exceeds its 27-bit domain")
    if index == 0:
        return -(1 << (bits - 1))
    if index == 1:
        return 32705 if bits == 16 else 2143289345
    word = ((address | domain) * 0x9E3779B1) & 0xFFFFFFFF
    if bits == 16:
        word = (word >> (16 if index % 2 else 0)) & 0xFFFF
    return word - (1 << bits) if word >= 1 << (bits - 1) else word


def payload_at(torch, index, rank, bits, slot=0, special_start=0):
    domain = _payload_domain(rank, bits, slot)
    address = index if bits == 32 else index // 2
    if bool((index < 0).any()) or bool((address >= 1 << PAYLOAD_ADDRESS_BITS).any()):
        raise ValueError("payload address exceeds its 27-bit domain")
    tag = address | domain
    # Split the product to keep intermediate CPU int64 values below 2**63,
    # including the rank7/slot3/domain-end boundary.
    word = (((tag & 0xFFFF) * 0x9E3779B1) + (((tag >> 16) * 0x79B1) << 16)) & 0xFFFFFFFF
    if bits == 16:
        word = (word >> ((index % 2) * 16)) & 0xFFFF
    result = word.to(torch.int16 if bits == 16 else torch.int32)
    result[index == special_start] = -(1 << (bits - 1))
    result[index == special_start + 1] = 32705 if bits == 16 else 2143289345
    return result


def payload(torch, count, start, rank, bits, slot=0, special_start=0):
    return payload_at(
        torch,
        torch.arange(start, start + count, dtype=torch.int64),
        rank,
        bits,
        slot,
        special_start,
    )


def kernel_type_args(case, world=2):
    """The same fake arguments drive compile-only tests for every real case."""
    from catlass import tla

    def tensor(dtype, rows, stride):
        return tla.make_fake_tensor(
            dtype,
            (rows, stride),
            (stride, 1),
            addrspace=tla.AddressSpace.gm,
            layout_tag=tla.arch.RowMajor,
        ).mark_layout_dynamic()

    rows = case.total_rows(world)
    dtype = tla.BFloat16 if case.dtype == "bfloat16" else tla.Float32
    other_rows = rows if case.mixed_dtype else 1
    other_stride = case.stride if case.mixed_dtype else 16
    tensors = (
        tensor(dtype, rows, case.output_stride),
        tensor(dtype, rows, case.stride),
        tensor(tla.BFloat16, other_rows, other_stride),
        tensor(tla.BFloat16, other_rows, other_stride),
        tensor(
            dtype,
            rows if case.observe else 1,
            case.output_stride if case.observe else 16,
        ),
        tensor(dtype, rows if case.reuse else 1, case.stride if case.reuse else 16),
    )
    return (
        *tensors,
        tla.Int32(case.count),
        tla.Int32(1),
        tla.Int32(0),
        tla.Int32(world),
        tla.Int32(3),
        tla.Int32(1),
        case,
    )


def run_case(runtime, kernel, case):
    from catlass import tla
    from test_remote_copy_udma import _tensor

    torch, shmem = runtime.torch, runtime.shmem
    peers = runtime.world_size - 1 if case.multi_pe else 1
    rows = case.total_rows(runtime.world_size)
    guard = 0 if case.columns > 1 << 20 else 1
    allocations = []
    roots = []
    arguments = []
    chunk = 1 << 20
    try:
        preparation_error = None
        try:
            for slot, dtype_name in enumerate((case.dtype, "bfloat16")):
                active = slot == 0 or case.mixed_dtype
                nrows, source_stride, target_stride = (
                    (rows, case.stride, case.output_stride) if active else (1, 16, 16)
                )
                dtype = getattr(torch, dtype_name)
                bits = 16 if dtype == torch.bfloat16 else 32
                raw_dtype = torch.int16 if bits == 16 else torch.int32
                src_root = shmem.symmetric_tensor(
                    (nrows + 2 * guard, source_stride), dtype
                )
                dst_root = shmem.symmetric_tensor(
                    (nrows + 2 * guard, target_stride), dtype
                )
                allocations.extend((src_root, dst_root))
                src = src_root[guard : guard + nrows]
                dst = dst_root[guard : guard + nrows]
                flat = src_root.view(raw_dtype).flatten()
                for start in range(0, flat.numel(), chunk):
                    flat[start : start + chunk].copy_(
                        payload(
                            torch,
                            min(chunk, flat.numel() - start),
                            start,
                            runtime.rank,
                            bits,
                            slot,
                            special_start=guard * source_stride,
                        ).to(src.device)
                    )
                dst_root.view(raw_dtype).fill_(-1)
                arguments.extend(
                    (_tensor(runtime, dst, True), _tensor(runtime, src, True))
                )
                roots.append((dst_root, src_root, nrows, bits, slot, active))
            primary_dtype = getattr(torch, case.dtype)
            observed = torch.empty(
                (rows, case.output_stride) if case.observe else (1, 16),
                dtype=primary_dtype,
                device=src.device,
            )
            observed.view(
                torch.int16 if case.dtype == "bfloat16" else torch.int32
            ).fill_(-1)
            replacement = torch.empty(
                (rows, case.stride) if case.reuse else (1, 16),
                dtype=primary_dtype,
                device=src.device,
            )
            raw_replacement = replacement.view(
                torch.int16 if case.dtype == "bfloat16" else torch.int32
            ).flatten()
            for start in range(0, raw_replacement.numel(), chunk):
                raw_replacement[start : start + chunk].copy_(
                    payload(
                        torch,
                        min(chunk, raw_replacement.numel() - start),
                        start,
                        runtime.rank,
                        16 if case.dtype == "bfloat16" else 32,
                        3,
                    ).to(src.device)
                )
            arguments.extend(
                (_tensor(runtime, observed, True), _tensor(runtime, replacement, True))
            )
            scalars = [
                tla.Int32(case.count),
                tla.Int32((runtime.rank + 1) % runtime.world_size),
                tla.Int32(runtime.rank),
                tla.Int32(runtime.world_size),
                tla.Int32(3),
                tla.Int32(1),
            ]
        except Exception as exc:  # noqa: BLE001 - gather preparation failures on every rank
            preparation_error = (
                f"batch input preparation failed: {type(exc).__name__}: {exc}"
            )
        runtime.check_errors(preparation_error)
        artifact = runtime.compile(
            kernel,
            *arguments,
            *scalars,
            case,
        )
        runtime.launch(
            artifact, *arguments, *scalars, block_num=2 if case.parallel else 1
        )
        # Expected results are checked in bounded chunks, including prefix/suffix
        # rows and row padding. Large requests never materialize a huge int64 oracle.
        for dst_root, src_root, nrows, bits, slot, active in roots:
            raw_dtype = torch.int16 if bits == 16 else torch.int32
            for source in (False, True):
                root = src_root if source else dst_root
                stride = root.shape[1]
                flat = root.view(raw_dtype).flatten()
                for start in range(0, flat.numel(), chunk):
                    size = min(chunk, flat.numel() - start)
                    index = torch.arange(start, start + size, dtype=torch.int64)
                    row, column = index // stride - guard, index % stride
                    valid = (row >= 0) & (row < nrows)
                    if source:
                        want = payload(
                            torch,
                            size,
                            start,
                            runtime.rank,
                            bits,
                            slot,
                            special_start=guard * stride,
                        )
                        if slot == 0 and case.reuse and case.count:
                            # Guard positions are not overwritten; use a valid
                            # dummy address there before applying the valid mask.
                            replacement_index = (index - guard * stride).clamp_min(0)
                            replaced = payload_at(
                                torch, replacement_index, runtime.rank, bits, 3
                            )
                            want[valid] = replaced[valid]
                    else:
                        want = torch.full((size,), -1, dtype=raw_dtype)
                        tiles = row // case.rows
                        live = (
                            valid
                            & active
                            & (tiles < case.count * case.scopes * case.queues * peers)
                        )
                        if case.sparse or case.middle_empty:
                            live &= (tiles % max(1, case.count)) % 3 != 1
                        live &= column < case.columns + (16 if case.long_short else 0)
                        for p in range(peers):
                            receives = not case.multi_pe or (
                                runtime.rank == 0
                                if case.mode == "get"
                                else runtime.rank == p + 1
                            )
                            if receives:
                                source_rank = (
                                    (
                                        p + 1
                                        if case.multi_pe
                                        else (runtime.rank + 1) % runtime.world_size
                                    )
                                    if case.mode == "get"
                                    else (
                                        0
                                        if case.multi_pe
                                        else (runtime.rank - 1) % runtime.world_size
                                    )
                                )
                                selected = live & (
                                    tiles
                                    // max(1, case.count * case.scopes * case.queues)
                                    == p
                                )
                                # Source and destination may have different row strides.
                                source_index = (row + guard) * case.stride + column
                                words = payload_at(
                                    torch,
                                    source_index,
                                    source_rank,
                                    bits,
                                    slot,
                                    special_start=guard * case.stride,
                                )
                                want[selected] = words[selected]
                    runtime.assert_equal(flat[start : start + size], want)
            if slot == 0 and case.observe:
                observed_flat = observed.view(raw_dtype).flatten()
                dst_flat = dst_root[guard : guard + nrows].view(raw_dtype).flatten()
                for start in range(0, observed_flat.numel(), chunk):
                    # dst has already been independently compared to the oracle.
                    runtime.assert_equal(
                        observed_flat[start : start + chunk],
                        dst_flat[start : start + chunk].cpu(),
                    )
    finally:
        torch.npu.synchronize()
        runtime.dist.barrier()
        for tensor in reversed(allocations):
            shmem.free(tensor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case", default="")
    args = parser.parse_args()
    cases = [case for case in iter_cases() if args.case in case.name]
    if not cases:
        parser.error("no matching case")
    if args.list:
        for case in cases:
            print(case.name)
        print(f"{len(cases)} cases")
        return 0
    from test_remote_copy_udma import initialized_runtime

    kernel = make_kernel()
    heap_size = (
        768 * 1024 * 1024 if any(case.large for case in cases) else 64 * 1024 * 1024
    )
    with initialized_runtime(heap_size=heap_size) as runtime:
        if not 2 <= runtime.world_size <= PAYLOAD_MAX_RANKS:
            raise RuntimeError("payload domains support 2 through 8 ranks")
        if any(case.multi_pe for case in cases) and runtime.world_size < 3:
            cases = [case for case in cases if not case.multi_pe]
            if not cases:
                raise RuntimeError("selected multi-pe acceptance requires three ranks")
            if runtime.rank == 0:
                print("PENDING multi-pe: requires three ranks", flush=True)
        for case in cases:
            if runtime.rank == 0:
                print(f"RUN {case.name}", flush=True)
            run_case(runtime, kernel, case)
            if runtime.rank == 0:
                print(f"PASS {case.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
