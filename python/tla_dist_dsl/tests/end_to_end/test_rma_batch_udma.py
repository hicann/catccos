"""Real rma.batch UDMA acceptance; --list needs no native imports.

Run with torchrun on an idle direct-connected Ascend950 pair (three for multi-pe).
Shared Jetty and relay must be disabled in the matching SHMEM runtime.
"""

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    name: str
    mode: str = "put"
    dtype: str = "float32"
    count: int = 5
    capacity: int = 3
    rows: int = 1
    columns: int = 16
    stride: int = 16
    mixed: bool = False
    empty_tail: bool = False
    mixed_dtype: bool = False
    queues: int = 1
    multi_pe: bool = False
    rounds: int = 1


def iter_cases():
    for mode in ("get", "put"):
        for dtype in ("float32", "bfloat16"):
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
                f"padded/{mode}/{dtype}", mode, dtype, rows=2, columns=13, stride=24
            )
            yield Case(f"empty-tail/{mode}/{dtype}", mode, dtype, empty_tail=True)
        yield Case(f"mixed-dtype/{mode}", mode, mixed_dtype=True)
        yield Case(f"multi-qp/{mode}", mode, queues=2)
        yield Case(f"multi-pe/{mode}", mode, multi_pe=True, queues=2)
        yield Case(f"sq-wrap/{mode}", mode, count=32770)
        yield Case(f"cq-rounds/{mode}", mode, count=8193, rounds=5)


def make_kernel():
    from catlass import tla
    from test_remote_copy_udma import make_control

    from catccos import tla_dist

    @tla.kernel
    def kernel(
        dst: tla.Tensor,
        src: tla.Tensor,
        dst_bf: tla.Tensor,
        src_bf: tla.Tensor,
        count: tla.Int32,
        peer: tla.Int32,
        rank: tla.Int32,
        world: tla.Int32,
        case: tla.Constexpr[Case],
    ):
        control = make_control(offset=True)
        shape = tla.make_shape(case.rows, case.columns)
        if tla.const_expr(case.mixed):
            with tla.cube():
                tla.pipe_barrier(tla.pipes.ALL)
        with tla.vector():
            tla_dist.barrier_all()
            for repetition in tla.range(case.rounds):
                if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:  # noqa: SIM102 - DSL predicate boundary
                    # Only rank zero initiates multi-PE cases, with a distinct
                    # target range for each runtime-selected PE/QP.
                    if not case.multi_pe or rank == 0:
                        peers = world - 1 if case.multi_pe else 1
                        for p in tla.range(peers):
                            selected = p + 1 if case.multi_pe else peer
                            for q in tla.range(case.queues):
                                params = tla_dist.params.UDMARemoteCopyParams(
                                    qp_idx=q, ub_workspace=control, event_id=0
                                )
                                with tla_dist.rma.batch(
                                    selected, params, max_wqes=case.capacity
                                ) as batch:
                                    for index in tla.range(count):
                                        # Runtime if and loop exercise state
                                        # persistence; each tile has unique data.
                                        if index >= 0:
                                            offset = (
                                                p * case.queues + q
                                            ) * count + index
                                            # Catlass tile_view coord is in tile
                                            # units (core_api.py:6169); rows=2
                                            # therefore starts at 2*offset.
                                            coord = tla.make_coord(offset, 0)
                                            target = tla.tile_view(dst, shape, coord)
                                            source = tla.tile_view(src, shape, coord)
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
                                                if tla.const_expr(case.mode == "get"):
                                                    batch.get_nbi(other_dst, other_src)
                                                else:
                                                    batch.put_nbi(other_dst, other_src)
                                    if tla.const_expr(case.empty_tail):
                                        # View outside the valid root is clipped
                                        # to zero origin rows, producing no WQE.
                                        empty = tla.make_coord(count, 0)
                                        if tla.const_expr(case.mode == "get"):
                                            batch.get_nbi(
                                                tla.tile_view(dst, shape, empty),
                                                tla.tile_view(src, shape, empty),
                                            )
                                        else:
                                            batch.put_nbi(
                                                tla.tile_view(dst, shape, empty),
                                                tla.tile_view(src, shape, empty),
                                            )
                        # Several independently submitted batches share one
                        # completion boundary per actual PE/QP.
                        for p in tla.range(peers):
                            selected = p + 1 if case.multi_pe else peer
                            for q in tla.range(case.queues):
                                params = tla_dist.params.UDMARemoteCopyParams(qp_idx=q)
                                tla_dist.quiet(selected, params)
                tla_dist.barrier_all()

    return kernel


def run_case(runtime, kernel, case):
    torch, shmem = runtime.torch, runtime.shmem
    peers = runtime.world_size - 1 if case.multi_pe else 1
    total_rows = max(1, case.count * case.rows * case.queues * peers)
    allocations = []
    try:
        tensors = []
        expected = []
        original = []
        for dtype_name in (case.dtype, "bfloat16"):
            dtype = getattr(torch, dtype_name)
            src = shmem.symmetric_tensor((total_rows, case.stride), dtype)
            dst = shmem.symmetric_tensor((total_rows, case.stride), dtype)
            allocations.extend((src, dst))
            # Raw finite, signed-zero and NaN patterns avoid numeric comparison
            # hiding a payload corruption. Per-rank/per-element distinguishers.
            raw_dtype = torch.int16 if dtype == torch.bfloat16 else torch.int32
            raw = torch.arange(total_rows * case.stride, dtype=torch.int64).reshape(
                total_rows, case.stride
            )
            raw = ((raw * 17 + 257 * runtime.rank) % 8192).to(raw_dtype)
            raw[0, 0] = -32768 if dtype == torch.bfloat16 else -2147483648
            if case.stride > 1:
                raw[0, 1] = 32705 if dtype == torch.bfloat16 else 2143289345
            src.view(raw_dtype).copy_(raw.to(src.device))
            dst.view(raw_dtype).fill_(-1)
            tensors.extend((dst, src))
            original.append(raw.clone())
            expected.append(torch.full_like(raw, -1))
        from test_remote_copy_udma import _tensor

        from catccos import tla_dist

        arguments = [_tensor(runtime, tensor, True) for tensor in tensors]
        scalars = [
            tla_dist.Int32(case.count),
            tla_dist.Int32((runtime.rank + 1) % runtime.world_size),
            tla_dist.Int32(runtime.rank),
            tla_dist.Int32(runtime.world_size),
        ]
        artifact = runtime.compile(
            kernel,
            *arguments,
            *scalars,
            case,
            arch_scope="aic.c310" if case.mixed else "aiv.c310",
        )
        runtime.launch(artifact, *arguments, *scalars)
        for slot, ((dst, src), own, want) in enumerate(
            zip(zip(tensors[::2], tensors[1::2]), original, expected)
        ):
            active = slot == 0 or case.mixed_dtype
            for p in range(peers):
                remote = (
                    p + 1
                    if case.multi_pe
                    else (runtime.rank + (1 if case.mode == "get" else -1))
                    % runtime.world_size
                )
                receives = active and (
                    not case.multi_pe
                    or (
                        runtime.rank == 0
                        if case.mode == "get"
                        else runtime.rank == p + 1
                    )
                )
                source_rank = (
                    remote if case.mode == "get" else (0 if case.multi_pe else remote)
                )
                raw = torch.arange(total_rows * case.stride, dtype=torch.int64).reshape(
                    total_rows, case.stride
                )
                raw = ((raw * 17 + 257 * source_rank) % 8192).to(want.dtype)
                raw[0, 0] = -32768 if want.dtype == torch.int16 else -2147483648
                raw[0, 1] = 32705 if want.dtype == torch.int16 else 2143289345
                if receives and case.count:
                    start = p * case.queues * case.count * case.rows
                    stop = start + case.queues * case.count * case.rows
                    want[start:stop, : case.columns] = raw[start:stop, : case.columns]
            runtime.assert_equal(dst.view(want.dtype), want)
            runtime.assert_equal(src.view(own.dtype), own)
    finally:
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
    with initialized_runtime() as runtime:
        if any(case.multi_pe for case in cases) and runtime.world_size < 3:
            # Three-PE acceptance must be explicitly selected on three ranks.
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
