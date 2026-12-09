# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Two-PE device collective and signal/wait tests on directly connected Ascend 950 NPUs."""

import argparse
import ctypes
import os

from catccos import tla_dist  # isort: skip
from catlass import tla

SENTINEL = -37
SIGNAL_INDEX = 3
INITIAL_SIGNAL = 5


@tla.kernel
def collective_visibility(words: tla.Tensor, observed: tla.Tensor, rank: tla.Int32, pe: tla.Int32, team: tla.Int32):
    with tla.cube():
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        for phase in tla.range(6):
            # Use a new word for each rendezvous so a fast PE cannot overwrite a slower PE's input.
            if tla.arch.sub_block_idx() == 0:
                tla.arch.store_bypass_dcache(words.ptr + phase, rank * 100 + phase)
            if phase == 0:
                tla_dist.sync(team)
            elif phase == 1:
                tla_dist.sync("mte", team)
            elif phase == 2:
                tla_dist.sync_all()
            elif phase == 3:
                tla_dist.sync_all("mte")
            elif phase == 4:
                tla_dist.barrier(team)
            else:
                tla_dist.barrier_all()
            if tla.arch.sub_block_idx() == 0:
                remote = tla_dist.shmem_ptr(words.ptr + phase, pe)
                observed[0, phase] = tla.arch.load_bypass_dcache(remote)


@tla.kernel
def signal_exchange(
    words: tla.Tensor,
    observed: tla.Tensor,
    rank: tla.Int32,
    pe: tla.Int32,
    update: tla.Constexpr[str],
    wait: tla.Constexpr[str],
    local: tla.Constexpr[bool],
):
    with tla.cube():
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            word = tla.tile_view(words, tla.make_shape(1, 1), tla.make_coord(0, SIGNAL_INDEX))
            outgoing = 17 + rank * 14
            incoming = 17 + pe * 14
            if tla.const_expr(update == "add"):
                op = tla_dist.SIGNAL_ADD
                incoming = incoming + INITIAL_SIGNAL
            else:
                op = tla_dist.SIGNAL_SET

            # PE 1 must observe the request before it sends the reply to PE 0.
            if tla.const_expr(local):
                tla_dist.signal_op(word, outgoing, op, pe)
            elif rank == 0:
                tla_dist.signal_op(word, outgoing, op, pe)
            if tla.const_expr(wait == "signal_wait"):
                observed[0, 0] = tla_dist.signal_wait(word, tla_dist.CMP_EQ, incoming)
            elif tla.const_expr(wait == "wait_op"):
                tla_dist.wait_op(word, tla_dist.CMP_GE, incoming)
                observed[0, 0] = tla.arch.load_bypass_dcache(words.ptr + SIGNAL_INDEX)
            else:
                tla_dist.wait(word, INITIAL_SIGNAL)
                observed[0, 0] = tla.arch.load_bypass_dcache(words.ptr + SIGNAL_INDEX)
            if tla.const_expr(not local):
                if rank == 1:
                    tla_dist.signal_op(word, outgoing, op, pe)


def run_case(runtime, allocate, case):
    torch = runtime.torch
    rank = runtime.rank
    local = case == "local-add/signal_wait"
    pe = rank if local else 1 - rank
    error = None
    try:
        words = allocate((1, 8), torch.int32)
        words.fill_(SENTINEL)
        observed = torch.full_like(words, SENTINEL)
        expected_words = torch.full((1, 8), SENTINEL, dtype=torch.int32)
        expected_observed = expected_words.clone()
        if case == "collectives":
            for phase in range(6):
                expected_words[0, phase] = rank * 100 + phase
                expected_observed[0, phase] = pe * 100 + phase
        else:
            update, wait = case.removeprefix("local-").split("/")
            words[0, SIGNAL_INDEX] = INITIAL_SIGNAL
            incoming = 17 + pe * 14 + (INITIAL_SIGNAL if update == "add" else 0)
            expected_words[0, SIGNAL_INDEX] = incoming
            expected_observed[0, 0] = incoming
        args = (
            tla.from_dlpack(words, layout_tag=tla.arch.RowMajor),
            tla.from_dlpack(observed, layout_tag=tla.arch.RowMajor),
            tla.Int32(rank),
            tla.Int32(pe),
        )
    except Exception as exc:  # noqa: BLE001 - propagate preparation failures to both ranks
        error = f"input preparation failed: {exc}"
    runtime.check_errors(error)

    if case == "collectives":
        from shmem_fixture import cleanup_after

        shmem = runtime.shmem

        def create_team():
            team = shmem.team_split_strided(shmem.ACLSHMEM_TEAM_WORLD, 0, 1, runtime.world_size)
            if team < 0:
                raise RuntimeError(f"status {team}")
            return team

        team = runtime.phases.run("team_split_strided", create_team, uncertain_on_error=True)

        def destroy_team():
            if runtime.phases.usable:
                runtime.phases.run(
                    "team_destroy",
                    lambda: shmem.team_destroy(team),
                    uncertain_on_error=True,
                )

        with cleanup_after(destroy_team):
            args = (*args, tla.Int32(team))
            artifact = runtime.compile(collective_visibility, *args)
            runtime.launch(artifact, *args)
    else:
        artifact = runtime.compile(signal_exchange, *args, update, wait, local)
        runtime.launch(artifact, *args)
    runtime.assert_equal(words, expected_words)
    runtime.assert_equal(observed, expected_observed)


def supports_peer_dma_add(runtime):
    # AscendCL exposes this query in its C API. SIGNAL_ADD uses MTE DMA_ADD for Int32.
    dma_add = ctypes.c_int(30)  # ACL_RT_ATOMIC_OPERATION_DMA_ADD
    capabilities = ctypes.c_uint32()
    device = runtime.torch.npu.current_device()
    status = ctypes.CDLL("libascendcl.so").aclrtDeviceGetP2PAtomicCapabilities(
        ctypes.byref(capabilities), ctypes.byref(dma_add), 1, device, 1 - device
    )
    runtime.check_errors(f"DMA_ADD capability query failed: {status}" if status else None)
    supported = [None] * runtime.world_size
    int32 = (1 << 0) | (1 << 5)  # ACL_RT_ATOMIC_CAPABILITY_SIGNED | ACL_RT_ATOMIC_CAPABILITY_SCALAR32
    runtime.dist.all_gather_object(supported, (capabilities.value & int32) == int32)
    return all(supported)


def main():
    cases = ("collectives", "set/wait", "set/wait_op", "set/signal_wait", "local-add/signal_wait", "add/signal_wait")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=cases, help="run one case (default: run all)")
    options = parser.parse_args()
    if os.environ.get("WORLD_SIZE") != "2" or "LOCAL_RANK" not in os.environ:
        parser.error("launch with torchrun --standalone --nproc-per-node=2")
    from test_remote_copy_mte import initialized_runtime

    selected_cases = (options.case,) if options.case else cases
    with initialized_runtime() as runtime:
        runtime.phases.agree("signal synchronization cases", selected_cases)
        for case in selected_cases:
            if case == "add/signal_wait" and not supports_peer_dma_add(runtime):
                if runtime.rank == 0:
                    print(f"SKIP {case}: peer DMA_ADD unavailable", flush=True)
                continue
            if runtime.rank == 0:
                print(f"RUN  {case}", flush=True)
            with runtime.allocations() as allocate:
                run_case(runtime, allocate, case)
            if runtime.rank == 0:
                print(f"PASS {case}", flush=True)


if __name__ == "__main__":
    main()
