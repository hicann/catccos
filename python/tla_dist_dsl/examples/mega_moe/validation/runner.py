# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""单次 launch 的设备回归、离线 IR 导出和原生编译入口。"""

import argparse
import os
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from examples.common._rank_phases import (
    RankPhases,
    cleanup_after,
    tensor_spec,
    validate_uid,
)
from examples.mega_moe import mega_moe as example
from examples.mega_moe.constants import FLOAT32_MAX
from examples.mega_moe.layouts import FusedLayout
from examples.mega_moe.validation import combine_reference, reference
from examples.mega_moe.validation import frontend as upstream
from examples.mega_moe.validation.backend import check_outputs as check_second
from examples.mega_moe.weights import prepare_gmm1_weights


def _compile(cache_dir, force_recompile, *kernel_args):
    from catlass import bc_compile

    with patch.dict(
        os.environ,
        CATLASS_DSL_CACHE_DIR=str(cache_dir),
        CATLASS_DSL_FORCE_RECOMPILE="1" if force_recompile else "0",
    ):
        bc_compile.init()
        return upstream.tla_dist.compile(example.mega_moe, *kernel_args, **example.COMPILE_OPTIONS)


def run(args, layout):
    import torch
    import torch.distributed as dist

    rank, world = int(os.environ.get("RANK", "0")), layout.dispatch.world
    device = int(os.environ.get("LOCAL_RANK", str(args.device)))
    grouped = world > 1
    if grouped:
        dist.init_process_group("gloo", timeout=timedelta(seconds=300))
    phases = RankPhases(dist if grouped else None, world)
    initialized = False
    symmetric = {}

    def prepare_device():
        import torch_npu  # noqa: F401

        torch.npu.set_device(device)
        available = int(torch.npu.get_device_properties(device).cube_core_num)
        workers = available if args.block_num == -1 else args.block_num
        if not 1 <= workers <= available:
            raise ValueError(f"block-num must be 1..{available} or -1")
        if args.heap_size <= 0:
            raise ValueError("heap size must be positive")
        # 功能回归保留 BF16 诊断输出；benchmark 默认关闭诊断输出。
        device_layout = replace(layout, aiv_jobs=workers * 2, debug_intermediates=True)
        if args.m_groups_per_wave is None:
            budget = upstream.schedule.default_m_groups_per_wave(
                layout.dispatch.hidden, layout.intermediate, workers, layout.tokens
            )
            device_layout = replace(device_layout, m_groups_per_wave=budget)
        import shmem

        return shmem, device_layout, workers

    def cleanup():
        if initialized and phases.usable:
            phases.run("device completion before free", torch.npu.synchronize, uncertain_on_error=True)
            for tensor in reversed(symmetric.values()):
                phases.run(
                    "aclshmem_free_tensor",
                    shmem.aclshmem_free_tensor,
                    tensor,
                    uncertain_on_error=True,
                )
            phases.status("aclshmem_finalize", shmem.aclshmem_finalize, uncertain_on_error=True)

    def destroy_group():
        if grouped:
            dist.destroy_process_group()

    with cleanup_after(destroy_group), cleanup_after(cleanup):
        shmem, layout, workers = phases.run("device and SHMEM setup", prepare_device)
        phases.agree(
            "launch configuration",
            (
                layout,
                workers,
                args.heap_size,
                args.repeat,
                args.seed,
                args.pattern,
                args.epoch,
            ),
        )
        phases.status("set_conf_store_tls", lambda: shmem.set_conf_store_tls(False, ""))
        uid = phases.run("aclshmem_get_unique_id", lambda: shmem.aclshmem_get_unique_id() if rank == 0 else None)
        uid = phases.broadcast(uid)
        phases.run("validate SHMEM unique ID", lambda: validate_uid(uid))
        phases.status(
            "aclshmem_init_using_unique_id",
            lambda: shmem.aclshmem_init_using_unique_id(rank, world, args.heap_size, uid),
            uncertain_on_error=True,
        )
        initialized = True
        initial = phases.run("prepare workspace", lambda: reference.initial_workspace(layout, workers, args.epoch))

        # 所有 rank 使用相同顺序、shape 和 dtype 分配五个对称窗口。
        def allocate_symmetric(name):
            def preflight():
                tensor = initial[name]
                return tensor_spec(torch, tuple(tensor.shape), tensor.dtype)

            spec = phases.run(f"{name} workspace preflight", preflight)
            phases.agree(f"{name} symmetric allocation", spec)

            def allocate():
                symmetric[name] = shmem.aclshmem_create_tensor(spec[0], dtype=initial[name].dtype, device_id=device)

            phases.run("aclshmem_create_tensor", allocate, uncertain_on_error=True)

        for name in ("packed", "routes", "counts", "expanded", "rank_sync"):
            allocate_symmetric(name)

        def validate_iteration(iteration, artifact):
            epoch = 0x80 | ((args.epoch - 0x80 + 2 * iteration) & 127)

            def prepare_inputs():
                inputs = reference.make_inputs(layout, iteration, args.seed, args.pattern)
                raw = {
                    name: inputs[name][rank]
                    for name in (
                        "x_bytes",
                        "scale_bytes",
                        "topk_ids",
                        "weight2",
                        "weight_scales2",
                        "topk_weights",
                    )
                }
                raw["topk_ids"] = raw["topk_ids"].reshape(1, -1)
                w1, s1 = prepare_gmm1_weights(inputs["weights"][rank], inputs["weight_scales"][rank], layout)
                raw.update(weights=w1, weight_scales=s1)
                npu = {}
                for name, value in {**initial, **raw}.items():
                    if name in symmetric:
                        npu[name] = symmetric[name]
                        if iteration == 0 or name not in ("rank_sync", "counts"):
                            npu[name].copy_(value)
                    else:
                        npu[name] = value.to("npu")
                npu["count_ready"].fill_(17)
                npu["gmm1_ready"][:workers].fill_(17)
                for name in (
                    "dispatch_ready",
                    "activation_ready",
                    "quant_ready",
                    "gmm2_ready",
                ):
                    npu[name][
                        : layout.dispatch.experts_per_rank,
                        : layout.dispatch.ready_tiles * layout.dispatch.ready_words,
                    ].fill_(17)
                if layout.dispatch.max_output < world * layout.tokens * min(
                    layout.dispatch.topk, layout.dispatch.experts_per_rank
                ):
                    npu["expanded"][: layout.tokens * layout.dispatch.topk].fill_(17)
                views = [
                    upstream._to_tla(npu[name].view(torch.int32) if name == "packed" else npu[name])
                    for name in example.TENSOR_NAMES
                ]
                return inputs, raw, w1, s1, npu, views

            inputs, raw, w1, s1, npu, views = phases.run("prepare inputs", prepare_inputs)
            if artifact is None:
                artifact = phases.run(
                    "compilation",
                    _compile,
                    Path(args.cache_dir) / f"rank_{rank}",
                    args.force_recompile,
                    *views,
                    upstream.tla.Int32(rank),
                    layout,
                )
            phases.run("input synchronization", torch.npu.synchronize, uncertain_on_error=True)

            phases.run(
                "kernel submission",
                lambda: artifact(*views, upstream.tla.Int32(rank), layout, block_num=workers),
                uncertain_on_error=True,
            )
            phases.run("kernel completion", torch.npu.synchronize, uncertain_on_error=True)
            actual = phases.run("copy outputs to host", lambda: {name: value.cpu() for name, value in npu.items()})
            # 这些汇总都在唯一一次设备 launch 之后，仅用于结果验证与安全复用窗口。
            all_actual = phases.gather("gather outputs", actual)

            def check_outputs():
                first_inputs = {
                    "x_bytes": raw["x_bytes"],
                    "scale_bytes": raw["scale_bytes"],
                    "weights": w1,
                    "weight_scales": s1,
                    "topk_ids": raw["topk_ids"],
                }
                gold = reference.reference_all(inputs, layout, workers, epoch)[rank]
                upstream._check_outputs(actual, gold, first_inputs, layout)
                expected_output = gold["output"][: layout.tokens]
                del gold
                # 用设备激活单独检查量化字节和 GMM2，便于定位阶段误差。
                stage_gold = combine_reference.reference_gmm2_combine(
                    all_actual,
                    inputs["weight2"],
                    inputs["weight_scales2"],
                    inputs["topk_weights"],
                    layout,
                    workers,
                )[rank]
                second_actual = {
                    **actual,
                    "weights": actual["weight2"],
                    "weight_scales": actual["weight_scales2"],
                }
                check_second(
                    second_actual,
                    stage_gold,
                    {
                        "weights": inputs["weight2"][rank],
                        "weight_scales": inputs["weight_scales2"][rank],
                        "topk_weights": inputs["topk_weights"][rank],
                    },
                    layout,
                )
                # 传输单独逐位检查，裁剪掉的槽必须保持零，额外三行保留哨兵。
                expected = initial["expanded"].clone()
                for pe_result in all_actual:
                    rows = sum(reference.downstream.expert_rows_from_prefix(pe_result["prefix"], layout))
                    for row in range(rows):
                        dest, token, slot = pe_result["metadata"][row, :3].tolist()
                        if dest == rank:
                            expected[token * layout.dispatch.topk + slot] = pe_result["gmm2_output"][row]
                if not torch.equal(actual["expanded"], expected):
                    raise AssertionError("Combine PUT mismatch")
                reference.check_end_to_end_output(actual["output"][: layout.tokens], expected_output)

            phases.run(f"result comparison iteration {iteration}", check_outputs)
            return artifact

        artifact = None
        for iteration in range(args.repeat):
            artifact = validate_iteration(iteration, artifact)

        phases.run(
            "report result",
            lambda: print(
                f"rank={rank} passed=True launches=1 input=fp8 "
                f"tokens={layout.tokens} gmm2_lag={layout.gmm2_lag} aic_groups={workers} repeat={args.repeat}",
                flush=True,
            ),
        )
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (
        ("tokens", 513),
        ("hidden", 576),
        ("intermediate", 384),
        ("experts-per-rank", 3),
        ("topk", 2),
        ("world-size", 2),
        ("block-num", -1),
        ("device", 0),
        ("repeat", 2),
        ("heap-size", 1 << 28),
        ("ranks-per-node", 0),
    ):
        parser.add_argument("--" + name, type=int, default=default)
    for name in ("capacity", "max-output", "m-groups-per-wave"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--clamp-limit", type=float, default=FLOAT32_MAX)
    parser.add_argument("--epoch", type=lambda value: int(value, 0), default=0x81)
    parser.add_argument("--seed", type=int, default=reference.DEFAULT_SEED)
    parser.add_argument("--pattern", choices=("balanced", "random", "skewed"), default="balanced")
    parser.add_argument(
        "--cache-dir",
        default=str(Path(__file__).resolve().parents[3] / "artifacts/deepep_mega_moe/fused-cache"),
    )
    for name in ("force-recompile", "dump-tlair", "compile-only"):
        parser.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    world = args.world_size if args.dump_tlair or args.compile_only else int(os.environ.get("WORLD_SIZE", "1"))
    workers = 3 if args.block_num == -1 else args.block_num
    try:
        upstream._validate_launch(workers, args.epoch)
        if args.repeat <= 0:
            raise ValueError("repeat must be positive")
        budget = args.m_groups_per_wave
        if budget is None:
            budget = upstream.schedule.default_m_groups_per_wave(args.hidden, args.intermediate, workers, args.tokens)
        layout = FusedLayout(
            world=world,
            experts_per_rank=args.experts_per_rank,
            topk=args.topk,
            capacity=args.tokens + 3 if args.capacity is None else args.capacity,
            hidden=args.hidden,
            max_output=(world * args.tokens * args.topk if args.max_output is None else args.max_output),
            m_groups_per_wave=budget,
            ranks_per_node=args.ranks_per_node,
            intermediate=args.intermediate,
            tokens=args.tokens,
            clamp_limit=args.clamp_limit,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.dump_tlair:
        print(example.dump_tlair(layout, workers, args.epoch))
        return 0
    if args.compile_only:
        artifact = _compile(args.cache_dir, args.force_recompile, *example._fake_args(layout, workers, args.epoch))
        print(artifact.kernel_binary_path)
        return 0
    return run(args, layout)
