# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared host fixture for standalone communication tests."""

import os
import sys
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

# Support standalone torchrun scripts with an installed DSL wheel.
sys.path.append(str(Path(__file__).resolve().parents[2] / "examples" / "common"))
from _rank_phases import RankPhases, cleanup_after, tensor_spec, validate_uid


class Runtime:
    def __init__(self, torch, dsl, phases, shmem, local_rank):
        self.torch, self.dsl, self.phases, self.shmem = torch, dsl, phases, shmem
        self.dist = phases.dist
        self.rank = self.dist.get_rank()
        self.world_size = phases.world_size
        self.local_rank = local_rank

    def check_errors(self, error):
        self.phases.gather("input preparation", error=error)

    def compile(self, kernel, *args):
        return self.phases.run("compilation", self.dsl.compile, kernel, *args)

    def launch(self, artifact, *args):
        self.phases.run("input synchronization", self.torch.npu.synchronize, uncertain_on_error=True)
        self.phases.run("aclshmem_barrier_all", self.shmem.aclshmem_barrier_all, uncertain_on_error=True)

        self.phases.run("kernel submission", lambda: artifact(*args, block_num=1), uncertain_on_error=True)
        self.phases.run("kernel completion", self.torch.npu.synchronize, uncertain_on_error=True)

    def assert_equal(self, actual, expected):
        self.phases.run(
            "result comparison",
            lambda: self.torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0),
        )

    @contextmanager
    def allocations(self):
        tensors = []

        def allocate(shape, dtype=None):
            dtype = self.torch.float32 if dtype is None else dtype
            spec = self.phases.run("allocation preflight", lambda: tensor_spec(self.torch, shape, dtype))
            self.phases.agree(f"symmetric allocation {len(tensors)}", spec)

            def create():
                tensor = self.shmem.aclshmem_create_tensor(shape, dtype=dtype, device_id=self.local_rank)
                tensors.append(tensor)
                return tensor

            return self.phases.run("aclshmem_create_tensor", create, uncertain_on_error=True)

        def release():
            if not self.phases.usable:
                return
            self.phases.agree("symmetric allocation count", len(tensors), uncertain_on_mismatch=True)
            self.phases.run("device completion before free", self.torch.npu.synchronize, uncertain_on_error=True)
            for tensor in reversed(tensors):
                self.phases.run(
                    "aclshmem_free_tensor",
                    self.shmem.aclshmem_free_tensor,
                    tensor,
                    uncertain_on_error=True,
                )

        with cleanup_after(release):
            yield allocate


def _prepare_device(torch):
    import torch_npu  # noqa: F401 - register the NPU backend

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    device_name = torch.npu.get_device_name(local_rank)
    if "950" not in device_name:
        raise RuntimeError(f"communication kernels require Ascend 950, got {device_name}")
    import shmem

    return shmem, local_rank


def _initialize(shmem, phases, rank, transport):
    world_size, heap_bytes = phases.world_size, 64 * 1024 * 1024
    phases.status("set_conf_store_tls", lambda: shmem.set_conf_store_tls(False, ""))
    uid = phases.run("aclshmem_get_unique_id", lambda: shmem.aclshmem_get_unique_id() if rank == 0 else None)
    uid = phases.broadcast(uid)
    phases.run("validate SHMEM unique ID", lambda: validate_uid(uid))
    if transport == "mte":
        phases.status(
            "aclshmem_init_using_unique_id",
            lambda: shmem.aclshmem_init_using_unique_id(rank, world_size, heap_bytes, uid),
            uncertain_on_error=True,
        )
        return

    def prepare_attributes():
        engine = shmem.OpEngineType.ROCE if transport == "rdma" else shmem.OpEngineType.UDMA
        return shmem.UniqueId.from_bytes(uid), shmem.InitAttr(), engine

    native_uid, attr, engine = phases.run("prepare SHMEM initialization attributes", prepare_attributes)
    phases.status(
        "aclshmemx_set_attr_uniqueid_args",
        lambda: shmem.aclshmemx_set_attr_uniqueid_args(rank, world_size, heap_bytes, native_uid, attr),
    )
    phases.status("aclshmemx_set_qp_num", lambda: shmem.aclshmemx_set_qp_num(engine, 2))

    def init_mode():
        attr.option_attr.data_op_engine_type = engine
        return shmem.InitMode.UNIQUEID

    mode = phases.run("configure SHMEM data engine", init_mode)
    phases.status(
        "aclshmemx_init_attr",
        lambda: shmem.aclshmemx_init_attr(mode, attr),
        uncertain_on_error=True,
    )


@contextmanager
def initialized_runtime(transport):
    import torch

    from catccos import tla_dist

    dist = torch.distributed
    dist.init_process_group(backend="gloo", timeout=timedelta(seconds=180))
    with cleanup_after(dist.destroy_process_group), ExitStack() as cache:
        phases = RankPhases(dist, dist.get_world_size())
        phases.agree("SHMEM transport", transport)
        shmem, local_rank = phases.run("device and SHMEM setup", lambda: _prepare_device(torch))

        def prepare_cache():
            from catlass import bc_compile

            # Share the pinned CATLASS bitcode while isolating kernel artifacts by rank.
            bitcode = bc_compile.init().parent
            cache_dir = cache.enter_context(TemporaryDirectory(prefix=f"{transport}-e2e-"))
            (Path(cache_dir) / "bc").symlink_to(bitcode, target_is_directory=True)
            cache.enter_context(patch.dict(os.environ, CATLASS_DSL_CACHE_DIR=cache_dir))

        phases.run("compiler cache setup", prepare_cache)
        _initialize(shmem, phases, dist.get_rank(), transport)

        def finalize():
            if phases.usable:
                phases.run("device completion before finalize", torch.npu.synchronize, uncertain_on_error=True)
                phases.status("aclshmem_finalize", shmem.aclshmem_finalize, uncertain_on_error=True)

        with cleanup_after(finalize):
            yield Runtime(torch, tla_dist, phases, shmem, local_rank)
