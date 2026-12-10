# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Read a PE's symmetric memory through shmem_ptr on two NPUs."""

# Gather per-rank input preparation failures before entering device barriers.
# ruff: noqa: BLE001

import os
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from catccos import tla_dist  # isort: skip
from catlass import bc_compile, tla


@tla.kernel
def load_from_pe(dst: tla.Tensor, src: tla.Tensor, pe: tla.Int32, mixed: tla.Constexpr[bool]):
    if tla.const_expr(mixed):
        with tla.cube():
            tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            remote = tla_dist.shmem_ptr(src.ptr + 1, pe)
            layout = tla.make_layout(tla.make_shape(1, 1), tla.make_stride(1, 1), layoutTag=tla.arch.RowMajor)
            view = tla.make_tensor(remote, layout)
            dst[0, 0] = view[0, 0]


def _run_case(runtime, allocate, *, mixed):
    torch = runtime.torch
    pe = 1 - runtime.rank
    error = None
    try:
        src = allocate((1, 8))
        src.copy_((torch.arange(8, dtype=torch.float32) + 100 * runtime.rank).reshape(1, 8))
        dst = torch.full_like(src, -1)
        args = (
            tla.from_dlpack(dst, layout_tag=tla.arch.RowMajor),
            tla.from_dlpack(src, layout_tag=tla.arch.RowMajor),
            tla.Int32(pe),
        )
        expected = torch.full((1, 8), -1, dtype=torch.float32)
        expected[0, 0] = 100 * pe + 1
    except Exception as exc:
        error = f"input preparation failed: {type(exc).__name__}: {exc}"
    runtime.check_errors(error)

    artifact = runtime.compile(load_from_pe, *args, mixed)
    runtime.launch(artifact, *args)
    runtime.assert_equal(dst, expected)


class Runtime:
    def __init__(self, torch):
        self.torch = torch
        self.dist = torch.distributed
        self.shmem = None
        self.rank = self.dist.get_rank()
        self.world_size = self.dist.get_world_size()

    def check_errors(self, error):
        errors = [None] * self.world_size
        self.dist.all_gather_object(errors, error)
        failures = [f"rank {rank}: {message}" for rank, message in enumerate(errors) if message is not None]
        if failures:
            raise RuntimeError("\n".join(failures))

    def compile(self, kernel, *args):
        artifact, error = None, None
        try:
            artifact = tla_dist.compile(kernel, *args)
        except Exception as exc:
            error = f"compilation failed: {type(exc).__name__}: {exc}"
        self.check_errors(error)
        return artifact

    def launch(self, artifact, *args):
        error = None
        try:
            self.torch.npu.synchronize()
        except Exception as exc:
            error = f"input synchronization failed: {type(exc).__name__}: {exc}"
        self.check_errors(error)
        self.shmem.aclshmem_barrier_all()
        error = None
        try:
            artifact(*args, block_num=1)
            self.torch.npu.synchronize()
        except Exception as exc:
            error = f"kernel execution failed: {type(exc).__name__}: {exc}"
        self.check_errors(error)

    def assert_equal(self, actual, expected):
        error = None
        try:
            self.torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        except Exception as exc:
            error = f"result comparison failed: {type(exc).__name__}: {exc}"
        self.check_errors(error)

    @contextmanager
    def allocations(self):
        tensors = []

        def allocate(shape, dtype=None):
            tensor = self.shmem.aclshmem_create_tensor(
                shape, dtype=dtype or self.torch.float32, device_id=self.device_id
            )
            tensors.append(tensor)
            return tensor

        try:
            yield allocate
        finally:
            # All kernels and comparisons finish before any rank frees memory.
            self.torch.npu.synchronize()
            self.dist.barrier()
            for tensor in reversed(tensors):
                self.shmem.aclshmem_free_tensor(tensor)


@contextmanager
def initialized_runtime():
    import torch

    torch.distributed.init_process_group(backend="gloo", timeout=timedelta(seconds=180))
    try:
        shared_bc = bc_compile._resolve_cache_dir()
        with (
            TemporaryDirectory(prefix="shmem_ptr-e2e-") as cache_dir,
            patch.dict(os.environ, CATLASS_DSL_CACHE_DIR=cache_dir),
        ):
            runtime = Runtime(torch)
            shmem_initialized = False
            error = None
            try:
                try:
                    (Path(cache_dir) / "bc").symlink_to(shared_bc, target_is_directory=True)
                    import torch_npu  # noqa: F401 - register the NPU backend

                    local_rank = int(os.environ["LOCAL_RANK"])
                    torch.npu.set_device(local_rank)
                    device_name = torch.npu.get_device_name(local_rank)
                    if "950" not in device_name:
                        raise RuntimeError(f"communication kernels require Ascend 950, got {device_name}")
                    import shmem

                    status = shmem.set_conf_store_tls(False, "")
                    if status != 0:
                        raise RuntimeError(f"set_conf_store_tls failed with status {status}")
                    uid = [shmem.aclshmem_get_unique_id() if runtime.rank == 0 else None]
                except Exception as exc:
                    error = f"setup failed: {type(exc).__name__}: {exc}"
                runtime.check_errors(error)
                runtime.dist.broadcast_object_list(uid, src=0)
                error = None
                try:
                    status = shmem.aclshmem_init_using_unique_id(
                        runtime.rank, runtime.world_size, 64 * 1024 * 1024, uid[0]
                    )
                    if status != 0:
                        raise RuntimeError(f"aclshmem_init_using_unique_id failed with status {status}")
                except Exception as exc:
                    error = f"SHMEM initialization failed: {type(exc).__name__}: {exc}"
                runtime.check_errors(error)
                shmem_initialized = True
                runtime.shmem = shmem
                runtime.device_id = local_rank
                yield runtime
            finally:
                if shmem_initialized:
                    torch.npu.synchronize()
                    status = shmem.aclshmem_finalize()
                    if status != 0:
                        raise RuntimeError(f"aclshmem_finalize failed with status {status}")
    finally:
        torch.distributed.destroy_process_group()


def main():
    if os.environ.get("WORLD_SIZE") != "2" or "LOCAL_RANK" not in os.environ:
        raise SystemExit("launch with torchrun --standalone --nproc-per-node=2")

    with initialized_runtime() as runtime:
        for name, mixed in (("aiv", False), ("mixed-aic-aiv", True)):
            if runtime.rank == 0:
                print(f"RUN  shmem_ptr/{name}", flush=True)
            with runtime.allocations() as allocate:
                _run_case(runtime, allocate, mixed=mixed)
            if runtime.rank == 0:
                print(f"PASS shmem_ptr/{name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
