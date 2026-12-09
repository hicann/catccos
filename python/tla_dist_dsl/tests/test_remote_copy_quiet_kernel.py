# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile the actual E2E kernels without initializing SHMEM or an NPU."""

import json
import runpy
import subprocess
from pathlib import Path

import pytest

import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")
from catlass import tla

from catccos import tla_dist
from catccos.tla_dist.compiler_bridge import resolve_tla_dist_compile

MODULES = {
    transport: runpy.run_path(str(Path(__file__).parent / f"end_to_end/test_remote_copy_{transport}.py"))
    for transport in ("rdma", "udma")
}


@pytest.fixture(scope="module")
def require_rdma():
    compiler = resolve_tla_dist_compile()
    if compiler is None:
        pytest.skip("build the DSL compiler to run this test")
    config = Path(str(compiler) + ".json")
    assert config.is_file(), f"Missing {config}; rebuild the DSL compiler"
    backend = json.loads(config.read_text())["rdma_backend"]
    assert backend in ("NONE", "XSCALE", "HNS_1825"), backend
    if backend == "NONE":
        pytest.skip("RDMA is not enabled in this build")


def kernel_args(module, test):
    def tensor(stride):
        value = tla.make_fake_tensor(
            tla.Float32,
            (test.total_rows, stride),
            (stride, 1),
            addrspace=tla.AddressSpace.gm,
            layout_tag=tla.arch.RowMajor,
        )
        return value.mark_layout_dynamic() if test.dynamic else value

    args = [tensor(test.dst_stride), tensor(test.src_stride)]
    if test.kernel in (module["quiet_observe"], module["get_then_put"]):
        args.append(tensor(test.dst_stride))
    args.append(tla.Int32(1))
    if test.kernel is module["empty_copy"]:
        args.append(tla.Int32(0))
    args.append(test.case)
    return tuple(args)


@pytest.mark.parametrize(
    "transport,test",
    [
        pytest.param(transport, test, id=f"{transport}/{test.name}")
        for transport, module in MODULES.items()
        for test in module["iter_cases"]()
    ],
)
def test_e2e_kernel_compiles(tmp_path, transport, test, request):
    if transport == "rdma":
        request.getfixturevalue("require_rdma")
    compiler = resolve_tla_dist_compile()
    if compiler is None:
        pytest.skip("build the DSL compiler to run this test")
    module = MODULES[transport]
    source = tmp_path / "kernel.mlir"
    source.write_text(test.kernel.dump_mlir(type_args=kernel_args(module, test)))
    result = subprocess.run([str(compiler), str(source), "-o", "-"], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "tla_dist." not in result.stdout
    quiet_count = 2 if test.kernel is module["get_then_put"] else 3 if test.kernel is module["repeated_quiet"] else 1
    assert result.stdout.count(f"call @shmem_{transport}_quiet(") == quiet_count
    expected = {"get", "put"} if test.kernel in (module["mixed_get_put"], module["get_then_put"]) else {test.case.mode}
    directions = {direction for direction in ("get", "put") if f"call @shmem_{transport}_{direction}(" in result.stdout}
    assert directions == expected


@pytest.mark.parametrize(
    "transport,test",
    [
        pytest.param(transport, test, id=f"{transport}/{test.name}")
        for transport, module in MODULES.items()
        for test in module["iter_cases"]()
        if transport == "rdma" or test.name.startswith(("basic/", "multi-qp/"))
    ],
)
def test_e2e_kernel_links(kernel_cache, transport, test, request):
    from catlass import execution

    if transport == "rdma":
        request.getfixturevalue("require_rdma")
    if execution._find_hivmc_a5() is None:
        pytest.skip("configure CANN to check device linkage")
    artifact = tla_dist.compile(test.kernel, *kernel_args(MODULES[transport], test))
    assert artifact.kernel_binary_path.is_file()


BATCH_MODULE = runpy.run_path(str(Path(__file__).parent / "end_to_end/test_rma_batch_udma.py"))
BATCH_KERNEL = BATCH_MODULE["make_kernel"]()


@pytest.mark.parametrize("case", [pytest.param(case, id=case.name) for case in BATCH_MODULE["iter_cases"]()])
def test_rma_batch_e2e_kernel_compiles(tmp_path, case):
    compiler = resolve_tla_dist_compile()
    if compiler is None:
        pytest.skip("build the DSL compiler to compile batch E2E")
    source = tmp_path / "batch.mlir"
    source.write_text(
        BATCH_KERNEL.dump_mlir(type_args=BATCH_MODULE["kernel_type_args"](case, 3 if case.multi_pe else 2))
    )
    result = subprocess.run([str(compiler), str(source), "-o", "-"], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "tla_dist." not in result.stdout
    assert "call @shmem_udma_batch_begin(" in result.stdout
    assert f"call @shmem_udma_batch_end_{case.mode}(" in result.stdout
    # quiet is the sole communication completion boundary in this kernel.
    assert "tla_dist_auto_barrier_all" not in result.stdout
    assert "call @shmem_udma_quiet(" in result.stdout


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=case.name)
        for case in BATCH_MODULE["iter_cases"]()
        if case.name.startswith(
            (
                "completion/",
                "sparse/",
                "middle-empty/",
                "capacity/",
                "parallel-qp/",
                "long-short/",
                "large-segment/",
                "mixed-dtype/",
                "multi-pe/",
                "padded/",
            )
        )
    ],
)
def test_rma_batch_e2e_kernel_links(kernel_cache, case):
    from catlass import execution

    if resolve_tla_dist_compile() is None or execution._find_hivmc_a5() is None:
        pytest.skip("build the DSL compiler and configure CANN to link batch E2E")
    artifact = tla_dist.compile(BATCH_KERNEL, *BATCH_MODULE["kernel_type_args"](case, 3 if case.multi_pe else 2))
    assert artifact.kernel_binary_path.is_file()
