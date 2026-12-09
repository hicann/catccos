# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile communication kernels through the shared pass pipeline and device linker."""

# Native-dependent imports follow the availability check.
# ruff: noqa: E402

import json
import runpy
from pathlib import Path

import pytest

import catccos  # noqa: F401

ir = pytest.importorskip("catlass._mlir.ir")
from catlass import execution as _execution
from catlass import bc_compile, tla

from catccos import tla_dist
from catccos.tla_dist import compiler

pytestmark = pytest.mark.skipif(
    _execution._find_hivmc_a5() is None,
    reason="configure CANN to check device linkage",
)


@tla.kernel
def _prefetch(cube: tla.Constexpr, vector: tla.Constexpr):
    if cube is not None:
        with tla.cube():
            if cube:
                tla.arch.icache_prefetch(2)
            else:
                tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if vector:
            tla.arch.icache_prefetch(2)
        else:
            _ = tla.arch.get_icache_prefetch_status()
        tla_dist.barrier_all()


@pytest.mark.parametrize(
    ("cube", "vector", "templates"),
    [
        (None, True, ("aiv.icache",)),
        (None, False, ("aiv",)),
        (True, False, ("aic.icache", "aiv")),
        (False, True, ("aic", "aiv.icache")),
        (True, True, ("aic.icache", "aiv.icache")),
    ],
)
def test_prefetch_links_per_issuing_core(kernel_cache, cube, vector, templates):
    artifact = tla_dist.compile(_prefetch, cube, vector)
    assert artifact.kernel_binary_path.is_file()
    manifest = json.loads((artifact.kernel_binary_path.parent / "manifest.json").read_text())
    expected = [f"meta_op.{t}.c310.bc" for t in templates]
    expected.append("shmem.aiv.c310.bc" if cube is None else "shmem.mix_aiv.c310.bc")
    assert [Path(p).name for p in manifest["helper_bitcode_files"]] == expected


@pytest.mark.parametrize("cube,vector", [(True, False), (False, True)])
def test_mix_native_hivmc_reads_lowered_kernel_and_selected_templates(kernel_cache, monkeypatch, cube, vector):
    stamp = _execution._stamp_hivm_template_bitcode_attrs
    contexts = []

    def record_context(module, bitcodes):
        contexts.append(module.context)
        return stamp(module, bitcodes)

    monkeypatch.setattr(_execution, "_stamp_hivm_template_bitcode_attrs", record_context)
    run = _execution._run_checked
    captured = []

    def record_input(command, **kwargs):
        if kwargs["label"] == "hivmc-a5":
            mlir_path = Path(command[1])
            assert mlir_path.name == "lowered.hivmc-input.mlir"
            (link_option,) = [arg for arg in command if arg.startswith("--link-aicore-bitcode=")]
            paths = link_option.split("=", 1)[1].split(",")
            captured.append((mlir_path.read_text(), paths))
        return run(command, **kwargs)

    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "1")
    monkeypatch.setattr(_execution, "_run_checked", record_input)
    artifact = tla_dist.compile(_prefetch, cube, vector)
    assert artifact.kernel_binary_path.is_file()
    (actual_input,) = captured
    text, paths = actual_input
    cores = frozenset({"aic"} if cube else {"aiv"})
    templates = bc_compile.get_bc_paths("mix", variant="normal", icache_cores=cores).split(",")
    assert paths == [*templates, str(compiler._shmem_bitcode("mix_aiv"))]
    lowered = (artifact.kernel_binary_path.parent / "lowered.mlir").read_text()
    assert "tla_dist.barrier_all" not in text
    assert "call @tla_dist_auto_barrier_all(" in text
    (context,) = contexts
    with context:
        stamped = ir.Module.parse(text)
        original = ir.Module.parse(lowered)
        for core, path in zip(("aic", "aiv"), templates, strict=True):
            name = f"hivm.{core}_bitcode"
            expected = ir.Attribute.parse(f"#{name}<{ir.StringAttr.get(path)}>")
            assert stamped.operation.attributes[name] == expected
            assert name not in original.operation.attributes
            del stamped.operation.attributes[name]
        assert stamped.operation.get_asm(print_generic_op_form=True) == original.operation.get_asm(
            print_generic_op_form=True
        )


@tla.kernel
def _cache_probe(communicate: tla.Constexpr):
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)
        if communicate:
            tla_dist.barrier_all()


def test_compute_entry_rejects_communication(kernel_cache):
    with pytest.raises(_execution.TlaKernelCompileError, match="tla_dist"):
        tla.compile(_cache_probe, True)


def test_fusion_propagates_unavailable_bridge(kernel_cache, monkeypatch):
    def unavailable(**kwargs):
        assert kwargs["pipeline_extension"] is not None
        raise _execution.TlaCompilerBridgeUnavailableError("bridge unavailable")

    monkeypatch.setattr(_execution, "_run_typed_bridge_to_mlir", unavailable)
    monkeypatch.setattr(_execution, "_resolve_tla_compile", lambda: pytest.fail("fusion attempted CLI fallback"))
    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "1")
    with pytest.raises(_execution.TlaCompilerBridgeUnavailableError, match="bridge unavailable"):
        tla_dist.compile(_cache_probe, True)


def test_entry_checks_specialization_before_cache_lookup(kernel_cache, monkeypatch):
    monkeypatch.setenv("CATLASS_DSL_CACHE", "1")
    monkeypatch.setattr(_execution, "_MEMORY_COMPILE_CACHE", {})
    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "0")
    run = _execution._run_checked
    commands = []

    def count_link(command, **kwargs):
        if kwargs["label"] == "hivmc-a5":
            commands.append(command)
        return run(command, **kwargs)

    monkeypatch.setattr(_execution, "_run_checked", count_link)
    with monkeypatch.context() as check_pure:
        check_pure.setattr(compiler, "_shmem_bitcode", lambda kind: pytest.fail(f"pure kernel requested {kind} SHMEM"))
        check_pure.setattr(
            compiler, "_native_pipeline", lambda: pytest.fail("pure kernel loaded the CATCCOS extension")
        )
        pure = tla.compile(_cache_probe, False)
        with pytest.raises(ValueError, match=r"Use tla\.compile"):
            tla_dist.compile(_cache_probe, False)
        assert len(commands) == 1

    fusion = tla_dist.compile(_cache_probe, True)
    assert fusion.kernel_binary_path != pure.kernel_binary_path
    assert tla_dist.compile(_cache_probe, True).kernel_binary_path == fusion.kernel_binary_path
    _execution._MEMORY_COMPILE_CACHE.clear()
    assert tla_dist.compile(_cache_probe, True).kernel_binary_path == fusion.kernel_binary_path
    assert len(commands) == 2


@pytest.mark.parametrize("options", ["", "-g"], ids=["plain", "debug"])
def test_fusion_cache_after_source_move(kernel_cache, monkeypatch, options):
    monkeypatch.setenv("CATLASS_DSL_CACHE", "1")
    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "0")
    monkeypatch.setattr(_execution, "_MEMORY_COMPILE_CACHE", {})
    source = """from catlass import tla
from catccos import tla_dist
@tla.kernel
def probe():
    with tla.vector():
        tla_dist.barrier_all()
"""
    original = kernel_cache / "debug1.py"
    moved = kernel_cache / "debug2.py"
    original.write_text(source)
    moved.write_text("\n\n\n" + source)

    first = tla_dist.compile(runpy.run_path(str(original))["probe"], options=options)
    second = tla_dist.compile(runpy.run_path(str(moved))["probe"], options=options)
    if options == "-g":
        assert second.cache_key != first.cache_key
        first_ir = first.kernel_binary_path.with_name("lowered.mlir").read_text()
        second_ir = second.kernel_binary_path.with_name("lowered.mlir").read_text()
        assert f'"{original}":6:' in first_ir
        assert f'"{moved}":9:' in second_ir
        assert str(original) not in second_ir
    else:
        assert second.cache_key == first.cache_key
        assert second.kernel_binary_path == first.kernel_binary_path


@tla.kernel
def _print_fusion(src: tla.Tensor, mixed: tla.Constexpr, prefetch: tla.Constexpr):
    if mixed:
        with tla.cube():
            tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if prefetch:
            tla.arch.icache_prefetch(2)
        tla.print(src, 4)
        tla_dist.barrier_all()


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("prefetch", [False, True])
def test_print_fusion_links_selected_upstream_template(kernel_cache, monkeypatch, mixed, prefetch):
    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "1")
    src = tla.make_fake_tensor(
        tla.Float32, (8, 16), (16, 1), addrspace=tla.AddressSpace.gm, layout_tag=tla.arch.RowMajor
    )
    artifact = tla_dist.compile(_print_fusion, src, mixed, prefetch)
    manifest = json.loads((artifact.kernel_binary_path.parent / "manifest.json").read_text())
    paths = [Path(path) for path in manifest["helper_bitcode_files"]]
    templates = bc_compile.get_bc_paths(
        "mix" if mixed else "aiv", variant="print", icache_cores=frozenset({"aiv"} if prefetch else ())
    )
    assert paths == [*map(Path, templates.split(",")), compiler._shmem_bitcode("mix_aiv" if mixed else "aiv")]
    assert artifact.kernel_binary_path.is_file()


@tla.kernel
def _signal_exchange(
    words: tla.Tensor, observed: tla.Tensor, team: tla.Int32, pe: tla.Int32, mixed: tla.Constexpr[bool]
):
    if tla.const_expr(mixed):
        with tla.cube():
            tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        tla_dist.sync("mte", team)
        if tla.arch.block_idx() == 0 and tla.arch.sub_block_idx() == 0:
            word = tla.tile_view(words, tla.make_shape(1, 1), tla.make_coord(0, 3))
            tla_dist.signal_op(word, 7, tla_dist.SignalOp.SIGNAL_SET, pe)
            tla_dist.wait(word, 0)
            tla_dist.wait_op(word, tla_dist.CMP_GT, 1)
            observed[0, 0] = tla_dist.signal_wait(word, tla_dist.CMP_EQ, 7)
        tla_dist.barrier(team)


@pytest.mark.parametrize("mixed", [False, True])
def test_signal_exchange_links_device_bitcode(kernel_cache, mixed):
    word = tla.make_fake_tensor(tla.Int32, (1, 8), (8, 1), layout_tag=tla.arch.RowMajor)
    artifact = tla_dist.compile(_signal_exchange, word, word, tla.Int32(0), tla.Int32(0), mixed)
    assert artifact.kernel_binary_path.is_file()
