# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _text(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_python_sources_parse() -> None:
    for source in list((ROOT / "catccos").rglob("*.py")) + list((ROOT / "examples").rglob("*.py")):
        ast.parse(source.read_text(encoding="utf-8"), filename=str(source))


def test_example_preserves_torch_owned_acl_lifecycle() -> None:
    source = _text("examples/fusion_ops/matmul_reduce_scatter.py")
    run_source = source[source.index("def run(") : source.index("def _argument_parser")]
    assert "tla.initialize(" not in run_source
    assert "tla.finalize(" not in run_source
    assert run_source.index("shmem.aclshmem_free_tensor") < run_source.index("shmem.aclshmem_finalize")
    assert "with cleanup_after(dist.destroy_process_group), cleanup_after(cleanup):" in run_source


def test_top_level_build_is_opt_in() -> None:
    top_level = (ROOT.parents[1] / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "option(CATCCOS_ENABLE_TLA_DIST_DSL" in top_level
    assert "if(CATCCOS_ENABLE_TLA_DIST_DSL)" in top_level


def test_mixed_shmem_helpers_preserve_plain_c_abi_codegen() -> None:
    source = _text("csrc/mlir/bc/CMakeLists.txt")
    mixed_options = source.split('if(core_type STREQUAL "mix_aiv")', 1)[1]
    mixed_options = mixed_options.split("elseif", 1)[0]
    options = "\n".join(line for line in mixed_options.splitlines() if not line.lstrip().startswith("#"))
    assert "-D__CCE_AICORE_ENABLE_MIX__=1" in options
    assert "-DTLA_DIST_REQUIRE_MIX_SYNC" in options
    assert "-cce-enable-mix" not in options
    assert "-enable-mix=true" not in options


@pytest.mark.parametrize("pinned,preloaded", [(True, False), (False, False), (True, True)])
def test_catlass_source_selection_preserves_other_imports(tmp_path, pinned, preloaded) -> None:
    source_root = tmp_path / "project/python/tla_dist_dsl"
    package = source_root / "catccos"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(_text("catccos/__init__.py"), encoding="utf-8")
    installed_root = tmp_path / "installed"
    installed_catlass = installed_root / "catlass"
    installed_catlass.mkdir(parents=True)
    (installed_catlass / "__init__.py").write_text('origin = "installed"\n', encoding="utf-8")
    (installed_root / "import_probe.py").write_text('origin = "installed"\n', encoding="utf-8")
    if pinned:
        pinned_root = tmp_path / "project/3rdparty/catlass/python/tla_dsl"
        pinned_catlass = pinned_root / "catlass"
        pinned_catlass.mkdir(parents=True)
        (pinned_catlass / "__init__.py").write_text('from . import sibling\norigin = "pinned"\n', encoding="utf-8")
        (pinned_catlass / "sibling.py").write_text('origin = "pinned"\n', encoding="utf-8")
        (pinned_root / "import_probe.py").write_text('origin = "pinned"\n', encoding="utf-8")
    expected = "pinned" if pinned and not preloaded else "installed"
    script = f"""
import sys
sys.path.extend([{str(source_root)!r}, {str(installed_root)!r}])
if {preloaded!r}:
    import catlass
original_path = sys.path.copy()
import catccos
assert sys.path == original_path
assert ('catlass' in sys.modules) == {preloaded!r}
import catlass
assert catlass.origin == {expected!r}
if catlass.origin == 'pinned':
    assert catlass.sibling.origin == 'pinned'
import import_probe
assert import_probe.origin == 'installed'
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_pipeline_plugin_uses_catlass_native_runtime() -> None:
    cmake = _text("csrc/mlir/lib/Tools/CMakeLists.txt")
    plugin = cmake[cmake.index("Python3_add_library(_pipeline") :]
    assert "CatlassAggregateCAPI" in plugin
    assert "_tla_type_bridge_native" not in plugin


def test_catlass_build_environment() -> None:
    root_cmake = _text("csrc/mlir/CMakeLists.txt")
    build = _text("build.sh")

    assert "CATLASS_DSL_PREBUILT_ASCENDNPU_IR" in root_cmake
    assert "set(ENV{CATLASS_DSL_ASCENDNPU_IR_ROOT}" in root_cmake
    assert "CATLASS_DSL_PREBUILT_ASCENDNPU_IR" in build
