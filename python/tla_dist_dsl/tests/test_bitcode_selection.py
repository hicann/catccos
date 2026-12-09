# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the SHMEM link inputs supplied by CATCCOS."""

from types import SimpleNamespace

import pytest

import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")
from catccos.tla_dist import compiler


@pytest.fixture
def backend_inputs(tmp_path, monkeypatch):
    directory = tmp_path / "bc"
    directory.mkdir()
    for mode in ("aiv", "mix_aiv"):
        (directory / f"shmem.{mode}.c310.bc").write_bytes(mode.encode())
    monkeypatch.setattr(compiler, "__file__", str(tmp_path / "compiler.py"))
    plugin = tmp_path / "pipeline.so"
    plugin.write_bytes(b"plugin")
    monkeypatch.setattr(compiler, "_native_pipeline", lambda: SimpleNamespace(__file__=str(plugin)))
    return plugin, directory


@pytest.mark.parametrize("mode,kind", [("aic", None), ("aiv", "aiv"), ("mix", "mix_aiv")])
def test_additional_bitcodes_by_kernel_mode(backend_inputs, mode, kind):
    _, directory = backend_inputs
    expected = () if kind is None else (directory / f"shmem.{kind}.c310.bc",)
    assert compiler._additional_bitcodes(mode) == expected


def test_cache_fingerprint_tracks_catccos_artifacts(backend_inputs):
    plugin, directory = backend_inputs
    paths = (plugin, directory / "shmem.aiv.c310.bc", directory / "shmem.mix_aiv.c310.bc")
    before = compiler._fusion_cache_key("base")
    assert before != compiler._fusion_cache_key("different compute key")
    for path in paths:
        path.write_bytes(b"updated " + path.read_bytes())
        after = compiler._fusion_cache_key("base")
        assert after != before
        before = after
