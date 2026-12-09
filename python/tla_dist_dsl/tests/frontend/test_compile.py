# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile argument binding without running the native compiler or an NPU."""

# Native-dependent imports must follow the importorskip check.

from unittest.mock import Mock

import pytest

import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")

from catccos import tla_dist
from catccos.tla_dist import compiler
from catlass import tla


@pytest.fixture
def compile_fusion(monkeypatch):
    compile_kernel = Mock()
    monkeypatch.setattr(compiler, "_compile_fusion", compile_kernel)
    return compile_kernel


@tla.kernel
def kernel(a, n=16):
    pass


def test_explicit_type_args_is_rejected(compile_fusion):
    with pytest.raises(TypeError, match="does not accept `type_args`"):
        tla_dist.compile(kernel, type_args=None)
    compile_fusion.assert_not_called()


def test_compile_uses_catlass_options(compile_fusion, tmp_path, monkeypatch):
    monkeypatch.setenv("CATLASS_DSL_CACHE", "0")
    monkeypatch.setenv("CATLASS_DSL_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("CATLASS_DSL_FORCE_RECOMPILE", "1")
    monkeypatch.setenv("CATLASS_DSL_PRINT_IR", "1")
    artifact = tla_dist.compile(
        kernel,
        "b",
        32,
        options="--npu-arch 3510",
    )
    compile_fusion.assert_called_once()
    call = compile_fusion.call_args
    assert artifact is compile_fusion.return_value
    actual_kernel, samples, runtime = call.args
    assert actual_kernel is kernel
    assert samples == ("b", 32)
    assert not runtime.cache_enabled
    assert runtime.cache_dir == tmp_path.resolve()
    assert runtime.force_recompile
    assert runtime.arch_scope == "aiv.c310"
    assert runtime.print_ir


@pytest.mark.parametrize(
    "args,kwargs,expected",
    [
        (("a",), {"n": 32}, ("a", 32)),
        ((), {"a": "a", "n": 32}, ("a", 32)),
        (("a",), {}, ("a", 16)),
    ],
)
def test_call_arguments_are_bound(compile_fusion, args, kwargs, expected):
    tla_dist.compile(kernel, *args, **kwargs)
    compile_fusion.assert_called_once()
    assert compile_fusion.call_args.args[1] == expected
