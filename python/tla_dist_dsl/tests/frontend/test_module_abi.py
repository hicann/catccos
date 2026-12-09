# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Read launch signatures from real MLIR modules without compiling device code."""

# Native-dependent imports follow the availability check.
# ruff: noqa: E402

import catccos  # noqa: F401
import pytest

mlir_ir = pytest.importorskip("catlass._mlir.ir")
from catccos.tla_dist.compiler import _native_pipeline, _pipeline_extension
from catlass import _tla_type_bridge
from catlass.compiler_bridge import lower_tlair_module_to_mlir


@pytest.fixture
def mlir_context():
    with mlir_ir.Context() as context, mlir_ir.Location.unknown():
        context.allow_unregistered_dialects = True
        _tla_type_bridge.load_tla_dialect(context)
        _native_pipeline().load_dist_dialect(context)
        yield context


@pytest.mark.parametrize(
    "generic,entrypoint",
    [(False, "kernel"), (True, "kernel"), (True, "kernel with spaces")],
)
def test_module_signature_ignores_comments_and_other_operations(mlir_context, generic, entrypoint):
    module = mlir_ir.Module.parse(
        f"""
        // tla.func @comment_only(%x: i64)
        !payload = !tla.ptr<f32, gm, 16>
        module {{
          "test.decoy"() {{sym_name = "decoy", function_type = (i64) -> ()}} : () -> ()
          tla.func @"{entrypoint}"(%buffer: !payload, %count: i32) {{
            "tla.vector"() ({{ "tla_dist.barrier_all"() : () -> () }}) : () -> ()
            tla.return
          }}
        }}
        """
    )
    module = mlir_ir.Module.parse(module.operation.get_asm(print_generic_op_form=generic, enable_debug_info=True))

    abi = lower_tlair_module_to_mlir(module, pipeline_extension=_pipeline_extension()).kernel_abi

    assert abi.entrypoint == entrypoint
    assert abi.schema_version == 3
    assert abi.arguments[1].kind.value == "scalar"
    assert [argument.offset for argument in abi.arguments] == [0, 8]
    assert abi.arguments[1].scalar.bit_width == 32
    assert abi.total_size == 16


def test_module_signature_preserves_dynamic_memref_and_origin_arguments(mlir_context):
    module = mlir_ir.Module.parse(
        """
        !payload = memref<?x?x?x?xf16, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<gm>>
        module {
          tla.func @kernel(%buffer: !payload, %row: index, %column: index, %count: i32)
            attributes {arg_attrs = [{tla.dynamic_gm}, {}, {}, {}]} {
            "tla.vector"() ({ "tla_dist.barrier_all"() : () -> () }) : () -> ()
            tla.return
          }
        }
        """
    )

    abi = lower_tlair_module_to_mlir(module, pipeline_extension=_pipeline_extension()).kernel_abi

    assert abi.schema_version == 4
    assert len(abi.arguments) == 14
    assert [argument.logical_index for argument in abi.arguments] == [0] * 13 + [1]
    assert [argument.field for argument in abi.arguments[:3]] == [
        "allocated",
        "aligned",
        "offset",
    ]
    assert [argument.field for argument in abi.arguments[11:13]] == [
        "originShape0",
        "originShape1",
    ]
    assert abi.arguments[-1].offset == 104
    assert abi.total_size == 112


def test_module_without_entrypoint_has_no_abi(mlir_context):
    module = mlir_ir.Module.parse('module { "test.decoy"() {sym_name = "decoy"} : () -> () }')

    assert lower_tlair_module_to_mlir(module, pipeline_extension=_pipeline_extension()).kernel_abi is None
