# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compare the live CATLASS bridge with the CATCCOS file compiler on identical TLAIR."""

# Native-dependent imports follow the availability check.
# ruff: noqa: E402

import catccos  # noqa: F401
import pytest

ir = pytest.importorskip("catlass._mlir.ir")
from catccos import tla_dist
from catccos.tla_dist import compiler
from catccos.tla_dist.compiler_bridge import (
    lower_tlair_to_mlir_cli,
    resolve_tla_dist_compile,
)
from catlass import _tla_type_bridge, tla
from catlass.compiler_bridge import lower_tlair_module_to_mlir


@tla.kernel(core_ratio=tla.arch.C1V1)
def mixed_copy(src: tla.Tensor, dst: tla.Tensor, communicate: tla.Constexpr):
    with tla.cube():
        tla.arch.icache_prefetch(2)
    with tla.vector():
        tile = tla.tile_view(src, tla.make_shape(8, 16), tla.make_coord(0, 0))
        ptr = tla.allocate(128, tla.Float32, tla.AddressSpace.ub, 256)
        ub = tla.make_tensor_like(ptr, dst, tla.arch.RowMajor)
        tla.copy(ub, tile)
        flag = tla.flag("copy", tla.pipes.MTE2, tla.pipes.MTE3)
        tla.set_flag(flag)
        tla.wait_flag(flag)
        tla.copy(dst, ub)
        if communicate:
            tla_dist.barrier_all()


@pytest.mark.skipif(resolve_tla_dist_compile() is None, reason="build TlaDistCompile for file lowering")
@pytest.mark.parametrize("communicate", [False, True])
def test_bridge_and_cli_produce_same_ir(tmp_path, communicate):
    def tensor():
        return tla.make_fake_tensor(
            tla.Float32,
            (8, 16),
            (16, 1),
            addrspace=tla.AddressSpace.gm,
            layout_tag=tla.arch.RowMajor,
        )

    text = mixed_copy.dump_mlir(type_args=(tensor().mark_layout_dynamic(), tensor(), communicate))
    with ir.Context() as context:
        context.allow_unregistered_dialects = True
        _tla_type_bridge.load_tla_dialect(context)
        pipeline = compiler._native_pipeline()
        pipeline.load_dist_dialect(context)
        module = ir.Module.parse(text)
        native = lower_tlair_module_to_mlir(module, pipeline_extension=pipeline.extension)
        file_result = lower_tlair_to_mlir_cli(tlair_mlir=text, mlir_path=tmp_path / "lowered.mlir")

        assert native.runtime_metadata.kernel_mode == "mix"
        assert native.runtime_metadata.aiv_subblock_count == 1
        assert native.icache_prefetch_cores == {"aic"}
        assert native.ub_static_bytes > 0
        assert native.ub_programmable_bytes > 0
        # Generic MLIR omits source locations and normalizes SSA names.
        assert ir.Module.parse(native.lowered_mlir).operation.get_asm(print_generic_op_form=True) == ir.Module.parse(
            file_result.lowered_mlir
        ).operation.get_asm(print_generic_op_form=True)
        if not communicate:
            pure_module = ir.Module.parse(text)
            pure = lower_tlair_module_to_mlir(pure_module)
            assert pure.kernel_abi == native.kernel_abi
            assert pure.runtime_metadata == native.runtime_metadata
            assert pure_module.operation.get_asm(print_generic_op_form=True) == module.operation.get_asm(
                print_generic_op_form=True
            )


def test_dialect_name_in_an_attribute_does_not_select_communication():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        module.operation.attributes["message"] = ir.StringAttr.get("tla_dist.barrier_all")
        assert not compiler._has_communication(module)
