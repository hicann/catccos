# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Frontend contracts for device communication operations and their MLIR operands."""

# Native-dependent imports must follow the importorskip check.

from __future__ import annotations

import inspect
import subprocess

import pytest

import catccos  # noqa: F401

pytest.importorskip("catlass._mlir.ir")
from catlass import _tla_type_bridge, tla
from catlass._mlir import ir as mlir_ir
from catlass.execution_lowering import TlaLoweringError
from catlass.runtime import TlaCoreAPIError

from catccos import tla_dist
from catccos.tla_dist import _comm
from catccos.tla_dist.compiler_bridge import resolve_tla_dist_compile


def _tensor(dtype=tla.Float32, space=tla.AddressSpace.gm, layout=tla.arch.RowMajor, stride=None):
    return tla.make_fake_tensor(
        dtype,
        (8, 16),
        stride if stride is not None else ((16, 1) if layout == tla.arch.RowMajor else (1, 8)),
        addrspace=space,
        origin_shape=(8, 16),
        coord=(0, 0),
        layout_tag=layout,
    )


_NETWORK_PARAMS = {"rdma": tla_dist.params.RDMARemoteCopyParams, "udma": tla_dist.params.UDMARemoteCopyParams}


def _ir(
    *,
    dst=None,
    src=None,
    scratch=True,
    scratch_dtype=tla.Float32,
    scratch_space=tla.AddressSpace.ub,
    mode="get",
    params_type=tla_dist.params.MTERemoteCopyParams,
    pe=1,
    event_id=2,
    in_vector=True,
    **options,
):
    copy = {"get": tla_dist.get_nbi, "put": tla_dist.put_nbi}[mode]

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, workspace: tla.Tensor, pe_arg):
        params = params_type(ub_workspace=workspace if scratch else None, event_id=event_id, **options)
        if in_vector:
            with tla.vector():
                copy(dst, src, pe_arg, params)
        else:
            copy(dst, src, pe_arg, params)

    return kernel.dump_mlir(
        type_args=(
            _tensor() if dst is None else dst,
            _tensor() if src is None else src,
            _tensor(scratch_dtype, scratch_space),
            tla.Int32(pe) if isinstance(pe, int) else pe,
        )
    )


def _copy_line(text):
    names = ("tla_dist.get_nbi ", "tla_dist.put_nbi ")
    return next(line for line in text.splitlines() if line.lstrip().startswith(names))


def _operands(line):
    operands = line.split(None, 1)[1].partition("{")[0]
    return [operand.strip() for operand in operands.split(",")]


def test_public_communication_exports():
    for module_name in ("amo", "collective", "direct", "mem", "rma"):
        assert module_name in tla_dist.__all__
        module = getattr(tla_dist, module_name)
        for name in module.__all__:
            if module_name == "rma" and name == "batch":
                assert callable(tla_dist.rma.batch)
                assert "batch" not in tla_dist.__all__
                continue
            assert name in tla_dist.__all__
            assert getattr(tla_dist, name) is getattr(module, name)
    for name in ("RemoteCopyParams", "MTERemoteCopyParams", "UDMARemoteCopyParams", "RDMARemoteCopyParams"):
        assert name in tla_dist.params.__all__
        assert not hasattr(tla_dist, name)
    for name in ("arch", "kernel", "copy", "fp32", "from_dlpack"):
        assert name not in tla_dist.__all__
        assert not hasattr(tla_dist, name)
    assert not hasattr(tla_dist, "comm")
    assert not hasattr(tla_dist, "remote_get_gm_to_gm")
    assert not hasattr(tla_dist, "remote_store_bypass")
    for name in ("CopyParams", "CopyUbToGmParams", "AtomicMode"):
        assert not hasattr(tla_dist.params, name)
    assert not hasattr(tla_dist, "remote_copy")
    assert tuple(inspect.signature(tla_dist.quiet).parameters) == ("pe", "params", "loc")


@pytest.mark.parametrize("mode", ["get", "put"])
@pytest.mark.parametrize("event_id,expected", [(0, 0), (tla.Int32(2), 2), (7, 7)])
def test_mte_gm_to_gm_uses_explicit_event_id(mode, event_id, expected):
    text = _ir(mode=mode, event_id=event_id)
    line = _copy_line(text)
    assert f"tla_dist.{mode}_nbi " in line
    assert 'transport = "mte"' in line
    assert f"event_id = {expected} : i32" in line
    assert "operandSegmentSizes" not in text


@pytest.mark.parametrize("operand", ["src", "dst"])
@pytest.mark.parametrize(
    "src_space,dst_space,mode",
    [
        (tla.AddressSpace.gm, tla.AddressSpace.gm, "get"),
        (tla.AddressSpace.gm, tla.AddressSpace.gm, "put"),
        (tla.AddressSpace.gm, tla.AddressSpace.ub, "get"),
        (tla.AddressSpace.ub, tla.AddressSpace.gm, "put"),
    ],
)
def test_remote_copy_rejects_nonunit_column_stride(operand, src_space, dst_space, mode):
    src_stride = (32, 2) if operand == "src" else (16, 1)
    dst_stride = (32, 2) if operand == "dst" else (16, 1)
    gm_to_gm = src_space == dst_space == tla.AddressSpace.gm
    with pytest.raises(TlaLoweringError, match=f"requires {operand} column stride of 1"):
        assert _ir(
            src=_tensor(space=src_space, stride=src_stride),
            dst=_tensor(space=dst_space, stride=dst_stride),
            mode=mode,
            scratch=gm_to_gm,
            event_id=2 if gm_to_gm else None,
        )


@pytest.mark.parametrize(
    "src_space,dst_space,mode",
    [
        (tla.AddressSpace.gm, tla.AddressSpace.gm, "get"),
        (tla.AddressSpace.gm, tla.AddressSpace.gm, "put"),
        (tla.AddressSpace.gm, tla.AddressSpace.ub, "get"),
        (tla.AddressSpace.ub, tla.AddressSpace.gm, "put"),
    ],
)
def test_remote_copy_accepts_row_padding(src_space, dst_space, mode):
    gm_to_gm = src_space == dst_space == tla.AddressSpace.gm
    line = _copy_line(
        _ir(
            src=_tensor(space=src_space, stride=(32, 1)),
            dst=_tensor(space=dst_space, stride=(40, 1)),
            mode=mode,
            scratch=gm_to_gm,
            event_id=2 if gm_to_gm else None,
        )
    )
    assert "!tla.stride<32,1>" in line
    assert "!tla.stride<40,1>" in line


def test_remote_copy_accepts_dynamic_rows_with_unit_column_stride():
    text = _ir(
        src=_tensor(stride=(32, 1)).mark_layout_dynamic(),
        dst=_tensor(stride=(40, 1)).mark_layout_dynamic(),
        mode="get",
    )
    assert "!tla.stride<?,1>" in _copy_line(text)


@pytest.mark.parametrize(
    "src_space,dst_space,requested",
    [
        (tla.AddressSpace.gm, tla.AddressSpace.ub, "get"),
        (tla.AddressSpace.ub, tla.AddressSpace.gm, "put"),
    ],
)
def test_mte_routes_accept_matching_explicit_mode(src_space, dst_space, requested):
    text = _ir(
        src=_tensor(space=src_space),
        dst=_tensor(space=dst_space),
        scratch=False,
        event_id=None,
        mode=requested,
    )
    line = _copy_line(text)
    assert f"tla_dist.{requested}_nbi " in line
    assert "event_id" not in line
    assert line.rstrip().endswith(", i32, i32")


@pytest.mark.parametrize(
    "src_space,dst_space,requested,message",
    [
        (tla.AddressSpace.gm, tla.AddressSpace.ub, "put", "GM -> UB requires get_nbi"),
        (tla.AddressSpace.ub, tla.AddressSpace.gm, "get", "UB -> GM requires put_nbi"),
    ],
)
def test_mte_routes_reject_conflicting_explicit_mode(src_space, dst_space, requested, message):
    with pytest.raises(TlaLoweringError, match=message):
        assert _ir(
            src=_tensor(space=src_space),
            dst=_tensor(space=dst_space),
            scratch=False,
            event_id=None,
            mode=requested,
        )


@pytest.mark.parametrize("transport", ["rdma", "udma"])
def test_non_mte_frontend_accepts_byte_workspace(transport):
    line = _copy_line(_ir(params_type=_NETWORK_PARAMS[transport], scratch_dtype=tla.UInt8))
    assert "event_id = 2 : i32" in line
    assert f'transport = "{transport}"' in line
    assert "!tla.ptr<ui8, ub" in line


@pytest.mark.parametrize("scratch,event_id", [(False, None), (False, 2), (True, None)])
def test_gm_to_gm_requires_scratch_and_event_id(scratch, event_id):
    with pytest.raises(TlaLoweringError, match="requires both"):
        assert _ir(mode="get", scratch=scratch, event_id=event_id)


@pytest.mark.parametrize("event_id", [-1, 8])
def test_event_id_requires_valid_range(event_id):
    with pytest.raises(TlaLoweringError, match="event_id must be in range 0..7"):
        assert _ir(mode="get", event_id=event_id)


@pytest.mark.parametrize("event_id", [2.0, tla.Float32(2), True, "2"])
def test_event_id_rejects_nonintegers(event_id):
    with pytest.raises(TlaLoweringError, match="event_id must be a compile-time integer"):
        assert _ir(mode="get", event_id=event_id)


@pytest.mark.parametrize("operation", ["get_nbi", "quiet"])
def test_event_id_rejects_runtime_integer(operation):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, workspace: tla.Tensor, event_id: tla.Int32):
        params = tla_dist.params.RDMARemoteCopyParams(ub_workspace=workspace, event_id=event_id)
        with tla.vector():
            if tla.const_expr(operation == "get_nbi"):
                tla_dist.get_nbi(dst, src, 1, params)
            else:
                tla_dist.quiet(1, params)

    with pytest.raises(TlaLoweringError, match="event_id must be a compile-time integer"):
        kernel.dump_mlir(type_args=(_tensor(), _tensor(), _tensor(space=tla.AddressSpace.ub), tla.Int32(0)))


@pytest.mark.parametrize("scratch,event_id", [(True, None), (False, 0)])
def test_routes_without_workspace_reject_extra_arguments(scratch, event_id):
    with pytest.raises(TlaLoweringError, match="does not accept"):
        _ir(dst=_tensor(space=tla.AddressSpace.ub), scratch=scratch, event_id=event_id)


@pytest.mark.parametrize("transport", ["rdma", "udma"])
def test_non_mte_rejects_gm_to_ub(transport):
    with pytest.raises(TlaLoweringError, match="only supported for MTE"):
        assert _ir(dst=_tensor(space=tla.AddressSpace.ub), params_type=_NETWORK_PARAMS[transport])


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"src": _tensor(tla.Float16)}, "identical src/dst"),
        ({"src": _tensor(layout=tla.arch.ColumnMajor)}, "row-major"),
        ({"scratch_space": tla.AddressSpace.gm}, "scratch tensor in UB"),
        ({"scratch_dtype": tla.Float16}, "identical src/UB"),
        ({"src": _tensor(space=tla.AddressSpace.ub), "dst": _tensor(space=tla.AddressSpace.ub)}, "requires GM"),
        ({"pe": tla.Float32(1.0)}, "integer communication operand"),
    ],
)
def test_invalid_operands_are_rejected(kwargs, message):
    with pytest.raises(TlaLoweringError, match=message):
        assert _ir(**kwargs)


@pytest.mark.parametrize("dtype", [tla.Float16, tla.Int8, tla.Int16])
def test_unsupported_data_types_are_rejected(dtype):
    with pytest.raises(TlaLoweringError, match="only bf16, f32, i32 and ui32"):
        assert _ir(mode="get", src=_tensor(dtype), dst=_tensor(dtype), scratch_dtype=dtype)


@pytest.mark.parametrize("dtype", [tla.BFloat16, tla.Int32, tla.UInt32])
@pytest.mark.parametrize("route", ["get", "put", "gm_to_gm"])
def test_typed_remote_copy_routes(dtype, route):
    src_space = tla.AddressSpace.ub if route == "put" else tla.AddressSpace.gm
    dst_space = tla.AddressSpace.ub if route == "get" else tla.AddressSpace.gm
    text = _ir(
        src=_tensor(dtype, src_space),
        dst=_tensor(dtype, dst_space),
        scratch=route == "gm_to_gm",
        event_id=2 if route == "gm_to_gm" else None,
        scratch_dtype=dtype,
        mode="put" if route == "put" else "get",
    )
    direction = "put" if route == "put" else "get"
    assert f"tla_dist.{direction}_nbi " in text


@pytest.mark.parametrize("mode", ["get", "put"])
@pytest.mark.parametrize("transport", ["mte", "udma", "rdma"])
def test_non_atomic_bf16_gm_to_gm(mode, transport):
    tensor = _tensor(tla.BFloat16)
    copy = _copy_line(
        _ir(
            mode=mode,
            params_type=_NETWORK_PARAMS.get(transport, tla_dist.params.MTERemoteCopyParams),
            dst=tensor,
            src=tensor,
            scratch_dtype=tla.BFloat16 if transport == "mte" else tla.Float32,
        )
    )
    assert copy.count("!tla.ptr<bf16, gm") == 2
    assert f"tla_dist.{mode}_nbi " in copy
    assert f'transport = "{transport}"' in copy
    assert "atomic_add" not in copy
    assert ("!tla.ptr<bf16, ub" if transport == "mte" else "!tla.ptr<f32, ub") in copy


@pytest.mark.parametrize("dtype", [tla.BFloat16, tla.Float32, tla.Int32, tla.UInt32])
def test_compact_put(dtype):
    text = _ir(
        src=_tensor(dtype, tla.AddressSpace.ub),
        dst=_tensor(dtype),
        scratch=False,
        event_id=None,
        mode="put",
        compact=True,
    )
    assert "compact" in _copy_line(text)


def test_compact_rejects_other_routes():
    error = pytest.raises(TlaLoweringError, _ir, mode="get", compact=True)
    assert error.match("compact requires UB -> GM")


@pytest.mark.parametrize("dtype", [tla.BFloat16, tla.Int32])
def test_non_fp32_atomic_add_is_not_enabled_by_copy_extension(dtype):
    error = pytest.raises(
        TlaLoweringError,
        _ir,
        src=_tensor(dtype),
        dst=_tensor(dtype),
        scratch_dtype=dtype,
        mode="get",
        atomic_mode=tla.params.AtomicMode.ADD,
    )
    assert error.match("atomic ADD currently requires f32")


@pytest.mark.parametrize("mode", ["get", "put"])
def test_mte_atomic_add(mode):
    assert "atomic_add" in _copy_line(_ir(mode=mode, atomic_mode=tla.params.AtomicMode.ADD))


def test_atomic_add_requires_gm_destination():
    with pytest.raises(TlaLoweringError, match="GM destination"):
        assert _ir(
            dst=_tensor(space=tla.AddressSpace.ub),
            scratch=False,
            event_id=None,
            atomic_mode=tla.params.AtomicMode.ADD,
        )


@pytest.mark.parametrize(
    "options,message",
    [
        ({"atomic_mode": "add"}, "atomic_mode must be"),
        (
            {"params_type": tla_dist.params.UDMARemoteCopyParams, "atomic_mode": tla.params.AtomicMode.ADD},
            "only supported for MTE",
        ),
        ({"compact": 1}, "compact must be a bool"),
        ({"compact": True, "atomic_mode": tla.params.AtomicMode.ADD}, "does not support atomic"),
    ],
)
def test_invalid_params_are_rejected(options, message):
    with pytest.raises(TlaLoweringError, match=message):
        _ir(**options)


@pytest.mark.parametrize(
    "pe,cast",
    [
        (tla.Int16(1), "arith.extsi"),
        (tla.UInt16(1), "arith.extui"),
        (tla.Int64(1), "arith.trunci"),
        (tla.UInt64(1), "arith.trunci"),
        (tla.Int32(1), None),
        (tla.UInt32(1), "builtin.unrealized_conversion_cast"),
    ],
)
def test_pe_is_normalized_to_i32(pe, cast):
    text = _ir(mode="get", pe=pe)
    if cast:
        assert cast in text
    assert ", i32," in _copy_line(text)


@pytest.mark.parametrize("signedness", ["signless", "signed", "unsigned"])
@pytest.mark.parametrize("source_width", [16, 32, 64])
def test_integer_ssa_is_normalized_to_signless_i32(signedness, source_width):
    with mlir_ir.Context() as context, mlir_ir.Location.unknown():
        _tla_type_bridge.load_tla_dialect(context)
        source_type = getattr(mlir_ir.IntegerType, f"get_{signedness}")(source_width)
        result_type = mlir_ir.IntegerType.get_signless(32)
        module = mlir_ir.Module.create()
        with mlir_ir.InsertionPoint(module.body):
            function = mlir_ir.Operation.create(
                "func.func",
                attributes={
                    "sym_name": mlir_ir.StringAttr.get("normalize_pe"),
                    "function_type": mlir_ir.TypeAttr.get(mlir_ir.FunctionType.get([source_type], [result_type])),
                },
                regions=1,
            )
        block = function.regions[0].blocks.append(source_type)
        source = block.arguments[0]
        with mlir_ir.InsertionPoint(block):
            result = _comm._as_integer_value(source, 32, loc=None)
            mlir_ir.Operation.create("func.return", operands=[result])
        assert result.type == result_type
        assert module.operation.verify()
        if source_width == 32:
            if signedness == "signless":
                assert result == source
            else:
                assert result.owner.name == "builtin.unrealized_conversion_cast"
                assert result.owner.operands[0] == source
        else:
            expected_cast = (
                "arith.trunci" if source_width > 32 else ("arith.extui" if signedness == "unsigned" else "arith.extsi")
            )
            assert result.owner.name == expected_cast
            cast_input = result.owner.operands[0]
            assert cast_input.type == mlir_ir.IntegerType.get_signless(source_width)
            if signedness != "signless":
                assert cast_input.owner.name == "builtin.unrealized_conversion_cast"
                assert cast_input.owner.operands[0] == source


def test_remote_copy_requires_vector():
    with pytest.raises(TlaCoreAPIError, match="tla.vector"):
        assert _ir(in_vector=False)


def test_barrier_all_requires_vector():
    @tla.kernel
    def kernel():
        tla_dist.barrier_all()

    with pytest.raises(TlaCoreAPIError, match="tla.vector"):
        kernel.dump_mlir()


@pytest.mark.parametrize("transport", ["rdma", "udma"])
def test_quiet_frontend(transport):
    @tla.kernel
    def kernel(workspace: tla.Tensor, pe: tla.Int32):
        with tla.vector():
            params = _NETWORK_PARAMS[transport](ub_workspace=workspace, event_id=2)
            tla_dist.quiet(pe, params)

    text = kernel.dump_mlir(type_args=(_tensor(space=tla.AddressSpace.ub), tla.Int32(1)))
    line = next(line for line in text.splitlines() if "tla_dist.quiet" in line)
    assert f'transport = "{transport}"' in line
    assert ("event_id = 2 : i32" in line) == (transport == "rdma")
    assert tla_dist.quiet.__name__ in tla_dist.__all__


@pytest.mark.parametrize("params", [tla_dist.params.MTERemoteCopyParams(), tla_dist.params.RemoteCopyParams(), None])
def test_quiet_rejects_other_transports(params):
    @tla.kernel
    def kernel(pe: tla.Int32):
        with tla.vector():
            tla_dist.quiet(pe, params)

    with pytest.raises(TlaLoweringError, match="requires UDMARemoteCopyParams or RDMARemoteCopyParams"):
        kernel.dump_mlir(type_args=(tla.Int32(1),))


@pytest.mark.parametrize(
    "transport,scratch,event_id,message",
    [
        ("rdma", False, 0, "requires both"),
        ("rdma", True, None, "requires both"),
        ("rdma", True, -1, "event_id must be in range 0..7"),
        ("rdma", True, 8, "event_id must be in range 0..7"),
        ("rdma", True, True, "event_id must be a compile-time integer"),
    ],
)
def test_quiet_checks_resources(transport, scratch, event_id, message):
    @tla.kernel
    def kernel(workspace: tla.Tensor, pe: tla.Int32):
        with tla.vector():
            params = _NETWORK_PARAMS[transport](ub_workspace=workspace if scratch else None, event_id=event_id)
            tla_dist.quiet(pe, params)

    with pytest.raises(TlaLoweringError, match=message):
        kernel.dump_mlir(type_args=(_tensor(space=tla.AddressSpace.ub), tla.Int32(1)))


@pytest.mark.parametrize("transport", ["rdma", "udma"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_copy_and_quiet_select_the_same_qp(transport, dynamic):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, workspace: tla.Tensor, pe: tla.Int32, qp: tla.Int32):
        with tla.vector():
            params = _NETWORK_PARAMS[transport](qp_idx=qp + 1 if dynamic else 1, ub_workspace=workspace, event_id=0)
            tla_dist.get_nbi(dst, src, pe, params)
            tla_dist.quiet(pe, params)

    text = kernel.dump_mlir(
        type_args=(_tensor(), _tensor(), _tensor(space=tla.AddressSpace.ub), tla.Int32(1), tla.Int32(0))
    )
    copy = _copy_line(text)
    qp_operand = _operands(copy)[3]
    quiet = next(line for line in text.splitlines() if "tla_dist.quiet" in line)
    quiet_qp = _operands(quiet)[1]
    if dynamic:
        assert quiet_qp == qp_operand
        assert "arith.addi" in text
    else:
        for value in (qp_operand, quiet_qp):
            definition = next(line for line in text.splitlines() if line.strip().startswith(value + " ="))
            assert "1 : i32" in definition


@pytest.mark.parametrize("direction", ["get", "put"])
@pytest.mark.parametrize(
    "params_type,transport",
    [
        (tla_dist.params.MTERemoteCopyParams, "mte"),
        (tla_dist.params.UDMARemoteCopyParams, "udma"),
        (tla_dist.params.RDMARemoteCopyParams, "rdma"),
    ],
)
def test_nbi_selects_direction_and_transport(direction, params_type, transport):
    copy = getattr(tla_dist, direction + "_nbi")

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, buf: tla.Tensor, pe: tla.Int32, qp: tla.Int32):
        with tla.vector():
            if tla.const_expr(transport == "mte"):
                params = params_type(ub_workspace=buf, event_id=2)
            else:
                params = params_type(qp_idx=qp, ub_workspace=buf, event_id=2)
            copy(dst, src, pe=pe, params=params)

    ir = kernel.dump_mlir(
        type_args=(_tensor(), _tensor(), _tensor(space=tla.AddressSpace.ub), tla.Int32(1), tla.Int32(0))
    )
    line = _copy_line(ir)
    assert f"tla_dist.{direction}_nbi " in line
    assert "mode =" not in line
    assert "wqe_pipe" not in line
    assert f'transport = "{transport}"' in line
    assert "event_id = 2 : i32" in line
    if transport != "mte":
        assert "%arg4" in line


@pytest.mark.parametrize("params", [tla_dist.params.RemoteCopyParams(), tla.params.CopyUbToGmParams()])
def test_nbi_requires_transport_specific_params(params):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            tla_dist.put_nbi(dst, src, 0, params)

    with pytest.raises(TlaLoweringError, match="requires MTERemoteCopyParams"):
        kernel.dump_mlir(type_args=(_tensor(), _tensor()))


def test_nbi_mte_compact_put_without_workspace():
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            tla_dist.put_nbi(dst, src, 1, tla_dist.params.MTERemoteCopyParams(compact=True))

    line = _copy_line(kernel.dump_mlir(type_args=(_tensor(), _tensor(space=tla.AddressSpace.ub))))
    assert "compact" in line
    assert "event_id" not in line


def test_nbi_udma_requires_mte3_workspace():
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            tla_dist.get_nbi(dst, src, 1, tla_dist.params.UDMARemoteCopyParams())

    with pytest.raises(TlaLoweringError, match="requires both a UB scratch tensor and event_id"):
        kernel.dump_mlir(type_args=(_tensor(), _tensor()))


def test_collective_team_and_world_routes():
    @tla.kernel
    def kernel(team: tla.Int32):
        with tla.vector():
            tla_dist.sync()
            tla_dist.sync("mte", team)
            tla_dist.sync_all("rdma")
            tla_dist.barrier(team)
            tla_dist.barrier("rdma", team)
            tla_dist.barrier_all()

    ir = kernel.dump_mlir(type_args=(tla.Int32(1),))
    for op, attr in (
        ("sync_all", ""),
        ("sync", "mte"),
        ("sync_all", "rdma"),
        ("barrier", ""),
        ("barrier", "rdma"),
        ("barrier_all", ""),
    ):
        assert any(
            line.strip().partition(" ")[0] == f"tla_dist.{op}"
            and (f'transport = "{attr}"' in line if attr else "transport" not in line)
            for line in ir.splitlines()
        )


def test_explicit_mte_barrier_rejected():
    @tla.kernel
    def kernel():
        with tla.vector():
            tla_dist.barrier_all("mte")

    with pytest.raises(TlaLoweringError, match="requires transport"):
        kernel.dump_mlir(type_args=())


@pytest.mark.parametrize(
    "dtype", [tla.Int8, tla.UInt8, tla.Int16, tla.UInt16, tla.Int32, tla.UInt32, tla.Int64, tla.UInt64, tla.Float32]
)
def test_wait_uses_tensor_element_type(tmp_path, dtype):
    @tla.kernel
    def kernel(word: tla.Tensor):
        with tla.vector():
            tla_dist.wait(signal_var=word, signal_val=1)
            tla_dist.wait_op(signal_var=word, signal_op=tla_dist.CMP_GT, signal_val=1)

    ir = kernel.dump_mlir(type_args=(_tensor(dtype),))
    assert '"tla_dist.wait"' in ir and '"tla_dist.wait_op"' in ir
    compiler = resolve_tla_dist_compile()
    if compiler is None:
        pytest.skip("build TlaDistCompile to check typed wait lowering")
    source = tmp_path / "wait.mlir"
    source.write_text(ir)
    result = subprocess.run([str(compiler), str(source), "-o", "-"], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    suffix = "float" if dtype is tla.Float32 else dtype.__name__.lower()
    assert f"call @tla_dist_wait_{suffix}(" in result.stdout
    assert f"call @tla_dist_wait_op_{suffix}(" in result.stdout


def test_signal_result_and_errors():
    @tla.kernel
    def kernel(word: tla.Tensor, out: tla.Tensor, pe: tla.Int32):
        with tla.vector():
            tla_dist.signal_op(signal_var=word, signal_val=7, signal_op=tla_dist.SIGNAL_SET, pe=pe)
            out[0, 0] = tla_dist.signal_wait(signal_var=word, signal_op=tla_dist.ComparisonType.CMP_GE, signal_val=3)

    args = (_tensor(tla.Int32), _tensor(tla.Int32), tla.Int32(1))
    ir = kernel.dump_mlir(type_args=args)
    assert '"tla_dist.signal_op"' in ir
    assert any('"tla_dist.signal_wait"' in line and line.endswith(" -> i32") for line in ir.splitlines())
    with pytest.raises(TlaLoweringError, match="Int32 signal"):
        kernel.dump_mlir(type_args=(_tensor(tla.UInt32), *args[1:]))
    with pytest.raises(TlaLoweringError, match="GM tensor"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32, tla.AddressSpace.ub), *args[1:]))


def _assert_constant_operand(ir, op, index, value, dtype):
    call = next(line for line in ir.splitlines() if f'"tla_dist.{op}"(' in line)
    operands = call.split("(", 1)[1].split(")", 1)[0].split(", ")
    definition = f"{operands[index]} = arith.constant {value} : {dtype}"
    assert definition in (line.strip() for line in ir.splitlines())


@pytest.mark.parametrize("op,code", [(tla_dist.SignalOp.SIGNAL_SET, 0), (tla_dist.SignalOp.SIGNAL_ADD, 1)])
def test_signal_op_code(op, code):
    @tla.kernel
    def kernel(word: tla.Tensor, pe: tla.Int32):
        with tla.vector():
            tla_dist.signal_op(word, 7, op, pe)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32), tla.Int32(2)))
    _assert_constant_operand(ir, "signal_op", 2, code, "i32")


@pytest.mark.parametrize("op", ["SET", 0, tla_dist.CMP_EQ])
def test_signal_op_requires_signal_enum(op):
    @tla.kernel
    def kernel(word: tla.Tensor):
        with tla.vector():
            tla_dist.signal_op(word, 7, op, 0)

    with pytest.raises(TlaLoweringError, match="signal_op must be a SignalOp member"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),))


def test_wait_requires_tensor():
    @tla.kernel
    def kernel(word: tla.Tensor):
        with tla.vector():
            tla_dist.wait(word.ptr, 1)

    with pytest.raises(TlaCoreAPIError, match="expected tensor"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),))


@pytest.mark.parametrize("cmp", ["EQ", 0, tla_dist.SIGNAL_SET])
def test_signal_wait_requires_comparison_enum(cmp):
    @tla.kernel
    def kernel(word: tla.Tensor):
        with tla.vector():
            tla_dist.signal_wait(word, cmp, 7)

    with pytest.raises(TlaLoweringError, match="signal_op must be a ComparisonType member"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),))


@pytest.mark.parametrize(
    "name,code", [("CMP_EQ", 0), ("CMP_NE", 1), ("CMP_GT", 2), ("CMP_GE", 3), ("CMP_LT", 4), ("CMP_LE", 5)]
)
def test_comparison_code(name, code):
    cmp = getattr(tla_dist, name)
    assert cmp is tla_dist.ComparisonType[name]

    @tla.kernel
    def kernel(word: tla.Tensor):
        with tla.vector():
            tla_dist.wait_op(word, cmp, 7)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    _assert_constant_operand(ir, "wait_op", 1, code, "i32")


def test_wait_uint64_preserves_high_bit():
    @tla.kernel
    def kernel(word: tla.Tensor):
        with tla.vector():
            tla_dist.wait_op(word, tla_dist.CMP_LE, 0xFFFFFFFFFFFFFFFF)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.UInt64),))
    _assert_constant_operand(ir, "wait_op", 2, -1, "i64")


@pytest.mark.parametrize("capacity", [1, 3, 4, 8])
@pytest.mark.parametrize("mode", ["get", "put"])
def test_rma_batch_region_and_dynamic_loop(capacity, mode):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, workspace: tla.Tensor, count: tla.Int32):
        params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=workspace, event_id=2)
        with tla.vector():
            with tla_dist.rma.batch(1, params, max_wqes=capacity) as batch:
                for index in tla.range(count):
                    if index >= 0:
                        if tla.const_expr(mode == "get"):
                            batch.get_nbi(dst, src)
                        else:
                            batch.put_nbi(dst, src)
            tla_dist.quiet(1, params)

    text = kernel.dump_mlir(type_args=(_tensor(), _tensor(), _tensor(space=tla.AddressSpace.ub), tla.Int32(5)))
    assert '"tla_dist.rma_batch"' in text
    assert f'"tla_dist.batch_{mode}_nbi"' in text
    assert text.count('"tla_dist.batch_end"') == 1
    assert "scf.for" in text and "scf.if" in text


@pytest.mark.parametrize("capacity", [True, 0, -1, 32758, 1.5, "4"])
def test_rma_batch_rejects_capacity(capacity):
    with pytest.raises(TlaLoweringError, match="max_wqes"):
        tla_dist.rma.batch(1, tla_dist.params.UDMARemoteCopyParams(), max_wqes=capacity)


@pytest.mark.parametrize(
    "params",
    [
        tla_dist.params.MTERemoteCopyParams(),
        tla_dist.params.RDMARemoteCopyParams(),
        None,
    ],
)
def test_rma_batch_rejects_other_transports(params):
    with pytest.raises(TlaLoweringError, match="requires UDMARemoteCopyParams"):
        tla_dist.rma.batch(1, params)


def test_rma_batch_rejects_mixed_direction():
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, workspace: tla.Tensor):
        params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=workspace, event_id=2)
        with tla.vector():  # noqa: SIM117 - batch needs its own lexical with
            with tla_dist.rma.batch(1, params) as batch:
                batch.put_nbi(dst, src)
                batch.get_nbi(dst, src)

    with pytest.raises(TlaLoweringError, match="one direction"):
        kernel.dump_mlir(type_args=(_tensor(), _tensor(), _tensor(space=tla.AddressSpace.ub)))


def test_rma_batch_mixed_request_dtypes():
    @tla.kernel
    def kernel(
        dst: tla.Tensor,
        src: tla.Tensor,
        dst_bf: tla.Tensor,
        src_bf: tla.Tensor,
        workspace: tla.Tensor,
    ):
        params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=workspace, event_id=2)
        with tla.vector():  # noqa: SIM117 - batch needs its own lexical with
            with tla_dist.rma.batch(1, params) as batch:
                batch.put_nbi(dst, src)
                batch.put_nbi(dst_bf, src_bf)

    text = kernel.dump_mlir(
        type_args=(
            _tensor(),
            _tensor(),
            _tensor(tla.BFloat16),
            _tensor(tla.BFloat16),
            _tensor(space=tla.AddressSpace.ub),
        )
    )
    assert text.count('"tla_dist.batch_put_nbi"') == 2
    assert text.count('"tla_dist.batch_end"') == 1


@pytest.mark.parametrize("queue_name", ["pe", "qp_idx"])
def test_rma_batch_preserves_dynamic_queue_width_and_rejects_large_constants(queue_name):
    from catccos.tla_dist.rma import _batch_queue_operand

    with pytest.raises(TlaLoweringError, match="outside the Int32"):
        _batch_queue_operand(2**32 + 1, queue_name, None)


def test_rma_batch_capture_requires_its_real_tensor_resource():
    from catlass.tla_ast_decorators import _reject_host_captures

    # A dataclass by itself does not bypass Catlass's host-effect guard. The
    # positive dynamic-loop tests above carry the actual UB tensor resource.
    batch = tla_dist.rma.batch(1, tla_dist.params.UDMARemoteCopyParams())
    with pytest.raises(TlaCoreAPIError, match="Only tla handles"):
        _reject_host_captures(("batch",), (batch,), "range")


def test_rma_batch_compile_validates_source_before_shared_pipeline(monkeypatch):
    from catccos.tla_dist import compiler

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, workspace: tla.Tensor):
        params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=workspace)
        with tla.vector():  # noqa: SIM117 - batch needs its own lexical with
            with tla_dist.rma.batch(1, params) as batch:
                batch.put_nbi(dst, src)
                return

    def unexpected_lowering(*args):
        pytest.fail("invalid batch source reached the shared compilation pipeline")

    monkeypatch.setattr(compiler, "_compile_fusion", unexpected_lowering)
    with pytest.raises(TlaLoweringError, match="return"):
        tla_dist.compile(kernel, _tensor(), _tensor(), _tensor(space=tla.AddressSpace.ub))


def test_rma_batch_registers_dialect_before_creating_ops_in_cold_context():
    from catlass.base_dsl import BaseDSL

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, workspace: tla.Tensor):
        params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=workspace, event_id=2)
        with tla.vector():  # noqa: SIM117 - batch needs its own lexical with
            with tla_dist.rma.batch(1, params) as batch:
                batch.put_nbi(dst, src)

    # No quiet or other communication loads the dialect on this path. Each
    # BaseDSL lowering owns a fresh Context, so batch must register it first.
    lowered = BaseDSL()._lower(
        kernel.fn,
        kind=kernel.kind,
        options=dict(kernel.options),
        type_args=(_tensor(), _tensor(), _tensor(space=tla.AddressSpace.ub)),
        location=kernel.decorator_location,
    )
    text = lowered.asm(generic=True)
    for name in ("tla_dist.rma_batch", "tla_dist.batch_put_nbi", "tla_dist.batch_end"):
        assert lowered.context.is_registered_operation(name)
        assert text.count(f'"{name}"') == 1
    assert lowered.module.operation.verify()
