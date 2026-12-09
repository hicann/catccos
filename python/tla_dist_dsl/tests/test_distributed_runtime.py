# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host contracts of the standalone SHMEM device runners."""

from __future__ import annotations

import importlib
import os
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
UID = b"rank-zero\x00uid"
HEAP_BYTES = 64 * 1024 * 1024


class FakeDist:
    def __init__(self, events, rank=0, world_size=2):
        self.events = events
        self.rank = rank
        self.world_size = world_size
        self.peer_failure = None
        self.peer_value = None

    def get_rank(self):
        return self.rank

    def get_world_size(self):
        return self.world_size

    def init_process_group(self, backend, **kwargs):
        assert backend == "gloo" and kwargs["timeout"].total_seconds() > 0
        self.events.append(("start_group",))

    def destroy_process_group(self):
        self.events.append(("destroy_group",))

    def all_gather_object(self, results, entry):
        phase, value, _ = entry
        results[:] = [entry] * self.world_size
        if self.peer_failure and phase == self.peer_failure[0]:
            results[1 - self.rank] = phase, value, self.peer_failure[1]
        if self.peer_value and phase == self.peer_value[0]:
            results[1 - self.rank] = phase, self.peer_value[1], None

    def broadcast_object_list(self, values, src):
        assert src == 0
        self.events.append(("broadcast", values[0]))
        values[0] = UID


class FakeShmem(ModuleType):
    def __init__(self, events):
        super().__init__("shmem")
        self.events = events
        self.failures = {}
        self.uid = UID
        self.OpEngineType = SimpleNamespace(ROCE=4, UDMA=8)
        self.InitMode = SimpleNamespace(UNIQUEID=2)
        self.UniqueId = SimpleNamespace(from_bytes=self.decode_uid)

    def call(self, operation, *args):
        self.events.append((operation, *args))
        result = self.failures.get(operation, 0)
        if isinstance(result, Exception):
            raise result
        return result

    def set_conf_store_tls(self, *args):
        return self.call("tls", *args)

    def aclshmem_get_unique_id(self):
        self.call("uid")
        return self.uid

    def decode_uid(self, uid):
        self.call("decode_uid", uid)
        return SimpleNamespace(raw=uid)

    def InitAttr(self):
        self.call("attr")
        return SimpleNamespace(option_attr=SimpleNamespace(data_op_engine_type=1))

    def aclshmem_init_using_unique_id(self, *args):
        return self.call("init", *args)

    def aclshmemx_set_attr_uniqueid_args(self, rank, world_size, heap_size, uid, attr):
        attr.option_attr.data_op_engine_type = 1
        return self.call("set_attr", rank, world_size, heap_size, uid.raw)

    def aclshmemx_set_qp_num(self, *args):
        return self.call("qp_num", *args)

    def aclshmemx_init_attr(self, mode, attr):
        return self.call("init_attr", mode, attr.option_attr.data_op_engine_type)

    def aclshmem_create_tensor(self, shape, *, dtype, device_id):
        tensor = object()
        self.call("allocate", shape, dtype, device_id, tensor)
        return tensor

    def aclshmem_free_tensor(self, tensor):
        self.call("free", tensor)

    def aclshmem_barrier_all(self):
        self.call("barrier")

    def aclshmem_finalize(self):
        return self.call("finalize")


@pytest.fixture
def fake_runtime(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "tests/end_to_end"))
    fixture = importlib.import_module("shmem_fixture")
    events = []
    dist = FakeDist(events)
    shmem = FakeShmem(events)
    torch = ModuleType("torch")
    torch.distributed = dist
    torch.float32 = "float32"
    torch.empty = lambda *args, **kwargs: SimpleNamespace(element_size=lambda: 4)
    torch.npu = SimpleNamespace(
        set_device=lambda device: events.append(("set_device", device)),
        get_device_name=lambda device: "Ascend 950",
        synchronize=lambda: shmem.call("synchronize"),
    )
    shared_bitcode = tmp_path / "bc" / "pinned"
    shared_bitcode.mkdir(parents=True)
    catlass = ModuleType("catlass")
    catlass.bc_compile = SimpleNamespace(init=lambda: shared_bitcode)
    catccos = ModuleType("catccos")

    def compile_kernel(*args, **kwargs):
        assert not kwargs
        return shmem.call("compile")

    catccos.tla_dist = SimpleNamespace(compile=compile_kernel)
    for name, module in (
        ("torch", torch),
        ("torch_npu", ModuleType("torch_npu")),
        ("shmem", shmem),
        ("catccos", catccos),
        (catlass.__name__, catlass),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("LOCAL_RANK", "7")
    return fixture, events, dist, shmem, torch


@pytest.mark.parametrize("transport,engine", [("mte", None), ("rdma", 4), ("udma", 8)])
@pytest.mark.parametrize("rank", [0, 1])
def test_public_uid_initialization_and_symmetric_cleanup(fake_runtime, transport, engine, rank):
    fixture, events, dist, _, _ = fake_runtime
    dist.rank = rank
    with fixture.initialized_runtime(transport) as runtime, runtime.allocations() as allocate:
        first = allocate((2, 3))
        second = allocate((4,), "other")
        runtime.launch(lambda **_: None)
    setup = [("start_group",), ("set_device", 7), ("tls", False, "")]
    if rank == 0:
        setup.append(("uid",))
    setup.append(("broadcast", UID if rank == 0 else None))
    if engine is None:
        setup.append(("init", rank, 2, HEAP_BYTES, UID))
    else:
        setup.extend(
            [
                ("decode_uid", UID),
                ("attr",),
                ("set_attr", rank, 2, HEAP_BYTES, UID),
                ("qp_num", engine, 2),
                ("init_attr", 2, engine),
            ]
        )
    assert events == setup + [
        ("allocate", (2, 3), "float32", 7, first),
        ("allocate", (4,), "other", 7, second),
        ("synchronize",),
        ("barrier",),
        ("synchronize",),
        ("synchronize",),
        ("free", second),
        ("free", first),
        ("synchronize",),
        ("finalize",),
        ("destroy_group",),
    ]


@pytest.mark.parametrize(
    ("transport", "phase", "last_call"),
    [
        ("mte", "device and SHMEM setup", "set_device"),
        ("mte", "compiler cache setup", "set_device"),
        ("mte", "set_conf_store_tls", "tls"),
        ("mte", "aclshmem_get_unique_id", "uid"),
        ("mte", "validate SHMEM unique ID", "broadcast"),
        ("mte", "aclshmem_init_using_unique_id", "init"),
        ("rdma", "aclshmemx_set_attr_uniqueid_args", "set_attr"),
        ("udma", "aclshmemx_set_qp_num", "qp_num"),
        ("udma", "aclshmemx_init_attr", "init_attr"),
    ],
)
def test_peer_setup_failure_stops_before_next_native_phase(fake_runtime, transport, phase, last_call):
    fixture, events, dist, _, _ = fake_runtime
    dist.peer_failure = phase, "status -7"
    with (
        pytest.raises(RuntimeError, match=f"{phase} failed on rank 1: status -7"),
        fixture.initialized_runtime(transport),
    ):
        pytest.fail("must not yield a partially initialized runtime")
    assert events[-2][0] == last_call
    assert events[-1] == ("destroy_group",)


@pytest.mark.parametrize("uid", [b"", "not-bytes"])
def test_invalid_uid_stops_mte_initialization(fake_runtime, uid):
    fixture, events, dist, shmem, _ = fake_runtime
    shmem.uid = uid
    dist.broadcast_object_list = lambda values, src: None
    with pytest.raises(RuntimeError, match="must be nonempty bytes"), fixture.initialized_runtime("mte"):
        pytest.fail("must not initialize with an invalid UID")
    assert ("init", 0, 2, HEAP_BYTES, uid) not in events


@pytest.mark.parametrize("failure", ["tls", "uid", "set_attr", "qp_num", "init_attr"])
def test_local_initialization_error_reports_rank_and_status(fake_runtime, failure):
    fixture, events, _, shmem, _ = fake_runtime
    shmem.failures[failure] = RuntimeError("injected UID error") if failure == "uid" else -22
    with (
        pytest.raises(RuntimeError, match="rank 0:.*(status -22|injected UID error)"),
        fixture.initialized_runtime("udma"),
    ):
        pytest.fail("must not yield a partially initialized runtime")
    assert events[-2][0] == failure
    assert events[-1] == ("destroy_group",)


def test_allocation_contract_mismatch_keeps_known_prior_allocation(fake_runtime):
    fixture, events, dist, _, _ = fake_runtime
    with (
        pytest.raises(RuntimeError, match="symmetric allocation 1 differs across ranks"),
        fixture.initialized_runtime("mte") as runtime,
        runtime.allocations() as allocate,
    ):
        first = allocate((2,))
        dist.peer_value = "symmetric allocation 1", ((3,), "other", 6)
        allocate((2,))
    assert events[-6:] == [
        ("allocate", (2,), "float32", 7, first),
        ("synchronize",),
        ("free", first),
        ("synchronize",),
        ("finalize",),
        ("destroy_group",),
    ]


@pytest.mark.parametrize("failure", ["allocation", "launch", "synchronize", "free"])
def test_unknown_native_state_stops_collective_cleanup(fake_runtime, failure):
    fixture, events, _, shmem, _ = fake_runtime
    with (
        pytest.raises(RuntimeError, match="rank 0:.*injected"),
        fixture.initialized_runtime("mte") as runtime,
        runtime.allocations() as allocate,
    ):
        first = allocate((2,))
        if failure == "allocation":
            shmem.failures["allocate"] = RuntimeError("injected during tensor construction")
            allocate((3,))
        elif failure == "launch":
            shmem.failures["launch"] = RuntimeError("injected launch")
            runtime.launch(lambda **_: shmem.call("launch"))
        else:
            shmem.failures[failure] = RuntimeError(f"injected {failure}")
    assert ("finalize",) not in events
    assert (("free", first) in events) == (failure == "free")
    assert events[-1] == ("destroy_group",)


def test_fixture_uses_isolated_kernel_cache_and_shared_bitcode(fake_runtime, monkeypatch, tmp_path):
    fixture, _, _, _, _ = fake_runtime
    monkeypatch.setenv("CATLASS_DSL_CACHE_DIR", str(tmp_path))
    with fixture.initialized_runtime("mte") as runtime:
        kernel_cache = Path(os.environ["CATLASS_DSL_CACHE_DIR"])
        assert kernel_cache != tmp_path
        assert (kernel_cache / "bc").resolve() == tmp_path / "bc"
        runtime.compile(None)
    assert not kernel_cache.exists()
    assert Path(os.environ["CATLASS_DSL_CACHE_DIR"]) == tmp_path


def test_peer_submit_failure_stops_before_kernel_completion(fake_runtime):
    fixture, events, dist, shmem, _ = fake_runtime
    dist.peer_failure = "kernel submission", "injected dispatch failure"
    with (
        pytest.raises(RuntimeError, match="kernel submission failed on rank 1"),
        fixture.initialized_runtime("mte") as runtime,
    ):
        runtime.launch(lambda **_: shmem.call("submit"))
    assert events[-4:] == [("synchronize",), ("barrier",), ("submit",), ("destroy_group",)]


def test_transport_disagreement_stops_before_native_setup(fake_runtime):
    fixture, events, dist, _, _ = fake_runtime
    dist.peer_value = "SHMEM transport", "rdma"
    with pytest.raises(RuntimeError, match="SHMEM transport differs across ranks"), fixture.initialized_runtime("mte"):
        pytest.fail("must not start SHMEM setup")
    assert events == [("start_group",), ("destroy_group",)]


def test_recoverable_error_remains_primary_if_finalize_fails(fake_runtime):
    fixture, events, _, shmem, _ = fake_runtime
    shmem.failures["finalize"] = -6
    with (
        pytest.raises(RuntimeError, match="compilation failed on rank 0") as failure,
        fixture.initialized_runtime("mte") as runtime,
        runtime.allocations() as allocate,
    ):
        first = allocate((2,))
        shmem.failures["compile"] = RuntimeError("injected compilation failure")
        runtime.compile(None)
    assert "aclshmem_finalize failed on rank 0: RuntimeError: status -6" in str(failure.value.__cause__)
    assert events[-5:] == [("synchronize",), ("free", first), ("synchronize",), ("finalize",), ("destroy_group",)]


def _mock_module(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _mock_example_runtime(monkeypatch, fake_runtime, rank):
    fixture, _, dist, _, torch = fake_runtime
    dist.rank = rank
    torch.__path__ = []
    _mock_module(
        monkeypatch,
        "torch.distributed",
        **{
            name: getattr(dist, name)
            for name in ("init_process_group", "all_gather_object", "broadcast_object_list", "destroy_process_group")
        },
    )
    torch.npu.get_device_properties = lambda _: SimpleNamespace(cube_core_num=20)
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setenv("WORLD_SIZE", "2")
    return sys.modules[fixture.RankPhases.__module__]


@pytest.mark.parametrize("rank", [0, 1])
def test_matmul_stops_all_ranks_on_rank_zero_compile_error(monkeypatch, tmp_path, fake_runtime, rank):
    _, events, dist, shmem, torch = fake_runtime
    phases_module = _mock_example_runtime(monkeypatch, fake_runtime, rank)

    def initialize_bitcode():
        assert Path(os.environ["CATLASS_DSL_CACHE_DIR"]) == tmp_path
        assert os.environ["CATLASS_DSL_FORCE_RECOMPILE"] == "1"
        events.append(("initialize_bitcode",))

    _mock_module(
        monkeypatch,
        "catlass",
        types=SimpleNamespace(),
        tla=SimpleNamespace(jit=lambda fn: fn, kernel=lambda fn: fn, Int32=int),
        bc_compile=SimpleNamespace(init=initialize_bitcode),
    )
    params = runpy.run_path(str(ROOT / "examples/common/params.py"))
    _mock_module(
        monkeypatch, "common", __path__=[], **{name: params[name] for name in ("SwizzleParams", "TilingParams")}
    )
    monkeypatch.setitem(sys.modules, "common._rank_phases", phases_module)
    torch.float16, torch.bfloat16 = "float16", "bfloat16"
    torch.zeros = torch.empty
    torch.npu.manual_seed = lambda _: None

    def empty(*_, **kwargs):
        del kwargs
        return SimpleNamespace(uniform_=lambda *_: None, element_size=lambda: 4)

    torch.empty = empty
    shmem.failures["compile"] = RuntimeError("injected rank zero compile failure")
    if rank == 1:
        dist.peer_failure = "rank 0 compilation", "injected rank zero compile failure"

    example = runpy.run_path(str(ROOT / "examples/fusion_ops/matmul_reduce_scatter.py"))
    run = example["run"]
    monkeypatch.setitem(run.__globals__, "_to_tla", lambda tensor, layout=None: tensor)
    args = example["_argument_parser"]().parse_args(
        [
            "--m",
            "4",
            "--n",
            "4",
            "--k",
            "4",
            "--cache-dir",
            str(tmp_path),
            "--force-recompile",
        ]
    )
    with pytest.raises(RuntimeError, match="rank 0 compilation failed on rank 0"):
        run(args)
    assert events.count(("initialize_bitcode",)) == events.count(("compile",)) == int(rank == 0)
    allocation = next(event for event in events if event[0] == "allocate")
    assert events[-4:] == [("synchronize",), ("free", allocation[4]), ("finalize",), ("destroy_group",)]


@pytest.mark.parametrize("world,rank", [(1, 0), (2, 0), (2, 1)])
def test_mega_moe_allocates_and_releases_all_five_windows(monkeypatch, fake_runtime, world, rank):
    _, events, _, _, _ = fake_runtime
    phases_module = _mock_example_runtime(monkeypatch, fake_runtime, rank)
    _mock_module(monkeypatch, "examples.common", __path__=[])
    monkeypatch.setitem(sys.modules, "examples.common._rank_phases", phases_module)
    _mock_module(monkeypatch, "examples.mega_moe", __path__=[])
    _mock_module(monkeypatch, "examples.mega_moe.mega_moe")
    _mock_module(monkeypatch, "examples.mega_moe.constants", FLOAT32_MAX=1)
    _mock_module(monkeypatch, "examples.mega_moe.layouts", FusedLayout=object)
    _mock_module(monkeypatch, "examples.mega_moe.weights", prepare_gmm1_weights=None)
    _mock_module(monkeypatch, "examples.mega_moe.validation", __path__=[])
    _mock_module(monkeypatch, "examples.mega_moe.validation.combine_reference")
    _mock_module(monkeypatch, "examples.mega_moe.validation.frontend")
    _mock_module(monkeypatch, "examples.mega_moe.validation.backend", check_outputs=None)
    specs = [
        ("packed", (2, 8), "uint8"),
        ("routes", (3, 2), "int32"),
        ("counts", (3,), "int32"),
        ("expanded", (6, 16), "bfloat16"),
        ("rank_sync", (4, 32), "int32"),
    ]

    def make_inputs(*_):
        raise RuntimeError("injected after window allocation")

    _mock_module(
        monkeypatch,
        "examples.mega_moe.validation.reference",
        initial_workspace=lambda *_: {name: SimpleNamespace(shape=shape, dtype=dtype) for name, shape, dtype in specs},
        make_inputs=make_inputs,
    )

    @dataclass
    class Layout:
        dispatch: object
        aiv_jobs: int = 0
        debug_intermediates: bool = False

    args = SimpleNamespace(
        device=0,
        block_num=-1,
        heap_size=1 << 28,
        repeat=2,
        seed=0,
        epoch=0x81,
        pattern="balanced",
        m_groups_per_wave=1,
    )
    example = runpy.run_path(str(ROOT / "examples/mega_moe/validation/runner.py"))
    with pytest.raises(RuntimeError, match="injected after window allocation"):
        example["run"](args, Layout(SimpleNamespace(world=world)))
    assert ("init", rank, world, args.heap_size, UID) in events
    assert events.count(("start_group",)) == int(world > 1)
    allocs = [event for event in events if event[0] == "allocate"]
    assert [event[1:4] for event in allocs] == [(shape, dtype, 7) for _, shape, dtype in specs]
    cleanup = [("synchronize",), *(("free", allocation[4]) for allocation in reversed(allocs)), ("finalize",)]
    if world > 1:
        cleanup.append(("destroy_group",))
    assert events[-len(cleanup) :] == cleanup


def test_public_dsl_no_longer_exports_host_module():
    assert not (ROOT / "catccos/tla_dist/distributed.py").exists()
    pytest.importorskip("catlass._mlir.ir")
    from catccos import tla_dist

    assert "distributed" not in tla_dist.__all__
    assert importlib.util.find_spec("catccos.tla_dist.distributed") is None
    assert callable(tla_dist.compile)
    assert callable(tla_dist.barrier_all)
