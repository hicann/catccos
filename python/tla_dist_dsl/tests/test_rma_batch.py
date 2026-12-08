"""Host checks of lexical policy and the real C++ batch algorithm.

These do not establish CANN compilation or NPU completion correctness.
"""

import ast
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def scope_module():
    spec = importlib.util.spec_from_file_location(
        "batch_scope_test", ROOT / "catccos/tla_dist/_batch_scope.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "body",
    [
        "return",
        "break",
        "continue",
        "raise RuntimeError()",
        "yield 1",
        "alias = batch",
        "sink(batch)",
        "batch = None",
        "box[0] = batch",
        "def inner():\n    pass",
        "try:\n    pass\nfinally:\n    pass",
    ],
)
def test_scope_rejects_escape_and_nonlocal_exits(body):
    node = ast.parse(
        "with rma.batch(pe, params) as batch:\n    " + body.replace("\n", "\n    ")
    ).body[0]
    with pytest.raises(ValueError):
        scope_module().validate_scope(node)


def test_scope_accepts_dynamic_loop_and_local_control_flow():
    node = ast.parse("""
with rma.batch(pe, params) as batch:
    for i in tla.range(count):
        if predicate:
            batch.put_nbi(dst, src)
        for j in range(3):
            if j:
                continue
            break
""").body[0]
    scope_module().validate_scope(node)


def test_real_cpp_state_machine(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable; native validation still required")
    (tmp_path / "shmem.h").write_text(r"""
#pragma once
#include <cstdint>
#include <stdexcept>
#include <vector>
#define CATLASS_DEVICE inline
#define __gm__
#define __ubuf__
#define CATLASS_ARCH 3510
constexpr int PIPE_MTE3 = 3;
constexpr bool ACLSHMEM_RELAY_SUPPORTED = false, ACLSHMEM_UDMA_SUPPORTED = true;
struct aclshmemx_submit_state_t { uint32_t pending_count=0, reserved=0; };
struct aclshmemx_defer_t { aclshmemx_submit_state_t& state; };
struct aclshmemx_submit_t { aclshmemx_submit_state_t& state; };
struct Config { int cqe; };
inline constexpr Config ACLSHMEMX_UDMA_OP_CONFIG_NO_CQE{0}, default_config{1};
struct Device { bool is_aclshmem_initialized=true; void* heap_base=(void*)1; int npes=3,mype=0; };
struct Info { uint32_t qp_num=2; struct { uint64_t sq_ptr=1,scq_ptr=1,mem_ptr=1; } direct; };
inline Device device; inline Info info;
inline Device* aclshmemi_get_state() { return &device; }
inline Info* aclshmemi_udma_qp_info_fetch() { return &info; }
template<class... T> inline void aclshmemi_kernel_abort(const char*,T...) { throw std::runtime_error("trap"); }
struct Entry { uintptr_t src,dst; uint32_t bytes; bool submit; bool get; };
inline std::vector<Entry> trace;
template<bool Get, class Action> void action(uint8_t* dst,uint8_t* src,uint32_t n,Action a) {
    constexpr bool submit=std::is_same<Action,aclshmemx_submit_t>::value;
    if(a.state.reserved) throw std::runtime_error("reserved");
    trace.push_back({(uintptr_t)src,(uintptr_t)dst,n,submit,Get});
    if constexpr(submit) a.state.pending_count=0; else ++a.state.pending_count;
}
template<class T,int Pipe,const Config& C=default_config,class A>
void aclshmemx_udma_qp_get_nbi(T* d,T* s,T*,uint32_t n,int,uint32_t,uint32_t,A a) {
    static_assert(C.cqe==std::is_same<A,aclshmemx_submit_t>::value);
    action<true>(d,s,n,a);
}
template<class T,int Pipe,const Config& C=default_config,class A>
void aclshmemx_udma_qp_put_nbi(T* d,T* s,T*,uint32_t n,int,uint32_t,uint32_t,A a) {
    static_assert(C.cqe==std::is_same<A,aclshmemx_submit_t>::value);
    action<false>(d,s,n,a);
}
""")
    header = ROOT / "csrc/mlir/bc/Vector/udma_batch.h"
    (tmp_path / "main.cpp").write_text(
        '#include <type_traits>\n#include "'
        + str(header)
        + '"\n'
        + r"""
#include <cassert>
int main() {
    alignas(32) uint8_t scratch[512]{};
    for (int capacity : {1,3,4,8}) for (int n=0;n<129;++n) for(int get=0;get<2;++get) {
        UDMABatchState s;
        trace.clear(); beginBatch(s,scratch,1,1,capacity,0);
        for(int i=0;i<n;++i) {
            auto* src=reinterpret_cast<uint8_t*>(uintptr_t(4096+i*256));
            auto* dst=reinterpret_cast<uint8_t*>(uintptr_t(65536+i*256));
            if(get) BatchSegment<true>{s}(dst,src,32+i);
            else BatchSegment<false>{s}(dst,src,32+i);
            assert(s.native.pending_count+s.has_tail<unsigned(capacity));
        }
        if(get) endBatch<true>(s); else endBatch<false>(s);
        assert(trace.size()==unsigned(n));
        for(int i=0;i<n;++i) {
            assert(trace[i].src==unsigned(4096+i*256));
            assert(trace[i].dst==unsigned(65536+i*256));
            assert(trace[i].bytes==unsigned(32+i));
            assert(trace[i].get==bool(get));
            assert(trace[i].submit==((i+1)%capacity==0||i==n-1));
        }
        assert(s.closed && !s.has_tail && s.native.pending_count==0 && s.native.reserved==0);
    }
    for(int64_t pe : {-1LL,0LL,3LL,4294967297LL}) {
        try { validateBatchQueue(pe,0); assert(false); } catch(const std::runtime_error&) {}
    }
    for(int64_t qp : {-1LL,2LL,4294967297LL}) {
        try { validateBatchQueue(1,qp); assert(false); } catch(const std::runtime_error&) {}
    }
}
"""
    )
    executable = tmp_path / "state-test"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(tmp_path),
            str(tmp_path / "main.cpp"),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(executable)], check=True, capture_output=True, text=True)


@pytest.mark.parametrize(
    "declaration",
    [
        "with namespace.batch(pe, params) as batch:\n        return",
        "with alias(pe, params) as batch:\n        return",
        "local = namespace.batch\n    with local(pe, params) as batch:\n        return",
    ],
)
def test_original_source_aliases_are_validated(tmp_path, declaration):
    path = tmp_path / "alias_kernel.py"
    path.write_text(
        "from types import SimpleNamespace\n"
        "def batch_callable(*args): pass\n"
        "namespace = SimpleNamespace(batch=batch_callable)\n"
        "alias = batch_callable\n"
        "def kernel(pe, params):\n    " + declaration + "\n"
    )
    spec = importlib.util.spec_from_file_location("alias_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(ValueError, match="return"):
        scope_module().validate_kernel_batches(
            module.kernel, module.batch_callable, ValueError
        )


def test_reachable_helper_and_lexical_escape_are_validated(tmp_path):
    path = tmp_path / "helper_kernel.py"
    path.write_text(
        "def batch_callable(*args): pass\n"
        "def helper(pe, params):\n"
        "    with batch_callable(pe, params) as batch:\n"
        "        batch.put_nbi(dst, src)\n"
        "    sink(batch)\n"
        "def kernel(pe, params):\n"
        "    helper(pe, params)\n"
    )
    spec = importlib.util.spec_from_file_location("helper_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(ValueError, match="outside"):
        scope_module().validate_kernel_batches(
            module.kernel, module.batch_callable, ValueError
        )


def test_real_cpp_segmentation(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    header = ROOT / "csrc/mlir/bc/Vector/network_segments.h"
    (tmp_path / "segments.cpp").write_text(
        r"""
#include <cstdint>
#include <vector>
#include <cassert>
#define CATLASS_DEVICE inline
#define __gm__
template<class T,int Rank> struct memref_t { T* aligned; int64_t offset; };
template<class T,int Rank> T* basePtr(memref_t<T,Rank>* p) { return p->aligned+p->offset; }
struct TensorDesc { uint32_t originShape0,originShape1; int64_t stride0,stride1,coord0,coord1; };
struct Segment { uintptr_t src,dst; uint32_t bytes; };
std::vector<Segment> segments;
struct Consumer { void operator()(uint8_t* dst,uint8_t* src,uint32_t n) {
    segments.push_back({(uintptr_t)src,(uintptr_t)dst,n});
} };
"""
        + '#include "'
        + str(header)
        + '"\n'
        + r"""
int main() {
    memref_t<float,2> src{(float*)uintptr_t(0x100000000ULL),3};
    memref_t<float,2> dst{(float*)uintptr_t(0x200000000ULL),7};
    TensorDesc from{2,13,24,1,1,2}, to{2,13,32,1,2,1};
    forEachTileSegment<float,268435456>(&src,&dst,from,to,Consumer{});
    assert(segments.size()==2);
    assert(segments[0].src==0x100000000ULL+(3+24+2)*4);
    assert(segments[1].src==segments[0].src+24*4);
    assert(segments[0].dst==0x200000000ULL+(7+2*32+1)*4);
    assert(segments[1].dst==segments[0].dst+32*4);
    assert(segments[0].bytes==52 && segments[1].bytes==52);
    segments.clear();
    TensorDesc big{2,33554433,33554433,1,0,0};
    forEachTileSegment<float,268435456>(&src,&dst,big,big,Consumer{});
    assert(segments.size()==2 && segments[0].bytes==268435456 && segments[1].bytes==8);
    assert(segments[1].src-segments[0].src==268435456);
    segments.clear();
    TensorDesc empty{0,13,24,1,0,0};
    forEachTileSegment<float,268435456>(&src,&dst,empty,to,Consumer{});
    assert(segments.empty());
}
"""
    )
    executable = tmp_path / "segments-test"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(tmp_path / "segments.cpp"),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(executable)], check=True, capture_output=True, text=True)


def test_while_else_cannot_jump_out_of_batch():
    node = ast.parse("""
for outer in values:
    with rma.batch(pe, params) as batch:
        while False:
            pass
        else:
            break
""").body[0].body[0]
    with pytest.raises(ValueError, match="break"):
        scope_module().validate_scope(node)
