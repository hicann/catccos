# CATCCOS Operator Implementation Patterns

This document describes the **general implementation structure** of CATCCOS fusion operators by communication/compute pattern, without expanding each operator. For the operator list, see [operators.md](../operators.md). For the API layers, see [api/api.md](../api/api.md).

---

## 1. Common Architecture

### 1.1 Layered Model

CATCCOS fusion operators are assembled along the four-layer CATLASS architecture:

```text
Kernel   ← Orchestrates MMAD and communication pipelines (AIC compute + AIV communication)
Block    ← BlockMmad (compute) + CommBlock (communication) + Scheduler
Tile     ← TileRemoteCopy (remote Put/Get, MTE/RDMA)
Basic    ← AscendC instructions, ACLSHMEM symmetric memory
```

Cross-core synchronization: `catlass/arch/cross_core_sync.hpp`
Cross-card synchronization: `catccos/arch/cross_rank_sync.hpp` + ACLSHMEM

### 1.2 Sample Directory Structure

Each runnable operator sample follows a unified layout:

```text
examples/<op_name>/
├── <op_name>_host.h      # CatccosOperator subclass + REGISTER_OPERATOR
├── <op_name>_device.h    # BlockMmad + BlockComm + Kernel type composition
├── main.cpp              # Direct-invocation entry (ACL/SHMEM initialization, launch)
├── CMakeLists.txt
├── scripts/
│   ├── build.sh
│   ├── run.sh
│   └── test_shapes.csv   # Test shape configuration
└── README.md             # Usage instructions (not available for some operators yet)
```

### 1.3 Host Module Responsibilities

The Host side encapsulates I/O logic through the `CatccosOperator` base class (`utils/catccos_operator.h`):

| Virtual function | Responsibility |
|--------|------|
| `AllocateDeviceSpace` | Allocates Device memory, and loads inputs from files during accuracy tests |
| `WriteResultFile` | Copies output D2H and saves it for accuracy verification |
| `GetWorkspaceSize` | Computes the padding / workspace size |
| `GetActualKernelType` | Returns the `CocCommType` enum |
| `CheckCocTilingParams` | Validates tiling parameters and SHMEM limits |

Operators are registered into `OperatorRegistry` through `REGISTER_OPERATOR("OpName", OpClass)`, and instances are created in `main.cpp` through `OperatorRegistry::Instance().CreateOperator("OpName")`.

### 1.4 Device Module Responsibilities

The Device side completes **type composition** in `*_device.h`, without containing the kernel function body:

1. Select `ArchTag`, tile shapes (`L1TileShape` / `L0TileShape`), and dtype/layout
2. Instantiate `BlockMmad` (from CATLASS)
3. Instantiate `BlockComm` + `TileRemoteCopy`
4. Select the compute/comm scheduler (swizzle)
5. Compose them into `DGemm::Kernel::*` or `Comm::Kernel::*`
6. Define `using Device = Catccos::DGemm::Device::DeviceDGemm<Kernel>`

### 1.5 Launch Chain

```text
main.cpp
  → CatccosOperator::AllocateDeviceSpace
  → DeviceDGemm<Kernel>::Initialize(args)
  → DeviceDGemm<Kernel>::Run(stream, blockDim, fftsAddr)
  → KernelAdapter <<<blockDim, stream>>>(params, fftsAddr)
  → Kernel::operator()(Params)
      → BlockMmad (AIC) and BlockComm (AIV) run in parallel as pipelines
```

Key types:

- `CocTilingParams` (`utils/info.h`): problem size and communication tiling parameters
- `DeviceDGemm<Kernel>` (`include/catccos/dgemm/device/device_dgemm.hpp`): Host-side Kernel launcher
- `KernelAdapter` (`include/catccos/dgemm/device/kernel_adapter.hpp`): `<<<>>>` kernel entry

Symmetric memory: `shmem_malloc(SHMEM_BUFF_BYTES)`; FFTS configuration: `shmemx_get_ffts_config()`.

---

## 2. AllGather + MatMul

**Applicable operators**: `allgather_matmul`, `allgather_matmul_with_gather_result`, `allgather_matmul_remote_read`, `allgather_matmul_rdma`, and so on, running on **Atlas A2 products, Atlas A3 products**. For the Ascend 950PR&950DT product variants, see sections 6 and 7.

**Communication semantics**: Each rank holds local rows of matrix A, gathers the complete A into the symmetric memory through AllGather, and then executes `C = A_full × B`.

**Data flow**:

```mermaid
flowchart LR
    subgraph rank0 [Rank 0]
        A0[Local A0]
    end
    subgraph rank1 [Rank 1]
        A1[Local A1]
    end
    subgraph symm [Symmetric Memory]
        Afull[Full A]
    end
    A0 -->|Put/MTE| Afull
    A1 -->|Put/MTE| Afull
    Afull --> MMAD[BlockMmad]
    B[B Matrix] --> MMAD
    MMAD --> C[Output C]
```

**Key components**:

| Component | Typical type |
|------|---------|
| Kernel | `DGemm::Kernel::AllGatherMatmul` |
| Compute Scheduler | `GemmBlockSwizzleAllGatherMesh` |
| Comm Scheduler | `BlockCommSwizzle` |
| Tile transfer | `CopyDirect::Put` + `CopyTransport::Mte` (the RDMA variant uses `Rdma`) |

**Reference sample**: [examples/allgather_matmul/](../../../examples/allgather_matmul/README_en.md)

The Remote Read variant reads A directly from remote GM through `allgather_matmul_with_remote_read.hpp`, reducing local copies; the RDMA variant uses the RDMA Write path through `allgather_matmul_with_rdma_write.hpp`.

---

## 3. MatMul + ReduceScatter / AllReduce

**Applicable operators**: `matmul_reduce_scatter`, `matmul_allreduce`, and so on, running on **Atlas A2 products, Atlas A3 products**. For the Ascend 950PR&950DT product variants (`ascend950_matmul_reduce_scatter`, `ascend950_mxfp8_matmul_reduce_scatter`), see section 6.

**Communication semantics**: Each rank independently computes local C, and then ReduceScatter or AllReduce reduces the results row-wise or globally to the target rank.

**Data flow**:

```mermaid
flowchart LR
    A[A Matrix] --> MMAD[BlockMmad]
    B[B Matrix] --> MMAD
    MMAD --> Clocal[Local C]
    Clocal -->|ReduceScatter/AllReduce| Cfinal[Output C]
```

**Key components**:

| Component | Typical type |
|------|---------|
| Kernel | `MatmulReduceScatter`, `MatmulAllReduce` |
| Compute Scheduler | `GemmBlockSwizzleReduceScatterMesh` and the like |
| Comm | Performs remote reduction on blocks of the C matrix |

**Reference samples**: [examples/matmul_reduce_scatter/](../../../examples/matmul_reduce_scatter/README_en.md), [examples/matmul_allreduce/](../../../examples/matmul_allreduce/README_en.md)

---

## 4. Quantized Fusion

**Applicable operators**: `allgather_matmul_dequant*`, `matmul_dequant_reduce_scatter_v2`, `dispatch_gmm_dequant_swiglu`, and so on, running on **Atlas A2 products, Atlas A3 products**.

**Implementation points**:

- Inputs are INT8 and are dequantized in the compute path by the dequant epilogue under `include/catccos/epilogue/block/`
- The Kernel stacks an epilogue block on top of the AllGather or ReduceScatter mode
- `AllGatherMatmulDequant` supports both padded and non-padded Device configurations (`*_padding_device.h`)

**Key components**:

| Component | Path |
|------|------|
| Dequant epilogue | `include/catccos/epilogue/block/` |
| Kernel | `allgather_matmul_dequant.hpp`, `matmul_dequant_reduce_scatter_v2.hpp` |

**Reference sample**: [examples/allgather_matmul_dequant_bias/](../../../examples/allgather_matmul_dequant_bias/README_en.md)

---

## 5. MoE / GroupedMatMul + AllToAllV

**Applicable operators**: `grouped_matmul_alltoallv*`, `alltoallv_*`, `dispatch_*`, `gmm_alltoallv_v2`, `dispatch_ffn_combine`, and so on, running on **Atlas A2 products, Atlas A3 products**.

**Communication semantics**: In MoE scenarios, tokens are routed by expert, tokens are exchanged across ranks through AllToAllV, and then grouped GEMM (GMM) is executed.

**Typical pipeline** (taking `dispatch_ffn_combine` as an example):

```mermaid
flowchart TD
    routing[MoE Init Routing] --> a2v[AllToAllV + GMM v2]
    a2v --> swiglu[SwiGLU Activation]
    swiglu --> v2a[GMM + AllToAllV v2]
    v2a --> unpermute[Token Unpermute]
```

**Key components**:

| Component | Typical type |
|------|---------|
| Kernel | `GroupedMatmulAllToAllV`, `AllToAllVGMMV2`, `GMMAllToAllVV2` |
| TLA variant | `grouped_matmul_alltoallv_tla.hpp` |
| Auxiliary operators | `examples/aux_ops/` (routing, unpermute, SwiGLU) |

**Reference samples**: [examples/dispatch_ffn_combine/](../../../examples/dispatch_ffn_combine/README_en.md), [examples/grouped_matmul_alltoallv/](../../../examples/grouped_matmul_alltoallv/README_en.md)

---

## 6. General Fusion for Ascend 950PR&950DT products

**Applicable operators**: samples prefixed with `ascend950_*` (excluding MX quantization and pure communication types), running on **Ascend 950PR&950DT products**.

**Implementation points**:

- Uses the `Catlass::Arch::Ascend950` architecture tag and dedicated dispatch policies
- Compilation requires enabling `CATCCOS_ENABLE_A5_BUILD`
- The communication pattern of AllToAll-type operators (`ascend950_alltoall_matmul`, `ascend950_matmul_alltoall`) is AllToAll rather than AllGather/ReduceScatter
- The TLA path is used for some ReduceScatter and GroupedMatMul variants

**Key kernels**:

| Kernel | Header file |
|--------|--------|
| `Ascend950AllGatherMatmul` | `ascend950_allgather_matmul.hpp` |
| `Ascend950AllToAllMatmul` | `ascend950_alltoall_matmul.hpp` |
| `Ascend950MatmulAllToAll` | `ascend950_matmul_alltoall.hpp` |

**Reference sample**: [examples/ascend950_allgather_matmul/](../../../examples/ascend950_allgather_matmul/README_en.md)

---

## 7. MX Quantization for Ascend 950PR&950DT products

**Applicable operators**: `ascend950_fp8_mx_*`, `ascend950_fp4_mx_*`, running on **Ascend 950PR&950DT products**.

**Implementation points**:

- Uses the MX format (FP8 E4M3 / FP4) as the A/B inputs, with E8M0 scales
- Kernels are based on `mx_allgather_matmul.hpp` or `grouped_matmul_alltoallv_mx.hpp`
- Outputs are usually FP16

**Reference sample**: [examples/ascend950_fp8_mx_allgather_matmul/](../../../examples/ascend950_fp8_mx_allgather_matmul/README_en.md)

---

## 8. Pure Communication / Quantized Communication

**Applicable operators**: `ascend950_quant_allgather`, `ascend950_quant_alltoall`, `ascend950_mx_quant_allgather`, running on **Ascend 950PR&950DT products**.

**Implementation points**:

- Located in the `Catccos::Comm::Kernel` namespace, **without BlockMmad**
- Inputs are BF16, and outputs are HiF8 or MX-FP8/FP4 quantized formats
- Only communication + quantization epilogue, without matrix multiplication

**Key kernels**:

| Kernel | Header file |
|--------|--------|
| `QuantAllGather` | `comm/kernel/quant_allgather.hpp` |
| `QuantAllToAll` | `comm/kernel/quant_alltoall.hpp` |
| `MxQuantAllGather` | `comm/kernel/mx_quant_allgather.hpp` |

**Reference sample**: [examples/ascend950_mx_quant_allgather/](../../../examples/ascend950_mx_quant_allgather/README_en.md)

---

## 9. Tiling Parameter Description

The Host side passes the problem size and communication tiling configuration to the Kernel through `CocTilingParams` (`utils/info.h`):

| Field | Meaning |
|------|------|
| `m`, `k`, `n` | GEMM problem size |
| `m0`, `k0`, `n0` | L1 tile sizes |
| `commTileM` | Row granularity of the communication tile |
| `commInterval` | Compute-communication overlap interval (communication is triggered once every certain number of compute tiles) |
| `commBlockM` | Row granularity of the communication block |
| `commDataSplit` | Communication data split policy |
| `commNpuSplit` | Communication split across NPUs |
| `rankSize` | Number of ranks participating in communication |
| `epSize`, `expertNum`, `topK` | MoE-related parameters |

`commInterval` and the CommSwizzle scheduling jointly determine the degree of compute-communication overlap. For algorithm details, see the [CommSwizzle algorithm documentation](../comm_swizzle/comm_swizzle_algorithm.md).

Default tile constants (`info.h`): `M0=128`, `N0=256`, `K0=256`, `WORKSPACE_STAGES=2`, `UB_STAGES=2`.

---

## 10. Developing a New Operator

1. Add the Kernel template in `include/catccos/dgemm/kernel/` or `comm/kernel/`
2. Create the host/device/main files in `examples/<new_op>/`, referring to [quickstart.md](../quickstart.md)
3. Register it in the `foreach(EXAMPLE ...)` of `examples/CMakeLists.txt`
4. Register the operator name with `REGISTER_OPERATOR` in `*_host.h`

For detailed steps, see [Quick Start](../quickstart.md).
