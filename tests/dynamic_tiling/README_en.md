# Dynamic Tiling Test Introduction

## 1. Function Description
Supports accuracy tests and batch performance tests in multi-card scenarios. The tiling parameter construction interface required by batch tests is implemented in the include folder. Operators in examples support the tests after adding the corresponding DeviceDGemm invocation functions in the impl folder.

## 2. Process Overview

![dynamic_tiling](../../docs/en/images/dynamic_tiling.drawio.svg)

# Usage

## 1. Build the Project

Enter the test directory and run the build script. By default, operators for Atlas A2 products are built (build target: `dav-c220`); `-soc_type Ascend950` additionally builds operators for Ascend 950PR&950DT products (a5agmm / a5mmrs).

> Description: `tests/dynamic_tiling` and the operators in `examples/` are configured independently. Building an example does not load this test directory; the `tests/dynamic_tiling:` related logs appear only when `scripts/build.sh` in this directory is run.

```bash
cd tests/dynamic_tiling

# By default, only operators for Atlas A2 products are built (dav-c220, such as agmm / mmrs / mmar)
bash scripts/build.sh

# On top of the Atlas A2 product build, additionally build operators for Ascend 950PR&950DT products (a5agmm / a5mmrs)
bash scripts/build.sh -soc_type Ascend950
```

## 2. Run the Dynamic-Tiling Sample Program

Run the run script in the test directory:

```bash
bash scripts/run.sh <kernel_name> <data_type> [test_start_line] [test_collect_rows] <device_list>
```

### Parameter Description

| Parameter | Description | Value examples |
|------|------|---------|
| `kernel_name` | Abbreviation of the compute-communication fusion operator, defined in tests/dynamic_tiling/include/launch_map.h | `mmar`: MATMUL_ALLREDUCE<br>`agmm`: ALLGATHER_MATMUL<br>`mmrs`: MATMUL_REDUCE_SCATTER |
| `data_type` | Data type | `1`: FP16<br>`27`: BF16 |
| `test_start_line` (optional) | Starting row index of the test (the row number in `test_shapes.csv`, starting from 0)<br>Must be specified together with `test_collect_rows`, used for performance tests | `0`, `10`, `...` |
| `test_collect_rows` (optional) | Number of test cases for each performance data collection | `5`, `10`, `...` |
| `device_list` | Comma-separated list of device (NPU) IDs used for running | `0,1`, `4,5,6,7` |

> **Note**:
> - `rankSize` is determined automatically by the number of devices in `device_list`
> - By default, the accuracy test executes all shapes defined in test_shapes.csv sequentially
> - The performance test requires the test_start_line and test_collect_rows parameters: starting from the test_start_line-th shape, test_collect_rows test cases are collected each time, continuing until the end of the file

### Examples

- **Accuracy test example**:
  Use NPU 0 and 1 to run the **MatMul-AllReduce** accuracy test with data type FP16, `rankSize = 2`:
  ```bash
  bash scripts/run.sh "mmar" 1 0,1
  ```

- **Performance test example**:
  Use NPU 4, 5, 6, and 7 to run the **AllGather-MatMul** performance test with data type BF16, starting from row 0 of `test_shapes.csv`, collecting `msprof` performance data every 10 shapes, `rankSize = 4`:
  ```bash
  bash scripts/run.sh "agmm" 27 0 10 4,5,6,7
  ```

- **Operator examples for Ascend 950PR&950DT products** (FP16, `libkernel_fp16_ascend950.so`):
  ```bash
  bash scripts/run.sh "a5agmm" 1 0,1          # AllGather-MatMul accuracy
  bash scripts/run.sh "a5mmrs" 1 0,1         # MatMul-ReduceScatter accuracy
  bash scripts/run.sh "a5mxfp8mmata" 1 0,1    # MxFP8-MatMul-AllToAll accuracy
  bash scripts/run.sh "a5mxfp8atammsplitkurma" 1 0,1   # MxFP8 split-K AllToAll-MatMul(URMA) accuracy
  bash scripts/run.sh "a5mmrs" 1 0 10 0,1   # MatMul-ReduceScatter performance (LUT)
  ```

## 3. Configure the Compute Scale

Matrix computation parameters (including `M`, `K`, `N`, `Transpose A`, `Transpose B`) are defined in the configuration file:

```
scripts/test_shapes.csv
```

Modify this file according to test requirements, adding or adjusting the input dimensions and attributes of test cases.

---

**Tips**:
- Ensure the device IDs are correct and available.
- It is recommended that you clear unrelated processes before performance tests to ensure data accuracy.
- Performance data is output to the `output/` directory by default.

---

# Guide for Adding a New Operator

This section uses `MatmulAllReduce` as an example to describe in detail how to add a compute-communication fusion operator and integrate it into the batch test framework.

## 1. Mapping Between Operator Abbreviations and Operator Enums

| Operator abbreviation | Operator type |
|--------|------|
| mmar | MATMUL_ALLREDUCE |
| agmm | ALLGATHER_MATMUL |
| mmrs | MATMUL_REDUCE_SCATTER |
| agmmwg | ALLGATHER_MATMUL_WITH_GATHER_RESULT |
| gmmata | GROUPED_MATMUL_ALLTOALLV |
| atavgmm | ALLTOALLV_GROUPED_MATMUL |
| agmmrdma | ALLGATHER_MATMUL_RDMA |
| agmmrr | ALLGATHER_MATMUL_REMOTE_READ |
| a5agmm | ASCEND950_ALLGATHER_MATMUL |
| a5mmrs | ASCEND950_MATMUL_REDUCE_SCATTER |
| a5mxfp8mmata | ASCEND950_MXFP8_MATMUL_ALLTOALL |
| a5mxfp8atammsplitkurma | ASCEND950_MXFP8_ALLTOALL_MATMUL_SPLIT_K_URMA |
| atavgmmv2 | ALLTOALLV_GMM_V2 |
| agmmdq | ALLGATHER_MATMUL_DEQUANT |
| agmmdqbs | ALLGATHER_MATMUL_DEQUANT_BIAS |

## 2. Related Directory Structure

```plaintext
catccos/
├── include/catccos/
│   ├── comm/                   # Communication components
│   │   ├── block/              # Block-layer data transfer policies
│   │   ├── tile/               # Tile-layer data transfer modes
│   │   └── comm_dispatch_policy.hpp
│   ├── detail/                 # Data transfer mode enums
│   └── dgemm/
│       ├── block/              # Block-layer matrix multiplication swizzle
│       ├── device/             # DeviceDGemm device-layer wrapper
│       │   └── device_dgemm.hpp  # Provides the Initialize(args)+Run(stream) interfaces
│       └── kernel/             # Operator kernel files ★Add new operators here★
│           ├── matmul_allreduce.hpp
│           ├── allgather_matmul.hpp
│           └── ...
├── examples/
│   └── matmul_allreduce/       # One directory per operator
│       ├── matmul_allreduce_device.h   # Config template + DeviceDGemm type definitions
│       ├── matmul_allreduce_host.h     # Host-side interfaces (memory allocation / result writing / operator registration)
│       └── main.cpp                    # Single-operator execution case
└── tests/dynamic_tiling/      # Batch performance test framework
    ├── impl/                   # Launch functions of each operator ★Add new operators here★
    │   ├── kernel_fp16.cpp
    │   └── kernel_bf16.cpp
    ├── include/
    │   ├── launch_map.h        # REGISTER_KERNEL_FUNC registration macro
    │   └── operator_host.h     # Aggregates the host header files of all operators
    ├── scripts/
    ├── tiling/
    └── main.cpp
```

## 3. Procedure for Adding a New Operator (Taking matmul_allreduce as an Example)

### Step 1: Add the Kernel-Layer Implementation of the Operator

Create `matmul_allreduce.hpp` under `include/catccos/dgemm/kernel/`.

**Key requirements**:

- **Params struct** — Stores all parameters required for kernel execution (including nested structs such as layouts and communication parameters). The constructor must be marked `CATLASS_HOST_DEVICE` so that it can be constructed on the Host side.

- **Arguments struct** — Flat user-side parameter interface, containing only basic types such as raw pointers, shapes, and communication parameters, without layouts or nested BlockCommParams:

```cpp
struct Arguments {
    GemmCoord problemShape;
    uint32_t rankIdx;
    uint32_t rankSize;
    uint32_t commInterval;
    GM_ADDR ptrA;
    GM_ADDR ptrB;
    GM_ADDR ptrD;
    GM_ADDR ptrSymmetric;
    MatrixCoord commCoreSplit;
    MatrixCoord commBlockShape;
    MatrixCoord commTileShape;
};
```

- **ToUnderlyingArguments static method** — Converts Arguments into Params. Here, constructs layouts based on shapes and nested structs such as BlockCommParams from commTileShape:

```cpp
static Params ToUnderlyingArguments(Arguments const &args)
{
    // Construct layouts based on problemShape
    LayoutA layoutA{args.problemShape.m(), args.problemShape.k()};
    LayoutB layoutB{args.problemShape.k(), args.problemShape.n()};
    LayoutD layoutD{args.problemShape.m(), args.problemShape.n()};

    // Construct nested communication parameters from the flat MatrixCoord
    typename BlockReduceScatter::TileRemoteCopy::Params tileParams{args.commTileShape};
    ReduceScatterParams reduceScatterParams{args.commBlockShape, tileParams};
    AllGatherParams allGatherParams{args.commBlockShape, tileParams};
    CommSchedulerParams commSchedulerParams{args.commCoreSplit};

    return Params(
        args.problemShape,
        args.rankIdx, args.rankSize,
        args.commInterval,
        args.ptrA, layoutA,
        args.ptrB, layoutB,
        args.ptrD, layoutD,
        args.ptrSymmetric,
        reduceScatterParams,
        allGatherParams,
        commSchedulerParams
    );
}
```

### Step 2: Add the examples Sample

1. Create the `matmul_allreduce/` folder under `examples/`.
2. Add the EXAMPLES entry of matmul_allreduce in `examples/CMakeLists.txt`.

### Step 3: Add the Operator Host Component

Create `matmul_allreduce_host.h` under `matmul_allreduce/`:
- Implement a subclass of `OperatorBase`, registered through the `REGISTER_OPERATOR("MatmulAllReduce", MatmulAllReduceOperator)` macro.
- Implement virtual functions such as `AllocateDeviceSpace` (allocates A/B/C device memory and reads in golden data), `WriteResultFile` (writes out results), and `GetWorkspaceSize`.

Add the following in `tests/dynamic_tiling/include/operator_host.h`:
```cpp
#include "matmul_allreduce/matmul_allreduce_host.h"
```

### Step 4: Add the Operator Device Component (Config Template + DeviceDGemm)

Create `matmul_allreduce_device.h` under `matmul_allreduce/`, defining the Config template struct.

**Config template structure**: Wraps component types such as BlockMmad and BlockComm as type aliases, and finally exports the `Kernel` and `Device` types:

```cpp
template <
    class ElementA, class LayoutA,
    class ElementB, class LayoutB,
    class ElementD, class LayoutD,
    uint32_t M0_, uint32_t N0_, uint32_t K0_
>
struct MatmulAllReduceConfig {
    using ArchTag = Catlass::Arch::AtlasA2;

    // 1. Define the compute policy
    using MmadDispatchPolicy = Catlass::Gemm::MmadAtlasA2Pingpong<true>;
    using L1TileShape = Catlass::GemmShape<M0_, N0_, K0_>;
    using L0TileShape = Catlass::GemmShape<M0_, N0_, 64>;

    // 2. Define data types
    using AType = Catlass::Gemm::GemmType<ElementA, LayoutA>;
    using BType = Catlass::Gemm::GemmType<ElementB, LayoutB>;
    using DType = Catlass::Gemm::GemmType<ElementD, LayoutD>;

    // 3. Define the compute Block
    using BlockMmad = Catlass::Gemm::Block::BlockMmad<
        MmadDispatchPolicy, L1TileShape, L0TileShape, AType, BType, DType>;

    // 4. Define communication Blocks
    using TileRemoteCopy = Comm::Tile::TileRemoteCopy<...>;
    using BlockReduceScatter = Comm::Block::CommBlock<...>;
    using BlockAllGather = Comm::Block::CommBlock<...>;

    // 5. Assemble the Kernel
    using Kernel = DGemm::Kernel::MatmulAllReduce<
        BlockMmad, BlockReduceScatter, BlockAllGather,
        BlockMmadScheduler, BlockScheduler, WORKSPACE_STAGES>;

    // 6. Export DeviceDGemm
    using Device = Catccos::DGemm::Device::DeviceDGemm<Kernel>;
};
```

**Define M0 aliases** so that the host side can select different instantiations according to the tiling parameters:

```cpp
template <class EA, class LA, class EB, class LB, class ED, class LD>
using MatmulAllReduceConfig_M0_128 = MatmulAllReduceConfig<EA, LA, EB, LB, ED, LD, 128, 256, 256>;

template <class EA, class LA, class EB, class LB, class ED, class LD>
using MatmulAllReduceConfig_M0_256 = MatmulAllReduceConfig<EA, LA, EB, LB, ED, LD, 256, 128, 256>;
```

### Step 5: Update the main.cpp of the Example

Invoke the operator with the `Initialize` + `Run` APIs of DeviceDGemm:

```cpp
#include "matmul_allreduce_device.h"

using Config = MatmulAllReduceConfig_M0_128<ElementA, LayoutA, ElementB, LayoutB, ElementD, LayoutD>;
using DeviceOp = Config::Device;

// ... Initialize ACL, shmem, and KernelParams ...

DeviceOp::Arguments args{
    problemShape,
    static_cast<uint32_t>(rankId), static_cast<uint32_t>(rankSize),
    cocTiling.commInterval,
    kernelParams.ptrA, kernelParams.ptrB, kernelParams.ptrC, gmSymmetric,
    commCoreSplit, commBlockShape, commTileShape
};

DeviceOp deviceOp;
deviceOp.Initialize(args);        // Constructs Params on the Host side
deviceOp.Run(stream, BLOCK_NUM, fftsAddr);  // Launches the kernel
```

### Step 6: Add dynamic_tiling Test Support

In `tests/dynamic_tiling/impl/kernel_fp16.cpp` (and `kernel_bf16.cpp`):

**6.1** Add the header file reference:
```cpp
#include "matmul_allreduce/matmul_allreduce_device.h"
```

**6.2** Implement the template launch function. It receives the Config of different M0 values through the template parameter `ConfigAlias`, constructs `DeviceOp::Arguments` internally, and calls Initialize + Run:

```cpp
template <template <class, class, class, class, class, class> class ConfigAlias>
static void LaunchMatmulAllReduceWithConfig(
    void *stream, uint64_t fftsAddr,
    KernelParams& kernelParams,
    uint8_t *symmetricPtr, CocTilingParams& cocTiling,
    uint32_t transA, uint32_t transB)
{
    auto launch = [&](auto &&deviceOp) {
        using DeviceOp = std::decay_t<decltype(deviceOp)>;
        Catlass::GemmCoord problemShape{cocTiling.m, cocTiling.n, cocTiling.k};
        Catlass::MatrixCoord commCoreSplit{cocTiling.commDataSplit, cocTiling.commNpuSplit};
        Catlass::MatrixCoord commBlockShape{cocTiling.commBlockM, cocTiling.n0};
        Catlass::MatrixCoord commTileShape{cocTiling.commTileM / 2, cocTiling.n0};
        typename DeviceOp::Arguments args{
            problemShape,
            static_cast<uint32_t>(shmem_my_pe()), static_cast<uint32_t>(shmem_n_pes()),
            cocTiling.commInterval,
            kernelParams.ptrA, kernelParams.ptrB, kernelParams.ptrC, symmetricPtr,
            commCoreSplit, commBlockShape, commTileShape
        };
        DeviceOp op;
        op.Initialize(args);
        op.Run((aclrtStream)stream, BLOCK_NUM, fftsAddr);
    };
    // Select different Layout combinations based on transA/transB
    if (!transA && !transB) {
        launch(typename ConfigAlias<ElementA, LayoutA0, ElementB, LayoutB0, ElementC, LayoutC>::Device{});
    } else if (!transA && transB) {
        launch(typename ConfigAlias<ElementA, LayoutA0, ElementB, LayoutB1, ElementC, LayoutC>::Device{});
    } else if (transA && !transB) {
        launch(typename ConfigAlias<ElementA, LayoutA1, ElementB, LayoutB0, ElementC, LayoutC>::Device{});
    } else {
        launch(typename ConfigAlias<ElementA, LayoutA1, ElementB, LayoutB1, ElementC, LayoutC>::Device{});
    }
}
```

**6.3** Implement the public dispatch function. Select the Config of M0_128 or M0_256 according to the value of `cocTiling.m0`:

```cpp
void LaunchMatmulAllReduceFP16(
    void *stream, uint64_t fftsAddr,
    KernelParams& kernelParams,
    uint8_t *workSpace,
    uint8_t *symmetricPtr, CocTilingParams& cocTiling,
    uint32_t transA, uint32_t transB)
{
    (void)workSpace;
    if (cocTiling.m0 == 128) {
        LaunchMatmulAllReduceWithConfig<MatmulAllReduceConfig_M0_128>(
            stream, fftsAddr, kernelParams, symmetricPtr, cocTiling, transA, transB);
    } else {
        LaunchMatmulAllReduceWithConfig<MatmulAllReduceConfig_M0_256>(
            stream, fftsAddr, kernelParams, symmetricPtr, cocTiling, transA, transB);
    }
}
```

> Note: The BF16 version is implemented in `kernel_bf16.cpp`, replacing `ElementA/B/C` with `bfloat16_t` and changing the function name suffix to `BF16`.

**6.4** Register the operator in `tests/dynamic_tiling/include/launch_map.h`:

```cpp
// FP16
REGISTER_KERNEL_FUNC(MatmulAllReduce, MATMUL_ALLREDUCE, FP16);
// BF16
REGISTER_KERNEL_FUNC(MatmulAllReduce, MATMUL_ALLREDUCE, BF16);
```

After expansion, the `REGISTER_KERNEL_FUNC` macro declares the function `LaunchMatmulAllReduceFP16` and registers it automatically into `KernelDispatcher`. At runtime, the corresponding launch function is queried through the `(CocCommType, CocDataType)` pair.

### Step 7: Add Operator Type Information in info.h

Complete the following three modifications in `utils/info.h`:

**7.1** Add the operator type in the `CocCommType` enum:
```cpp
enum CocCommType {
    MATMUL_ALLREDUCE = 0,
    ALLGATHER_MATMUL,
    // ... Existing types ...
    MY_NEW_OPERATOR,    // <-- Newly added
    TYPE_NUM,
    UNKNOWN
};
```

**7.2** Add the operator abbreviation mapping in `CommTypeMap` (used for command-line parameter parsing):
```cpp
const std::map<std::string, CocCommType> CommTypeMap = {
    {"mmar", CocCommType::MATMUL_ALLREDUCE},
    // ... Existing mappings ...
    {"myop", CocCommType::MY_NEW_OPERATOR},    // <-- Newly added
};
```

**7.3** Add the operator name mapping in `CommTypeOpNameMap` (used to query the host component registration interface):
```cpp
const std::map<CocCommType, std::string> CommTypeOpNameMap = {
    { MATMUL_ALLREDUCE, "MatmulAllReduce" },
    // ... Existing mappings ...
    { MY_NEW_OPERATOR, "MyNewOperator" },    // <-- Newly added; must be consistent with the name in REGISTER_OPERATOR in host.h
};
```

---

## 4. Core Architecture Description

**DeviceDGemm** is the unified wrapper of the device layer, located in `include/catccos/dgemm/device/device_dgemm.hpp`, providing two core interfaces:
- `Initialize(Arguments)` — Calls `Kernel::ToUnderlyingArguments(args)` on the Host side to convert user parameters into Kernel::Params
- `Run(stream, blockNum, fftsAddr)` — Launches the kernel for execution
