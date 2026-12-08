# CATCCOS Documentation

CATCCOS (**CA**NN **T**emplates for **C**ompute-**C**ommunication **O**verlap **S**ubroutines) is the Ascend compute-communication fusion operator template library. Based on the CATLASS layered architecture, it extends multi-card communication capabilities and provides fusion operator templates with fine-grained parallelism between computation and collective communication, as well as runnable samples.

## Quick Navigation

| Document | Description |
|------|------|
| [Quick Start](en/quickstart.md) | Complete walkthrough for developing fusion operators from scratch |
| [API Reference](en/api/api.md) | Layered Kernel / Block / Tile / Basic APIs, Host/Device interfaces |
| [Operator Overview](en/operators.md) | List of all currently supported fusion operators |
| [Implementation Patterns](en/operators/implementation_patterns.md) | General implementation descriptions classified by communication/compute pattern |
| [CommSwizzle Algorithm](en/comm_swizzle/comm_swizzle_algorithm.md) | Communication scheduling and compute-communication overlap strategies |
| [Pre-commit Guide](en/pre-commit-guide.md) | Code check and commit conventions |

## Layered Template Architecture

CATCCOS is divided into four layers in the CATLASS style, composed top-down:

| Layer | Namespace / Path | Responsibility |
|------|----------------|------|
| **Kernel** | `Catccos::DGemm::Kernel::*`, `Catccos::Comm::Kernel::*` | Complete fusion operators, orchestrating compute and communication pipelines |
| **Block** | `Catccos::DGemm::Block::*`, `Catccos::Comm::Block::*` | Per-core MMAD or communication block logic and scheduling |
| **Tile** | `Catccos::Comm::Tile::*` | Remote data transfer (Put/Get, MTE/RDMA) |
| **Basic** | `AscendC::*`, ACLSHMEM | Hardware instructions and symmetric memory primitives |

Header file directory:

```text
include/catccos/
├── catccos.hpp           # Core utilities (CommSwizzle, coordinate helpers)
├── dgemm/                # Distributed GEMM fusion
│   ├── kernel/           # Fusion Kernel templates
│   ├── block/            # Compute scheduling and swizzle
│   └── device/           # DeviceDGemm host-side launcher
├── comm/                 # Remote memory and collective communication
│   ├── block/
│   ├── tile/
│   └── kernel/           # Pure communication Kernels
├── epilogue/             # Quantization/dequantization epilogue
└── detail/               # Enums such as CopyDirect and CopyTransport
```

The layered architecture diagram is in `docs/en/images/api_level.drawio.svg` in the root-directory [README](../README_en.md).

## Hardware Platforms

| Platform | Description |
|---------|------|
| **Atlas A2 products, Atlas A3 products** | Operators labeled with these two product series support both Atlas A2 products and Atlas A3 products |
| **Ascend 950PR&950DT products** | Operators labeled "Ascend 950PR&950DT products" support only this product series, and their sample directories are prefixed with `ascend950_*` |

For the mapping between operators and platforms, see [Operator Overview](en/operators.md).

## Development Path

The current documentation focuses on **direct C++ calling (examples)**: each operator sample provides `*_host.h`, `*_device.h`, `main.cpp`, and `scripts/build.sh` / `run.sh`, and can be compiled, run, and verified directly.

Typical workflow:

1. Read [Operator Overview](en/operators.md) and select the target operator category
2. Refer to the sample code registered in [examples/CMakeLists.txt](../examples/CMakeLists.txt)
3. Read [API Reference](en/api/api.md) and [Implementation Patterns](en/operators/implementation_patterns.md) to understand how the layers are assembled
4. Follow [Quick Start](en/quickstart.md) to develop a new operator or customize an existing template

## Related Directories

| Directory | Description |
|------|------|
| [examples/](../examples/CMakeLists.txt) | 48 C++ operator sample entries (including conditionally built RDMA and independently built HCCL variants) and 1 conditionally built PyTorch binding. For details, see [Operator Overview](en/operators.md) |
| [include/catccos/](../include/catccos/catccos.hpp) | Template header files (header-only library) |
| [utils/](../utils/info.h) | Shared host code (operator registration, SHMEM initialization, and so on) |
| [tools/](../tools/README_en.md) | AscendTimer performance profiling tool |
