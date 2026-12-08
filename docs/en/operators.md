# CATCCOS Operator Overview

This document lists the C++ operator samples currently provided by CATCCOS, classified into 6 categories by communication/compute pattern, with the PyTorch binding listed separately. Kernel templates are located in `include/catccos/`, and samples are located in `examples/`.

> **Description**
>
> - `aux_ops/` (MoE routing, token unpermute, and so on) are internal components of composite operators and are not listed separately in the following table. For details, see [Implementation Patterns - MoE](operators/implementation_patterns.md#5-moe--groupedmatmul--alltoallv).
> - Samples marked with * have no independent README for now; the sample column links to the directory. For implementation details, see [Implementation Patterns documentation](operators/implementation_patterns.md).
> - `allgather_matmul_rdma` is built only when the `RDMA_TRANSPORT` option is enabled at compile time.
> - HCCL variants of optional backends use the build scripts in their own directories; SHMEM variants are registered by the top-level CMake, and the variants for Ascend 950PR&950DT products are built only on the corresponding architecture. The PyTorch binding requires `CATCCOS_TORCH_EXTENSION`.
> - **Hardware platform**: Operators labeled "Atlas A2 products, Atlas A3 products" support both product series; operators labeled "Ascend 950PR&950DT products" support only that product series. Sample directories keep the `ascend950_*` prefix.

---

## 1. MatMul + Collective Communication

Fusion operators of matrix multiplication with collective communication such as AllGather, ReduceScatter, and AllReduce, for Atlas A2 products and Atlas A3 products.

| Operator name | Registry name | Communication pattern | Data type | Hardware platform | Kernel header file | Sample |
|---------|-------------|---------|---------|---------|--------------|------|
| MatMul + AllReduce | `MatmulAllReduce` | AllReduce | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/matmul_allreduce.hpp` | [matmul_allreduce](../../examples/matmul_allreduce/README_en.md) |
| AllGather + MatMul | `AllGatherMatmul` | AllGather | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/allgather_matmul.hpp` | [allgather_matmul](../../examples/allgather_matmul/README_en.md) |
| MatMul + ReduceScatter | `MatmulReduceScatter` | ReduceScatter | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/matmul_reduce_scatter.hpp` | [matmul_reduce_scatter](../../examples/matmul_reduce_scatter/README_en.md) |
| AllGather + MatMul (outputs the Gather result) | `AllGatherMatmulWithGatherResult` | AllGather | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/allgather_matmul_with_gather_result.hpp` | [allgather_matmul_with_gather_result](../../examples/allgather_matmul_with_gather_result/README_en.md) |
| AllGather + MatMul (Remote Read) | `AllGatherMatmulRemoteRead` | AllGather (Remote Read) | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/allgather_matmul_with_remote_read.hpp` | [allgather_matmul_remote_read](../../examples/allgather_matmul_remote_read/README_en.md) |
| AllGather + MatMul (RDMA Write) | `AllGatherMatmulRdma` | AllGather (RDMA) | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/allgather_matmul_with_rdma_write.hpp` | [allgather_matmul_rdma](../../examples/allgather_matmul_rdma/README_en.md) |
| AllGather + MatMul (shallow fusion) | `AllGatherMatmulShallowFusion` | AllGather | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/allgather_matmul_shallow_fusion.hpp` | [allgather_matmul_shallow_fusion](../../examples/allgather_matmul_shallow_fusion/main.cpp) |
| MatMul + AllReduce (shallow fusion) | `MatmulAllReduceShallowFusion` | AllReduce | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/matmul_allreduce_shallow_fusion.hpp` | [matmul_allreduce_shallow_fusion](../../examples/matmul_allreduce_shallow_fusion/main.cpp) |
| MatMul + ReduceScatter (shallow fusion) | `MatmulReduceScatterShallowFusion` | ReduceScatter | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/matmul_reduce_scatter_shallow_fusion.hpp` | [matmul_reduce_scatter_shallow_fusion](../../examples/matmul_reduce_scatter_shallow_fusion/main.cpp) |
| AllGather + MatMul (SHMEM backend) | `AllGatherMatmul` | AllGather | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp` | [allgather_matmul_shmem](../../examples/allgather_matmul_optional_backend/allgather_matmul_shmem/main.cpp) |
| AllGather + MatMul (HCCL backend) | `AllGatherMatmulHccl` | AllGather | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/allgather_matmul_with_local_optional_backend.hpp` | [allgather_matmul_hccl](../../examples/allgather_matmul_optional_backend/allgather_matmul_hccl/main.cpp) |

---

## 2. Quantized AllGather-MatMul / MatMul-ReduceScatter

Adds INT8 quantized inputs and a dequantization epilogue on top of the MatMul fusion.

| Operator name | Registry name | Communication pattern | Data type | Hardware platform | Kernel header file | Sample |
|---------|-------------|---------|---------|---------|--------------|------|
| AllGather + MatMul + Dequant | `AllGatherMatmulDequant` | AllGather | INT8 → FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/allgather_matmul_dequant.hpp` | [allgather_matmul_dequant](../../examples/allgather_matmul_dequant/main.cpp)* |
| AllGather + MatMul + Dequant + Bias | `AllGatherMatmulDequantBias` | AllGather | INT8 → FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/allgather_matmul_dequant_bias.hpp` | [allgather_matmul_dequant_bias](../../examples/allgather_matmul_dequant_bias/README_en.md) |
| MatMul + Dequant + ReduceScatter Write | `MatmulDequantReduceScatterWrite` | ReduceScatter | INT8 → FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/matmul_dequant_reduce_scatter_write.hpp` | [matmul_dequant_reduce_scatter_write](../../examples/matmul_dequant_reduce_scatter_write/main.cpp)* |
| AllGather + MatMul (W4A4) | `AllGatherMatmulW4A4` | AllGather | W4A4 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/allgather_matmul_w4a4.hpp` | [allgather_matmul_w4a4](../../examples/allgather_matmul_w4a4/main.cpp) |

---

## 3. MoE / GroupedMatMul + AllToAllV

Grouped matrix multiplication fused with AllToAllV for MoE scenarios, supporting token routing, SwiGLU activation, and the complete FFN dispatch/combine pipeline.

| Operator name | Registry name | Communication pattern | Data type | Hardware platform | Kernel header file | Sample |
|---------|-------------|---------|---------|---------|--------------|------|
| GroupedMatMul + AllToAllV | `GroupedMatmulAllToAllV` | AllToAllV | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/grouped_matmul_alltoallv.hpp` | [grouped_matmul_alltoallv](../../examples/grouped_matmul_alltoallv/README_en.md) |
| GroupedMatMul + AllToAllV (TLA) | `GroupedMatmulAllToAllVTla` | AllToAllV | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/grouped_matmul_alltoallv_tla.hpp` | [grouped_matmul_alltoallv_tla](../../examples/grouped_matmul_alltoallv_tla/README_en.md) |
| AllToAllV + GroupedMatMul | `AllToAllVGroupedMatmul` | AllToAllV | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/alltoallv_grouped_matmul.hpp` | [alltoallv_grouped_matmul](../../examples/alltoallv_grouped_matmul/README_en.md) |
| AllToAllV + GMM v2 | `AllToAllVGMMV2` | AllToAllV | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/alltoallv_gmm_v2.hpp` | [alltoallv_gmm_v2](../../examples/alltoallv_gmm_v2/README_en.md) |
| MoE Dispatch GMM | `AllToAllVGMMV2` | AllToAllV | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/alltoallv_gmm_v2.hpp` | [dispatch_gmm](../../examples/dispatch_gmm/main.cpp)* |
| MoE Dispatch GMM + SwiGLU | `AllToAllVGMMV2` | AllToAllV | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/alltoallv_gmm_v2.hpp` | [dispatch_gmm_swiglu](../../examples/dispatch_gmm_swiglu/main.cpp)* |
| MoE Dispatch GMM + Dequant + SwiGLU | `DispatchGmmDequantSwiglu` | AllToAllV | INT8 → FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/alltoallv_gmm_dequant_v2.hpp` | [dispatch_gmm_dequant_swiglu](../../examples/dispatch_gmm_dequant_swiglu/main.cpp)* |
| GMM + AllToAllV v2 | `GMMAllToAllVV2` | AllToAllV | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/gmm_alltoallv_v2.hpp` | [gmm_alltoallv_v2](../../examples/gmm_alltoallv_v2/README_en.md) |
| MoE FFN Dispatch + Combine | `DispatchFFNCombine` | AllToAllV | FP16 | Atlas A2 products, Atlas A3 products | `alltoallv_gmm_v2.hpp` + `gmm_alltoallv_v2.hpp` | [dispatch_ffn_combine](../../examples/dispatch_ffn_combine/README_en.md) |
| GroupedMatMul + AllToAllV (Small M) | `GroupedMatmulAlltoAllvSmallM` | AllToAllV | FP16 | Atlas A2 products, Atlas A3 products | `dgemm/kernel/grouped_matmul_alltoallv_small_m.hpp` | [grouped_matmul_alltoallv_small_m](../../examples/grouped_matmul_alltoallv_small_m/main.cpp) |

> `AllToAllVGMMV2` is shared as the Registry name by the three samples `alltoallv_gmm_v2`, `dispatch_gmm`, and `dispatch_gmm_swiglu`, but their Device implementations differ (whether SwiGLU is included, and so on).

---

## 4. General Fusion for Ascend 950PR&950DT products

MatMul fused with collective communication for Ascend 950PR&950DT products. The `CATCCOS_ENABLE_A5_BUILD` build option must be enabled.

| Operator name | Registry name | Communication pattern | Data type | Hardware platform | Kernel header file | Sample |
|---------|-------------|---------|---------|---------|--------------|------|
| AllGather + MatMul | `Ascend950AllGatherMatmul` | AllGather | FP16 | Ascend 950PR&950DT products | `dgemm/kernel/ascend950_allgather_matmul.hpp` | [ascend950_allgather_matmul](../../examples/ascend950_allgather_matmul/README_en.md) |
| MatMul + ReduceScatter | `Ascend950MatmulReduceScatter` | ReduceScatter | FP16 | Ascend 950PR&950DT products | `dgemm/kernel/matmul_reduce_scatter_tla.hpp` | [ascend950_matmul_reduce_scatter](../../examples/ascend950_matmul_reduce_scatter/README_en.md) |
| AllToAll + MatMul | `Ascend950AllToAllMatmul` | AllToAll | FP16 | Ascend 950PR&950DT products | `dgemm/kernel/ascend950_alltoall_matmul.hpp` | [ascend950_alltoall_matmul](../../examples/ascend950_alltoall_matmul/README_en.md) |
| MatMul + AllToAll | `Ascend950MatmulAllToAll` | AllToAll | FP16 | Ascend 950PR&950DT products | `dgemm/kernel/ascend950_matmul_alltoall.hpp` | [ascend950_matmul_alltoall](../../examples/ascend950_matmul_alltoall/README_en.md) |
| GroupedMatMul + AllToAllV | `Ascend950GroupedMatmulAllToAllV` | AllToAllV | FP16 | Ascend 950PR&950DT products | `dgemm/kernel/grouped_matmul_alltoallv_tla.hpp` | [ascend950_grouped_matmul_alltoallv](../../examples/ascend950_grouped_matmul_alltoallv/README_en.md) |
| MX-FP8 MatMul + ReduceScatter | `Ascend950MxFp8MatmulReduceScatter` | ReduceScatter | MX-FP8 | Ascend 950PR&950DT products | `dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp` | [ascend950_mxfp8_matmul_reduce_scatter](../../examples/ascend950_mxfp8_matmul_reduce_scatter/README_en.md) |
| AllToAllV + GroupedMatMul | `Ascend950AllToAllVGroupedMatmul` | AllToAllV | FP16 | Ascend 950PR&950DT products | `dgemm/kernel/ascend950_alltoallv_grouped_matmul.hpp` | [ascend950_alltoallv_grouped_matmul](../../examples/ascend950_alltoallv_grouped_matmul/main.cpp) |
| AllGather + MatMul (UDMA) | `Ascend950AllGatherMatmulUdma` | AllGather | FP16 | Ascend 950PR&950DT products | `dgemm/kernel/ascend950_allgather_matmul_with_udma.hpp` | [ascend950_allgather_matmul_udma](../../examples/ascend950_allgather_matmul_udma/main.cpp) |
| MoE FFN Dispatch + Combine | `Ascend950DispatchFFNCombine` | AllToAllV | BF16 / MX-FP8 | Ascend 950PR&950DT products | `dgemm/kernel/ascend950_alltoall_gmm.hpp` + `ascend950_gmm_alltoall.hpp` | [ascend950_dispatch_ffn_combine](../../examples/ascend950_dispatch_ffn_combine/main.cpp) |
| AllGather + MatMul (SHMEM backend) | `Ascend950AllGatherMatmulShmem` | AllGather | FP16 | Ascend 950PR&950DT products | `dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp` | [ascend950_allgather_matmul_shmem](../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem/main.cpp) |
| AllGather + MatMul (HCCL backend) | `AllGatherMatmulHccl` | AllGather | FP16 | Ascend 950PR&950DT products | `dgemm/kernel/ascend950_allgather_matmul_with_local_optional_backend.hpp` | [ascend950_allgather_matmul_hccl](../../examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl/main.cpp) |

---

## 5. MX Quantization for Ascend 950PR&950DT products

MX format (FP8/FP4) quantized fusion operators on Ascend 950PR&950DT products.

| Operator name | Registry name | Communication pattern | Data type | Hardware platform | Kernel header file | Sample |
|---------|-------------|---------|---------|---------|--------------|------|
| MX-FP8 AllGather + MatMul | `Ascend950Fp8MxAllGatherMatmul` | AllGather | MX-FP8 (E4M3) | Ascend 950PR&950DT products | `dgemm/kernel/mx_allgather_matmul.hpp` | [ascend950_fp8_mx_allgather_matmul](../../examples/ascend950_fp8_mx_allgather_matmul/README_en.md) |
| MX-FP4 AllGather + MatMul | `Ascend950Fp4MxAllGatherMatmul` | AllGather | MX-FP4 | Ascend 950PR&950DT products | `dgemm/kernel/mx_allgather_matmul.hpp` | [ascend950_fp4_mx_allgather_matmul](../../examples/ascend950_fp4_mx_allgather_matmul/README_en.md) |
| MX-FP8 GroupedMatMul + AllToAllV | `Ascend950Fp8MxGroupedMatmulAllToAllV` | AllToAllV | MX-FP8 | Ascend 950PR&950DT products | `dgemm/kernel/grouped_matmul_alltoallv_mx.hpp` | [ascend950_fp8_mx_grouped_matmul_alltoallv](../../examples/ascend950_fp8_mx_grouped_matmul_alltoallv/README_en.md) |
| MX-FP4 GroupedMatMul + AllToAllV | `Ascend950Fp4MxGroupedMatmulAllToAllV` | AllToAllV | MX-FP4 | Ascend 950PR&950DT products | `dgemm/kernel/grouped_matmul_alltoallv_mx.hpp` | [ascend950_fp4_mx_grouped_matmul_alltoallv](../../examples/ascend950_fp4_mx_grouped_matmul_alltoallv/README_en.md) |
| MX-FP8 MatMul + AllToAll | `Ascend950MxFp8MatmulAllToAll` | AllToAll | MX-FP8 | Ascend 950PR&950DT products | `dgemm/kernel/ascend950_matmul_alltoall_mx_slice_n.hpp` | [ascend950_mxfp8_matmul_alltoall](../../examples/ascend950_mxfp8_matmul_alltoall/main.cpp) |
| MX-FP8 AllToAll + MatMul (Split K) | `Ascend950MxFp8AllToAllMatmulSplitKUrma` | AllToAll | MX-FP8 | Ascend 950PR&950DT products | `dgemm/kernel/ascend950_alltoall_matmul_split_k_urma.hpp` | [ascend950_mxfp8_alltoall_matmul_split_k_urma](../../examples/ascend950_mxfp8_alltoall_matmul_split_k_urma/main.cpp) |
| MX-FP4 MatMul + ReduceScatter | `Ascend950Fp4MxMatmulReduceScatter` | ReduceScatter | MX-FP4 | Ascend 950PR&950DT products | `dgemm/kernel/matmul_reduce_scatter_mx_tla.hpp` | [ascend950_fp4_mx_matmul_reduce_scatter](../../examples/ascend950_fp4_mx_matmul_reduce_scatter/main.cpp) |
| MX-FP8 AllToAllV + GroupedMatMul | `Ascend950Fp8MxAllToAllVGroupedMatmul` | AllToAllV | MX-FP8 | Ascend 950PR&950DT products | `dgemm/kernel/mx_alltoallv_group_matmul.hpp` | [ascend950_fp8_mx_alltoallv_grouped_matmul](../../examples/ascend950_fp8_mx_alltoallv_grouped_matmul/main.cpp) |
| MX-FP4 AllToAllV + GroupedMatMul | `Ascend950Fp4MxAllToAllVGroupedMatmul` | AllToAllV | MX-FP4 | Ascend 950PR&950DT products | `dgemm/kernel/mx_alltoallv_group_matmul.hpp` | [ascend950_fp4_mx_alltoallv_grouped_matmul](../../examples/ascend950_fp4_mx_alltoallv_grouped_matmul/main.cpp) |

---

## 6. Pure Communication / Quantized Communication

Pure communication or quantized communication kernels without MMAD, located in `include/catccos/comm/kernel/`.

| Operator name | Registry name | Communication pattern | Data type | Hardware platform | Kernel header file | Sample |
|---------|-------------|---------|---------|---------|--------------|------|
| Quant AllGather | `QuantAllGather` | AllGather | BF16 → HiF8 | Ascend 950PR&950DT products | `comm/kernel/quant_allgather.hpp` | [ascend950_quant_allgather](../../examples/ascend950_quant_allgather/README_en.md) |
| Quant AllToAll | `QuantAllToAll` | AllToAll | BF16 → HiF8 | Ascend 950PR&950DT products | `comm/kernel/quant_alltoall.hpp` | [ascend950_quant_alltoall](../../examples/ascend950_quant_alltoall/README_en.md) |
| MX Quant + AllGather | `MxQuantAllGather` | AllGather | BF16 → MX-FP8/FP4 | Ascend 950PR&950DT products | `comm/kernel/mx_quant_allgather.hpp` | [ascend950_mx_quant_allgather](../../examples/ascend950_mx_quant_allgather/README_en.md) |

---

## Statistics

The PyTorch binding reuses the `AllGatherMatmul` operator and `dgemm/kernel/allgather_matmul.hpp`, built with `CATCCOS_TORCH_EXTENSION`. For the entry point, see [torch_binding](../../examples/torch_binding/CMakeLists.txt).

| Category | Number of operators |
|------|---------|
| MatMul + collective communication | 11 |
| Quantized AllGather-MatMul / MatMul-RS | 4 |
| MoE / GroupedMatMul + AllToAllV | 10 |
| General fusion for Ascend 950PR&950DT products | 11 |
| MX quantization for Ascend 950PR&950DT products | 9 |
| Pure communication / quantized communication | 3 |
| **Total C++ samples** | **48** (including conditionally built RDMA and independently built HCCL variants) |
| PyTorch binding | 1 (conditionally built) |
| **Total sample entries** | **49** |

For implementation pattern descriptions, see [operators/implementation_patterns.md](operators/implementation_patterns.md).
