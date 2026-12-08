# AllGather Matmul Dequantization Operator Design Document

## 1. Operator Overview

### 1.1 Function Description
The AllGather matmul dequantization operator (AllGatherMatmulDequantBias) is a distributed matrix multiplication operator that supports INT8 quantization and bias. It combines the AllGather communication pattern and is used in inference scenarios.

Operator execution is a pipeline process: first, AIV cores perform the `AllGather` operation, collecting the INT8 input matrix `A` of each Rank into a shared workspace. Then, AIC cores perform the `INT8` matrix multiplication based on the `A` matrix in this shared space and the local `B` matrix, adding the bias. Finally, Fixpipe reads the `INT32` accumulation result and completes dequantization to obtain the final `FP16` output.

### 1.2 Operator Signature
The Host assembles the matrix sizes, Rank information, data addresses, and communication configuration into `DeviceOp::Arguments`, initializes through `Initialize(args)`, and then calls `Run(stream, blockNum, fftsAddr)` to launch the operator.

```cpp
DeviceOp::Arguments args{
    problemShape,                     // Matrix sizes M, N, K
    static_cast<uint32_t>(rankId),    // Current Rank ID
    static_cast<uint32_t>(rankSize),  // Total number of Ranks
    cocTiling.commInterval,           // Number of M-dimension blocks per communication round
    kernelParams.ptrA,                // Input matrix A, [M, K], INT8
    kernelParams.ptrB,                // Input matrix B, [K, N], INT8
    kernelParams.ptrC,                // Output matrix C, [M * rankSize, N], FP16
    kernelParams.customPtrs[1],       // Per-column dequantization scale factors, [N], uint64_t encoded
    kernelParams.customPtrs[0],       // Per-column bias, [N], INT32
    gmSymmetric,                      // SHMEM symmetric workspace used by AllGather
    commCoreSplit,                    // Communication core partition
    commBlockShape,                   // Communication block shape
    commTileShape};                   // Shape of each transferred shard
```

### 1.3 Input/Output Specifications
| Parameter | Shape | Data type | Description |
|------|------|----------|------|
| `ptrA` | `[M, K]` | INT8 | Input matrix A of this Rank |
| `ptrB` | `[K, N]` | INT8 | Input matrix B of this Rank |
| `ptrC` | `[M * rankSize, N]` | FP16 | Output matrix C of this Rank |
| `ptrScale` | `[N]` | `uint64_t` | Encoded per-column dequantization scale factors |
| `ptrBias` | `[N]` | INT32 | Per-column bias added to the accumulation result |
| `ptrSymmetric` | - | INT8 | SHMEM symmetric workspace used to temporarily store the AllGather input A shards |

## 2. Quantization Algorithm Design

### 2.1 Core Computation Flow
```mermaid
graph TD
    subgraph "AIV: Communication"
        A["Input A (per Rank)"] --> AG{"AllGather"}
        O["Other Ranks' A"] --> AG
    end

    subgraph "AIC: Compute"
        AG --> GA{"Gathered A (Workspace)"}
        GA --> M{"Matmul"}
        B["Input B"] --> M
        BI["Input Bias"] --> M
        M --> R["INT32 Accumulator (L0C)"]
        R --> DQ{"Fixpipe Dequantize"}
        S["Input Scale"] --> DQ
    end
    DQ --> F["FP16 Output (ptrC)"]
```

### 2.2 Quantization and Dequantization Formulas
```c++
    // Pseudocode: AllGather (on AIV)
    // Gathers matrix A from all ranks into a shared workspace
    gathered_a_int8 = allgather(a_int8);

    // Pseudocode: Matmul + Bias (on AIC)
    // Uses the gathered A to perform the matmul
    result_int32 = matmul(gathered_a_int8, b_int8) + bias;

    // Pseudocode: Dequantize + Store (on Fixpipe)
    // Applies the decoded per-column scale and writes the saturated FP16 result to ptrC
    result_fp32 = result_int32 * scale;
    output_fp16 = cast_to_fp16(clamp(result_fp32, -65504.0f, 65504.0f));
```

## 3. Core Implementation Architecture

### 3.1 Separation of Computation and Communication
The operator adopts a design that separates computation (AIC) from communication (AIV).
- **AIC (AI Core)**: Performs the high-density `INT8 × INT8 → INT32` matrix multiplication with bias, dequantizes through Fixpipe, and writes back.
- **AIV (AI Vector Core)**: Performs the `AllGather` communication.

### 3.2 Major Modules
- **BlockMmad**: The matrix multiplication module based on `catlass`. Through the `MmadAtlasA2PingpongBias` scheduling policy, it performs blocked INT8 matrix multiplication.
- **CommBlock**: The communication module provided by the `catccos` library, used to perform the `AllGather` operation. It collects the INT8 matrix A of all Ranks to each Rank.
- **Fixpipe**: The hardware unit inside the AIC, used to dequantize the INT32 results and convert them to `FP16` when writing back.

## 4. Memory Layout Design

### 4.1 Global Memory
- **Input layout**: The inputs pointed to by `ptrA`, `ptrB`, `ptrBias`, and `ptrScale` are all stored in GM.
- **Intermediate result layout**: The `INT32` accumulation result computed by each Rank is stored in the on-chip L0C.
- **Output layout**: The final `FP16` output is stored in the GM space pointed to by `ptrC`, with shape `[M*rankSize, N]`.

### 4.2 Symmetric Memory
- **Purpose**: The symmetric memory region pointed to by `ptrSymmetric` is used as the **temporary workspace** of the `AllGather` operation.
- **How it works**: During `AllGather`, each Rank writes its own INT8 matrix A shard into the symmetric workspace of each Rank, and then each Rank reads the A shards collected in this round from its local workspace.
- **Layout**:
  ```cpp
  Catlass::layout::RowMajor layoutSymmetric{
      WORKSPACE_STAGES * rankSize * commSizeM,
      K,
      RoundUp<int64_t>(K, Catlass::BYTE_PER_FRACTAL / sizeof(ElementA))
  };
  ```

## 5. Communication Pattern Adaptation

### 5.1 Pipelined Computation and Communication
The core of the operator is a compute-communication pipeline rather than discrete stages.
1.  **Communication (AIV)**: AIV cores launch the `AllGather` operation, collecting one chunk of the `A` matrix from all Ranks into the shared memory workspace.
2.  **AIC**: After the A shard is ready, it performs `Matmul(A_chunk, B) + Bias` and stores the INT32 accumulation result in L0C.
3.  **Fixpipe**: Completes dequantization when each shard is written back, writing the FP16 result directly to the corresponding position in `ptrC`.

This process is pipelined through multi-stage buffering (`WORKSPACE_STAGES`) to overlap communication and computation and hide latency.

### 5.2 Flowchart
```mermaid
sequenceDiagram
    participant AIV
    participant Workspace
    participant AIC
    participant C as FP16 Output (ptrC)

    loop Pipeline for each chunk
        AIV->>+Workspace: AllGather(A_chunk)
        Workspace-->>-AIV: Done
        AIV->>AIC: Signal chunk is ready
        AIC->>+Workspace: Read chunk
        Workspace-->>-AIC: Data
        AIC->>AIC: Matmul(chunk, B) + Bias
        AIC->>C: Fixpipe dequantizes and writes FP16
    end
```

## 6. Workspace Management

### 6.1 Multi-Stage Pipeline
The operator uses a multi-stage pipeline design with `WORKSPACE_STAGES = 2`, and controls the communication interval through `commInterval = 3`, achieving overlap between computation and communication.

### 6.2 Memory Reuse Policy
- **Shared memory reuse**: Shared memory is used as the temporary buffer of the AllGather operation, avoiding repeated allocation.
- **Pipeline buffering**: The multi-stage design enables parallel execution of computation and communication.

## 7. Summary

This quantized operator performs the high-cost communication operation (AllGather) on `INT8` data, avoiding communication on `FP16` or `FP32` data and thereby optimizing performance. Meanwhile, through precise quantization parameter handling, it ensures computation accuracy in multi-Rank environments. Symmetric memory plays the key role of a temporary data exchange area in this process.

## 8. Usage Guide

### 8.1 Building

```bash
cd examples/allgather_matmul_dequant_bias/
bash scripts/build.sh
```

### 8.2 Running

```bash
# Run on 2 devices (devices 0 and 1)
bash scripts/run.sh 0,1

# Run on 4 devices (devices 1, 3, 5, 7)
bash scripts/run.sh 1,3,5,7
```

### 8.3 Test Shapes

Test shapes are defined in `scripts/test_shapes.csv`:

```
M,K,N
128,128,128
16384,27392,4096
131072,8192,3072
64,16384,7168
```

### 8.4 Data Files

The script generates data for each group of test shapes under `out/` in the sample directory:

- `a_gm_rank<rank>.bin`: Stores the INT8 input matrix A of this Rank
- `b_gm_rank<rank>.bin`: Stores the INT8 input matrix B of this Rank
- `bias_gm.bin`: Stores the INT32 per-column bias
- `scale_gm.bin`: Stores the per-column dequantization scale factors encoded as `uint64_t`
- `golden_rank<rank>.bin`: Stores the FP32 reference output of this Rank
- `output_rank<rank>.bin`: Stores the actual FP16 output of this Rank
- `d_gm.bin`: All-zero FP32 placeholder file written by the data generation script

### 8.5 Verification

The script automatically verifies the difference between the output results and the golden references, using the existing `verify_result.py` for accuracy verification. The verification script supports accuracy checks for the fp16 data type.

### 8.6 Debug Mode

Set the environment variable to enable debug mode:
```bash
export debug=1
bash scripts/run.sh 0,1
```

In debug mode, all-1 matrices and fixed scale factors are used, making troubleshooting easier.

### 8.7 Environment Requirements

- Ascend Toolkit is correctly installed
- The SHMEM environment is configured
- PyTorch support (for data generation and verification)
- A hardware environment that supports the fp16 data type
