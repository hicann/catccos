# `ascend950_mxfp8_alltoall_matmul_split_k_urma` Sample

This sample demonstrates MXFP8 split-K AllToAll MatMul based on URMA communication on Ascend 950PR&950DT products, and provides a default implementation and an
atomic accumulation implementation.

## Function Description

Each rank holds one K-dimension shard of A. After AllToAll communication and matrix multiplication, each rank outputs one
M-dimension shard of C:

```text
Input A:      [M, localK]
Logical input B:  [localK * rankSize, N]
Output C:      [M / rankSize, N]
```

B is stored in GM as `[N, localK * rankSize]`, and the kernel reads it with the logical shape
`[localK * rankSize, N]`. A scale and B scale use MX packed scales, with one scale shared by every 32 elements along K.

## Implementation Options

| Implementation | Build and run option | Description |
| --- | --- | --- |
| Default implementation | `default` | Accumulates the computation results of the K shards and then outputs them |
| Atomic accumulation implementation | `local_atomic` | The local shard result is written directly to the output, and the shard results of other ranks are accumulated through FP16 atomic add |

The FP16 rounding path of the atomic accumulation implementation differs from that of the default implementation. The run script verifies with the accuracy baseline corresponding to the selected implementation.

## Build and Run

Build and run the default implementation in the sample directory:

```bash
cd examples/ascend950_mxfp8_alltoall_matmul_split_k_urma
bash scripts/build.sh
bash scripts/run.sh 0,1,2,3
```

Build and run the atomic accumulation implementation:

```bash
bash scripts/build.sh local_atomic
CATCCOS_SPLIT_K_URMA_VARIANT=local_atomic bash scripts/run.sh 0,1,2,3
```

To build both implementations at the same time, run:

```bash
bash scripts/build.sh all
```

The parameter of the run script is a comma-separated device ID list, for example:

```bash
bash scripts/run.sh 12,13,14,15
```

## Accuracy Verification

`scripts/run.sh` generates inputs and reference results for each group of test shapes, executes the multi-rank operator, and completes the accuracy verification automatically.
When any group fails verification, the script returns a non-zero status.

## Shape Configuration and Constraints

Test shapes are configured in `scripts/test_shapes.csv`, with fields `M,localK,N`. The current sample requires:

- `M` is divisible by `rankSize`;
- `localK` is divisible by 512;
- `rankSize` is no greater than 8.
