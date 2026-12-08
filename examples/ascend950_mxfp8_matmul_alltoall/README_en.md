# `ascend950_mxfp8_matmul_alltoall` Sample (M-axis split / N-axis split)

## Function Description

- Operator function: Completes the fusion of MXFP8-quantized Matmul computation and AlltoAll communication, with **computation first and communication afterwards**,
  supporting two AlltoAll splitting modes: along the **M axis** (first dimension) and along the **N axis** (last dimension):
  - **M-axis split**: The computation result of each card is evenly split along the M dimension into `rankSize` portions and distributed. After communication, each card still holds
    the complete `(M, N)` result, but the row segments come from different cards (row ownership permutation).
  - **N-axis split**: The computation result of each card is evenly split along the N dimension into `rankSize` portions and distributed. After communication, each card holds
    `(rankSize*M, N/rankSize)` (row gathering + column dispersal). For details, see [Semantic Comparison](#semantic-comparison).
- Computation formula: Assume the shape of `A_i` of each card is `(M, K)` (row shards of different cards, mutually different), the shape of the shared weight
  `B` is `(K, N)`, `rankSize` is the number of NPU cards, and `blockSize = 32`.

  - **M-axis split**:

    $$
    computeOut_i = \sum_{0}^{\left \lfloor \frac{K}{blockSize=32} \right \rfloor} (A_i @ B * (aScale_i * bScale)) + bias \\
    permutedOut_i = computeOut_i.view(rankSize,\ M / rankSize,\ N) \\
    output = AlltoAll(permutedOut_i).view(M,\ N)
    $$

    Communication semantics:
    - Each card `i` computes `C_i = dequant(A_i) @ dequant(B)` to obtain the complete `(M, N)` result.
    - `C_i` is evenly split along the M dimension into `rankSize` portions, with `chunkM = M / rankSize`,
      and `chunk[j] = C_i[j*chunkM : (j+1)*chunkM, :]` is sent to rank `j`.
    - After AlltoAll, each card `j` holds the output `D_j` with shape `(M, N)`, where the row block
      `[i*chunkM : (i+1)*chunkM]` comes from rank `i` (that is, assembled from different row segments of each card).

  - **N-axis split**:

    $$
    computeOut_i = \sum_{0}^{\left \lfloor \frac{K}{blockSize=32} \right \rfloor} (A_i @ B * (aScale_i * bScale)) + bias \\
    permutedOut_i = computeOut_i.view(M,\ rankSize,\ N / rankSize).permute(1,\ 0,\ 2) \\
    output = AlltoAll(permutedOut_i).view(rankSize * M,\ N / rankSize)
    $$

    Communication semantics:
    - Each card `i` computes `C_i = dequant(A_i) @ dequant(B)` to obtain the complete `(M, N)` result.
    - `C_i` is evenly split along the N dimension into `rankSize` portions, with `chunkN = N / rankSize`,
      and `chunk[j] = C_i[:, j*chunkN : (j+1)*chunkN]` is sent to rank `j`.
    - After AlltoAll, each card `j` holds the output `D_j` with shape `(rankSize*M, N/rankSize)`,
      where the row block `[i*M : (i+1)*M]` comes from rank `i` (the column segments belong to this card).

## Semantic Comparison

| Dimension | M-axis split | N-axis split |
| :--: | :------------------ | :----------------------------------- |
| Split axis | M (first dimension) | N (last dimension) |
| reshape | `view(rankSize, M/rankSize, N)` | `view(M, rankSize, N/rankSize).permute(1, 0, 2)` |
| Output shape | `(M, N)` (shape unchanged, row ownership permuted) | `(rankSize*M, N/rankSize)` (row gathering + column dispersal) |
| What each card holds after communication | Full M, full N (row segments from different cards) | Full M (assembled), N/rankSize (the column segments belonging to this card) |

## Constraint Description

- `rankSize` (number of NPU cards): 2, 4, and 8 cards are supported.
- With the M-axis split, `M` must be divisible by `rankSize` (required by uniform AllToAll), and `chunkM = M / rankSize`.
- With the N-axis split, `N` must be divisible by `rankSize` (required by uniform AllToAll), and `chunkN = N / rankSize`.
- `K` is recommended to be a multiple of 64 (alignment requirement of MXFP8 scales grouped by `blockSize=32`).
- The input `A_i` is `(M, K)` and differs across cards; the input `B` is `(K, N)` and is the same across cards (shared weight).
- Input/output data types:
  - Input matrices A/B: MX FP8 (`float8_e4m3`)
  - Input scales: MX FP8 Scale (`float8_e8m0`), grouped by `blockSize=32`
  - Output matrix D: `half` (`float16`)

## Usage

1. **Build the project**
   Enter the sample directory and run the build script:
   ```bash
   cd examples/ascend950_mxfp8_matmul_alltoall
   bash scripts/build.sh
   ```

2. **Run the `ascend950_mxfp8_matmul_alltoall` sample program**
   Run the run script in the sample directory:
   ```bash
   bash scripts/run.sh <device_list>
   ```

   - **Parameter description**:
     - `device_list`: Specifies the comma-separated list of device (NPU) IDs used for running.
     - Example: Use the 6th and 7th NPU devices to run the 2-card `ascend950_mxfp8_matmul_alltoall` sample:
       ```bash
       bash scripts/run.sh 6,7
       ```

   - **Switching the split mode**:
      - N-axis split (default): `scripts/run.sh` by default calls
        `scripts/gen_data_slice_n.py` to generate golden data, and the output shape is `(rankSize*M, N/rankSize)`.
      - M-axis split: Change the data generation script in `scripts/run.sh` from `gen_data_slice_n.py` to
        `scripts/gen_data_slice_m.py`, and the output shape is `(M, N)` (row ownership permutation).
        The invocation parameters of `verify_result.py` remain consistent in both modes (the total number of output elements is `M*N` in both cases).

   - **Configure the compute scale**:
     Matrix shape parameters (M, K, N) can be set in the configuration file `scripts/test_shapes.csv`.
     Modify this file to define the input dimensions of test cases.

   - **Data format**:
     - Input matrices A/B: MX FP8 (float8_e4m3)
     - Input scales: MX FP8 Scale (float8_e8m0)
     - Output matrix D: half (float16)
