# Ascend950 QuantMatmul AllToAll

## Function Description

- Operator function: Completes the fusion of quantized MatMul computation and AllToAll communication, with **computation first and communication afterwards,
  split along the N axis (last dimension)**. It supports MXFP8 / MXFP4 quantized inputs and native BF16 input, and the output is uniformly BF16.
- Computation formula: The shape of `A_i` of each card is `(M, K)` (row shards of different cards, mutually different), the shape of the shared weight `B` is
  `(K, N)`, `rankSize` is the number of NPU cards, and MX quantization is grouped by `blockSize = 32`.

  - Each card `i` computes `C_i = dequant(A_i) @ dequant(B)` to obtain the complete `(M, N)` result;
  - `C_i` is evenly split along the N dimension into `rankSize` portions, with `chunkN = N / rankSize`,
    and `chunk[j] = C_i[:, j*chunkN : (j+1)*chunkN]` is sent to rank `j`;
  - After AllToAll, each card `j` holds the output `Y_j` with shape `(rankSize*M, N/rankSize)`,
    where the row block `[i*M : (i+1)*M]` comes from rank `i` (row gathering + column dispersal).
- Implementation points (a single fused AIC/AIV kernel; the same path for the same machine and across machines):
  - The AIC computes in rounds following the order of "cross-machine peer, same-machine peer, this card", with `H` rows per round: remote column blocks are written to the
    symmetric area TX[slot] of this card, and the column blocks of this card are written directly to the output Y;
  - After each AIC completes a peer shard it is responsible for, it publishes an independent completion ticket for that `(round, peer)`;
    the corresponding AIV waits only for the completion tickets of all AICs of this peer, without waiting for other peers or other ranks, and without executing
    `aclshmemx_barrier_all_vec`;
  - One physical AIV corresponds to one peer, and PUTs the complete window to the symmetric area Y of the target card through UDMA (same node) or RoCE (across nodes); the column blocks of this card are not transferred again;
  - TX is requested with `min(2, ceil(M/H))` physical slots. The AIC can compute the next slot while the AIV transfers the previous slot.
    From the third round on, the AIC waits for the local AIV to return the old slot through `CrossCoreSetFlag` before starting computation.

## Communication Component Adaptation

This sample uses the original `ascend950_quant_matmul_alltoall` as the baseline, reorganizes the AIC computation code, and adapts the common communication components:

- The AIC refers to `ascend950_matmul_alltoall_mx_slice_n.hpp`, using explicit communication rounds, target peers, and tile loops.
  The local Y and the remote TX use the same row layout, the output base address is selected by peer, and tile fetching and MMAD calls are shared.
  The production ticket of each `(slot, peer, AIC)` exclusively occupies 64B, and the ticket value contains the epoch and the absolute round.

- The communication structure refers to `ascend950_hierarchical_alltoall.hpp` and
  `ascend950_mxfp8_alltoall_matmul_transport.h` of PR #220: one physical AIV directly corresponds to one peer,
  constructs `HierarchicalCommSwizzle` and the common seven-parameter `CommBlock`, and calls `CommBlock` once per fusion round to transfer the complete peer window. UDMA is used within the same node and RDMA across nodes; the output of this card is written directly to Y by the AIC, and the corresponding AIV does not transfer it.
- `CommBlock` internally splits the current window by `laneNum` data QPs; this operator no longer maintains the old lane-level
  state machine. When slots need to be reclaimed, each AIV performs quiet on the UDMA data QPs of that round, and RDMA completion is confirmed by `CommBlock`.
  After all local AIVs rendezvous, two AIVs per group send the same-slot flag. The last one or two rounds are confirmed by the tail Ready.
- `TileHierarchicalReady` publishes the completion status only after all PUTs of this card complete, and no longer takes on remote READY/GET control.
  The network completion notification reuses QP0 after the data QPs are quiet; AIV 0 exits only after waiting for the completion status of all sources.
- TX is addressed by `[round % 2][peer]`, and the remote Y is located by source rank and absolute round.
  Self and idle AIVs participate together in the slot reclamation synchronization of this card.
- Communication instrumentation covers AIV submission, peer-level waiting, and the QP completion wait before slot reclamation.

Reference: [PR #220](https://gitcode.com/cann/catccos/pull/220/diffs); the commit compared in this change is
`2ab9a31e15cc8e32c7a44493e7fb9129f2bd4107`.
That PR removed `tile_remote_copy_hierarchical.hpp`, moved the network transfer into `CommBlock`,
and MTE tiles use `tile_remote_copy.hpp`. This operator uses only the common implementations provided by the PR and does not modify other operators.

## Constraint Description

- `rankSize` (number of NPU cards): `2..32`; only multi-card AllToAll is supported, with at most two nodes. `rpn` must equal the compile-time
  `CATCCOS_HIERARCHICAL_GROUP_SIZE`; even a single machine uses this domain partition (default `16`).
- The launch requires the number of physical AIVs to be no less than `rankSize` and the number of AICs to be no more than 64; the host checks this before launching.
- `N` must be divisible by `rankSize`. The MX format requires `N / rankSize` to be a multiple of 256, and BF16 requires it to be a multiple of 128.
- `K` must be a multiple of `32` (MX quantization is grouped and aligned by `blockSize=32`).
- Data format `fmt`: `0`=MXFP8, `1`=MXFP4, `2`=native BF16; the output is always BF16.
- `lanes` (number of data QPs per peer): `1..4`. The completion notification reuses QP0 after all data QPs are quiet,
  without occupying an extra control QP.
- The communication round granularity is `H = M0 × QMMA_OPT_COMM_INTERVAL`, with at most 8192 rows. The two ends across machines verify the effective H.
- The input `A_i` is `(M, K)` and differs across cards; the input `B` is `(K, N)` and is the same across cards (shared weight).

## Usage

### 1. Build the project

Enter the sample directory and run the build script (load the CANN and Python environments first):

```bash
cd examples/ascend950_quant_matmul_alltoall

# HNS_1825 machines
SHMEM_RDMA_BACKEND=HNS_1825 bash scripts/build.sh

# XSCALE machines
SHMEM_RDMA_BACKEND=XSCALE bash scripts/build.sh

# For 8+8 cross-machine deployment, the group size must be changed to 8 together with QMMA_RPN
SHMEM_RDMA_BACKEND=HNS_1825 bash scripts/build.sh \
  -DCATCCOS_HIERARCHICAL_GROUP_SIZE=8
```

- `QMMA_BUILD_DIR` can specify another build directory, defaulting to `build/ascend950_quant_matmul_alltoall/`.
- Build artifact: `build/ascend950_quant_matmul_alltoall/bin/ascend950_quant_matmul_alltoall`.

### 2. Run the single-machine sample

```bash
# Single-machine 2-card MXFP8, default shapes (reads scripts/test_shapes.csv line by line)
bash scripts/run.sh 0,1

# Specify fmt=2 (BF16) and a single group of shapes, and set the communication round granularity
QMMA_M=256 QMMA_K=64 QMMA_N=1024 QMMA_OPT_COMM_INTERVAL=3 \
  bash scripts/run.sh local 0,1 2
```

`run.sh` generates inputs and goldens in sequence, launches each rank, and compares outputs rank by rank; any failed step returns non-zero;
the logs of each rank are written to `QMMA_DATA_DIR/logs/<run>/shape.../rank<N>.log` (also displayed in the terminal in real time).

**Parameter description**:

```text
run.sh [local] <device_list> [fmt] [slots] [lanes] [rpn] [world_size] [rank_start] [ip_port]
run.sh cross <node_id> <node0_ip> [local_device_start]
```

| Parameter | Description | Default |
| :-- | :-- | :-- |
| `device_list` | Comma-separated list of NPU numbers participating in the run on this machine | Required |
| `fmt` | `0`=MXFP8, `1`=MXFP4, `2`=BF16 | 0 |
| `slots` | Legacy command-line compatibility field, ignored by the current implementation | 2 |
| `lanes` | Number of data QPs per peer, ranging over `1..4`; the completion notification reuses QP0 | 1 |
| `rpn` | Number of ranks per node (node-major addressing), which must match the compile-time group size | 16 |
| `world_size` | Total number of ranks, which must be no less than 2 | Number of devices |
| `rank_start` | Starting rank ID of this node | 0 |
| `ip_port` | Cross-machine bootstrap address (not used on a single machine) | - |

### 3. Environment Variables

| Environment variable | Description | Default |
| :-- | :-- | :-- |
| `QMMA_OPT_COMM_INTERVAL` | Rows per round are `M0 × interval`. For the BF16 N128 tier, `M0=256` and the range is `1..32`. For other tiers, `M0=128` and the range is `1..64` | `clamp(⌈M/256⌉, 1, 32)` |
| `QMMA_M` / `QMMA_K` / `QMMA_N` | The three dimensions of a single group of shapes | Read from CSV |
| `QMMA_TEST_SHAPES` | Custom shape CSV path | `scripts/test_shapes.csv` |
| `QMMA_BUILD_DIR` | Build directory | `build/ascend950_quant_matmul_alltoall` |
| `QMMA_DATA_DIR` | Root directory of data, caches, and logs | `out/qmma/functional` |
| `QMMA_LOG_DIR` | Root directory of rank logs | `QMMA_DATA_DIR/logs` |
| `QMMA_SHMEM_HEAP_MB` | Symmetric heap size (MiB, must be even); computed automatically by shape when not set | Auto |

### 4. Cross-Machine Run

Both ends use the same build and the same shape/fmt/lane/round granularity, and execute respectively (`NODE0_IP` is the address of node 0).
The default hierarchical group size of the build is 16, so the default cross-machine case is 16 ranks per node:

```bash
# Node 0 (16-card example)
export NODE0_IP=192.0.2.1
QMMA_RPN=16 QMMA_WORLD_SIZE=32 QMMA_LANES=2 QMMA_M=256 QMMA_N=8192 QMMA_K=64 \
  bash scripts/run.sh cross 0 "$NODE0_IP"

# Node 1
QMMA_RPN=16 QMMA_WORLD_SIZE=32 QMMA_LANES=2 QMMA_M=256 QMMA_N=8192 QMMA_K=64 \
  bash scripts/run.sh cross 1 "$NODE0_IP"
```

- Positional parameters: `run.sh cross <node_id> <node0_ip>`;
- `QMMA_RPN` is the number of ranks per node and must equal `CATCCOS_HIERARCHICAL_GROUP_SIZE`; `QMMA_WORLD_SIZE`
  is the total number of ranks, and `QMMA_LANES` is the number of data QPs;
- Results are written to `out/qmma/cross_node_P<P>/node<node_id>/`.
