# Ascend 950 AllToAll + MatMul Fusion Sample

Applicable to Ascend 950PR / 950DT. MXFP8 (default) and BF16 share one fused kernel, overlapping AllToAll communication and MatMul computation by splitting rows into windows, using FP32 accumulation and outputting BF16.

## Build and Run

Load the local CANN environment and enter the sample directory from the repository root directory. Data generation and verification require Python 3.10+ and NumPy.

```bash
source /path/to/cann/set_env.sh
cd examples/ascend950_alltoall_matmul_fused
```

Supports single-machine or dual-machine deployment, with up to 16 cards per machine, and a total of 2, 4, 8, 16, or 32 cards. The two machines must use the same number of participating cards. Both the `GROUP_SIZE` at build time and the `LOCAL_RANKS` at runtime are filled with the number of participating cards per machine.

### Single Machine with 8 Cards (UDMA)

```bash
SHMEM_RDMA_BACKEND=NONE GROUP_SIZE=8 bash scripts/build.sh
export NODE_COUNT=1 LOCAL_RANKS=8
DTYPE=mxfp8 M=10000 N=4096 K=2048 bash scripts/run.sh
DTYPE=bf16  M=3667  N=3328 K=12288 bash scripts/run.sh
```

### Two Machines with 32 Cards (UDMA within a machine, RDMA across machines)

Taking HNS 1825 as an example, the two machines use matched SHMEM SDKs and the same configuration, and each executes the following build command.

```bash
export SHMEM_RDMA_BACKEND=HNS_1825
export SHMEM_HNS_1825_PI_ON_CHIP=1  # Select according to the firmware; enter 0 in legacy mode
export IBV_EXTEND_DRIVERS=/path/to/libhrn5-rdmav34.so
GROUP_SIZE=16 bash scripts/build.sh
```

Both machines fill in the same node 0 address, set their own machine numbers respectively, and launch the corresponding commands on the two machines.

```bash
export IPPORT=tcp://192.0.2.1:12560  # Replace with the accessible address of node 0
export NODE_RANK=0                   # Enter 1 on node 1
export NODE_COUNT=2 LOCAL_RANKS=16
# Both machines select the same input format
DTYPE=mxfp8 M=10000 N=4096 K=8192 bash scripts/run.sh
# Or
DTYPE=bf16  M=3667  N=3328 K=12288 bash scripts/run.sh
```

The script generates inputs and verifies results by default. `[PASS]` output on all nodes indicates success.

## Operator Input Parameters and Input Tensors

`run.sh` launches one process per card and calls the executable under the repository `build/bin/` in the following order. The input format is specified by the environment variable `DTYPE`, with `mxfp8` as the default.

```text
a2a_matmul rank_size rank_id ip_port M N K [data_path] [device_id_list]
```

| Parameter | Meaning |
| --- | --- |
| `rank_size`, `rank_id` | Total number of cards and the global rank of this process (starting from 0). The script assigns ranks according to `NODE_RANK × LOCAL_RANKS + the card index on this machine`. |
| `ip_port` | The node 0 address shared by all ranks, in the format `tcp://host:port`. |
| `M`, `N`, `K` | `M` is the number of output rows per card, `N` is the number of output columns (a positive integer multiple of 16), and `K` is the complete reduction dimension after AllToAll concatenation. The `localK = K / rank_size` per card must be a positive integer. |
| `data_path`, `device_id_list` | Optional input/output directory and the list of local physical card numbers (such as `0,1,2,3`). When using the script, leaving `DATA_PATH` empty generates data automatically. |

| `DTYPE` | Per-card input | Per-card output |
| --- | --- | --- |
| `bf16` | BF16 A and B | BF16 C |
| `mxfp8` | FP8 E4M3 A and B, and E8M0 AScale and BScale. `localK` must be a multiple of 64. | BF16 C |

A is row-major `[rank_size × M, localK]`, arranged consecutively by target rank. B is column-major `[K, N]`, and C is row-major `[M, N]`. In MXFP8, every 32 K elements share one scale; the shapes of AScale and BScale are `[rank_size × M, localK/64, 2]` and `[N, K/64, 2]` respectively.

MXFP8 selects a K tile of 256, 128, or 64 according to `localK`, and then selects the largest group among 1 to 4 segments that divides `localK / TileK`, transferring in the A/B scales corresponding to that group at once. A group always stays within the K shard of the same source, and `localK` is not required to be a multiple of 1024. For example, `localK=512/768/1536` transfer in 2/3/3 segments respectively; 1536 is transferred in two groups, and 2304 in three groups. When no larger valid group exists, 1 segment is used. Actual tests showed no stable additional benefit from expanding to up to 8 segments, so the default retains the 4-segment upper limit. The A/B and scale buffers of the current largest tile total 432 KiB, and the actual L1 usage has a separate compile-time check.

At the C++ kernel entry, both formats first pass `problemShape = {rank_size × M, N, localK}`, the rank of this card, the total number of cards, and the window height, and then pass the tensor pointers. BF16 uses `ptrA, ptrB, ptrC`, and MXFP8 uses `ptrA, ptrB, ptrScaleA, ptrScaleB, ptrC`. Finally, the SHMEM symmetric region base address, the last ticket number of the previous round, and the number of slots are passed in order.

A single shape is specified with `M`, `N`, and `K`. When running repository cases in batch, set the preceding launch environment according to the required number of cards and execute `DTYPE=mxfp8 CSV_FILE=scripts/test_shapes.csv bash scripts/run.sh`, or change `DTYPE` to `bf16`. The CSV column order is `DTYPE,M,K,N`, where the MXFP8 small shapes cover different K tiles, scale groups, and tail blocks.

## SHMEM and Window Synchronization

Each card uses 4 slots by default (`RING_SLOTS=4`), and each window has 512 rows by default (`WINDOW_ROWS=512`). Windows are numbered by increasing `ticket`, starting from 1. Each receiving rank records the following progress on its own SHMEM.

1. **Data arrival.** The sending AIV sends the A of this window (including AScale for MXFP8) to the peer receiving slot and writes the ticket number into the peer's `ready[source rank]`. UDMA sends the notification after the data is written. RDMA submits the data and the notification in sequence on the same queue. The shard of this card is read directly from normal GM by the AIC.
2. **Start of computation.** The AICs of both formats first compute the K segment of this card, and then traverse the other sources in rank order. Before reading a remote source for the first time, the common `WaitSource(source, ticket)` is called; the computation can proceed once the A and optional AScale of that source have arrived. The input view caches sources that are already ready. All segments use FP32 accumulation, and the result is converted to BF16 output at once at the end. The coordinating AIV still advances the `frontier` of this card after the `ready` of all other ranks reaches the ticket number of this window, which is used to limit the release progress of receiving slots. The `WaitReady` and `WaitAll` semantics of the common ready are unchanged, and other operators can still use whole-window waiting.
3. **Releasing receiving slots.** After each AIC finishes reading the input of this window, it writes `done[core ID]`, and subsequent multiply-add and C write-back can still continue. AICs that are not assigned any tile can write `done` directly. The coordinating AIV advances the `free` of this card according to the progress of the slowest AIC, and it does not exceed the `frontier` reached by all sources. For example, with the default 4 slots, the sender can use window 5 to overwrite window 1 only after confirming that the target card has `free >= 1`.

RDMA also uses a local SHMEM send staging area; before reusing a send slot, it must be confirmed that the previous RDMA request using that slot has completed. For consecutive invocations, the ranks synchronize through a barrier between rounds, and ticket numbers continue to increase when the same layout is reused. The number of slots is specified through `RING_SLOTS` and must be at least 2; the user heap is allocated with the size required by the layout. The window height supports positive integer multiples of 256.

The Host reads the number of AIC cores from the current device, and the kernel allocates compute and tail-window tasks according to the actual number of launched cores. The tail window splits M in units of 16 rows, traverses the allowed numbers of blocks, estimates the load using the accumulated aligned rows processed by each core's preceding windows and the tail window, and selects the split with the smallest peak. The last window whose row count is an integral multiple of 256 also participates in the same comparison, including complete communication windows. The normal split is always a candidate, and ties keep the normal split. All re-split or re-allocation candidates require that the accumulated MatMul count of the busiest core does not exceed that of the normal split, including cases where the number of M blocks is unchanged and only the core allocation changes; the normal split is kept when the N direction has incomplete blocks. The policy does not depend on a fixed device model, core count, or specific shape.
