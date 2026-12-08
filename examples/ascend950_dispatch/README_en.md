# `ascend950_dispatch` Sample

## Function Description

This sample targets the MoE expert parallel (EP) scenario. It dynamically quantizes the BF16 tokens of this rank
into INT8 row by row, sends them to target ranks according to expert routing, and outputs INT8 tokens, dequantization scales, and routing metadata.
Communication uses SHMEM symmetric memory and MTE Put; computing the gating/top-k network for expert selection is not part of this operator.

- When the same token hits multiple experts on the same rank, X and the scale are sent only once, while the top-k indices and weights are kept for each expert slot.
- Global experts are distributed consecutively and evenly by rank; upon reception, global expert indices are converted to the local expert indices of the target rank.
- Receiving results are sorted by source rank in ascending order, and within the same source rank by the original token order, not expanded by expert.
- Supports consecutive rank grouping, which disperses destination accesses and evenly distributes sending work through group-aware scheduling, without changing the model routing.
- Supports unequal reception counts across ranks, zero reception, and non-whole-tile tail blocks; the output contains only valid rows, without appending padding tokens.
- Supports outputs that directly reference the SHMEM receiving area, or are copied to an independent GM output buffer provided by the caller.

This document describes the **BF16 input → dynamic INT8 quantization → INT8 communication → INT8 output** configuration of the example.
Both device configurations explicitly specify `BlockQuantizeBf16Int8`, and do not automatically select FP8 quantization based on the output type.
The target platform is Ascend 950PR&950DT products; the invocation entry is the native C++ program of this example.

## Parameter Description

### Shape Symbols

| Symbol | Meaning |
|---|---|
| `M` | Number of input tokens per rank, that is, the BS / token per rank of this example |
| `H` | The hidden dimension of each token; the `K` column in the CSV corresponds to this dimension |
| `R` | Number of EP ranks, that is, `rankSize` |
| `T` | Number of top-k slots per token, that is, `numTopk` |
| `E` | Total number of experts; each rank deploys `E/R` experts |
| `N` | Actual number of tokens received by this rank, that is, `rankPrefixMatrix[R-1, rankIdx]` |
| `O` | Token capacity of the output buffer, that is, `numOutputTokens`; this example sets `O=N` |
| `S` | Actual number of copies sent by this rank, that is, `sum(numTokensPerRank)`, including the copies sent to itself |

The following names correspond to `DeviceOp::Arguments`. Data pointers are passed in the interface as `GM_ADDR`,
and the data types in the tables indicate the element types the pointers point to. Two-dimensional tensors use a contiguous row-major layout, without padding inserted between GM rows.

### Inputs

| Parameter name | Input/Output/Attribute | Data type | Shape / Format | Meaning |
|---|---|---|---|---|
| `ptrX` | Input | BFLOAT16 / `bfloat16_t` | `[M,H]`, RowMajor | Original token features of this rank; each row is quantized independently |
| `ptrTopkIdx` | Input | INT64 / `int64_t` | `[M,T]`, RowMajor | Global expert index of each token; valid index range is `[0,E)` |
| `ptrTopkWeights` | Optional input | FLOAT32 / `float` | `[M,T]`, RowMajor | Weight of each top-k slot; valid when `hasTopkWeights=true`; enabled in this example; only transferred with the routing, not multiplied into X |
| `ptrNumTokensPerRank` | Input | INT32 / `int32_t` | `[R]` | Number of tokens this rank sends to each target rank, counted after deduplicating the same token→rank pair |
| `ptrIsTokenInRank` | Input | UINT8 / `uint8_t` | `[M,R]`, RowMajor | Non-zero indicates that the token needs to be sent to the corresponding rank; the generator uses 0/1 |
| `ptrRankPrefixMatrix` | Input | INT32 / `int32_t` | `[R,R]`, RowMajor | Rows are source ranks and columns are target ranks; `[s,d]` is the inclusive cumulative sum of tokens sent from source ranks 0 to s to d; all ranks use the same matrix |

The routing tensors and counts are prepared by the caller and must be mutually consistent; the operator does not automatically generate a mask or global prefix from `ptrTopkIdx` on the device side.
This example pre-generates binary files with Python. BF16 input files store the raw bit patterns as `uint16_t`,
and the device interprets them as `bfloat16_t`, without numeric type conversion.

### Outputs

| Parameter name | Input/Output/Attribute | Data type | Shape / Format | Meaning |
|---|---|---|---|---|
| `ptrRecvX` | Output | INT8 / `int8_t` | `[O,H]`, RowMajor | Received quantized tokens; the first N rows are valid |
| `ptrRecvScales` | Output | FLOAT32 / `float` | `[O]` | One dequantization scale per row; the approximate recovery formula is `x = recv_x * recv_scale` |
| `ptrRecvTopkIdx` | Output | INT64 / `int64_t` | `[O,T]`, RowMajor | Slots that hit this rank are converted to local expert indices; other slots are -1 |
| `ptrRecvTopkWeights` | Optional output | FLOAT32 / `float` | `[O,T]`, RowMajor | When the weight function is enabled, the weights that hit this rank are kept; other slots are 0 |
| `ptrRecvSrcIdx` | Output | INT32 / `int32_t` | `[O]` | The row number of the token in the input of its source rank, not the global token ID; the source rank is determined by the receiving segments and the prefix |

The number of valid output rows N depends on the routing and is not required to be the same across ranks. If `O>N`, the tail is not padded or copied.
When multiple experts of the same rank are hit, multiple valid top-k slots are kept, but only one row of `recv_x` is occupied.

### Attributes and Scheduling Parameters

| Parameter name | Category | Type | Meaning and constraints |
|---|---|---|---|
| `gemmShape` | Attribute | `Catlass::GemmCoord` | Takes `{M,1,H}`, used to describe the token matrix; it does not mean that this operator executes a GEMM |
| `commBlockShape` | Attribute | `Catlass::MatrixCoord` | Takes `{commBlockM,H}`; limits the number of rows of the communication block and UB tiles |
| `rankIdx` | Attribute | `uint32_t` | ID of this rank, ranging over `[0,R)` |
| `rankSize` | Attribute | `uint32_t` | Size of the EP communicator; the range of this example is `[1,128]`; the project's `MAX_RANK_SIZE` is reused to limit the UB routing table capacity |
| `groupSize` | Attribute | `uint32_t` | Number of cards in a consecutive group, ranging over `[1,R]`; the tail group may have fewer than this number |
| `commInterval` | Attribute | `uint32_t` | Positive integer; in the rearrangement path, each per-target window of each round contains at most `commInterval × ceil(AIV count/R)` communication blocks, and no more than M rows; the Direct path does not use this parameter for scheduling |
| `numTopk` | Attribute | `uint32_t` | T; this example requires `1 <= T <= min(R,128)` |
| `numExperts` | Attribute | `uint32_t` | E; this example takes `R × expertsPerRank`, with `expertsPerRank>0` |
| `numOutputTokens` | Attribute | `uint32_t` | O; output capacity. The caller should ensure it can hold N rows; this example takes N |
| `hasTopkWeights` | Attribute | `bool` | Whether to transfer top-k weights; fixed to true in this example |

### Communication Buffers and Intermediate Data

| Parameter name | Category | Data type / Unit | Valid shape / Meaning |
|---|---|---|---|
| `ptrSymmetric` | Communication buffer | Byte-addressed SHMEM symmetric memory | Contains the receiving area, the optional rearrangement area, and the quantization area; for the same shape, the sizes and offsets of the regions are consistent across ranks |
| `ptrQuantX` | Intermediate output | INT8 / `int8_t` | `[M,H]`; quantized local tokens, consumed by the subsequent transfer |
| `ptrQuantScales` | Intermediate output | FLOAT32 / `float` | `[M]`; one dequantization scale per input token |
| `symmetricRecvXOffset`, `symmetricRecvTopkIdxOffset`, `symmetricRecvTopkWeightsOffset`, `symmetricRecvSrcIdxOffset`, `symmetricRecvScalesOffset` | Layout attributes | `uint64_t`, bytes | Starting offsets of the five classes of receiving fields relative to `ptrSymmetric` |
| `symmetricStageXOffset`, `symmetricStageTopkIdxOffset`, `symmetricStageTopkWeightsOffset`, `symmetricStageSrcIdxOffset`, `symmetricStageScalesOffset` | Layout attributes | `uint64_t`, bytes | Starting offsets of the five classes of local rearrangement fields relative to `ptrSymmetric`; not used by the Direct path |

`ptrQuantX` and `ptrQuantScales` are allocated by the caller and must not overlap the inputs, the receiving area, or the valid region of the rearrangement area.
This example places them at the tail of the SHMEM allocation; the five output pointers directly reference the receiving area, so no whole-tensor copy at the end is needed.
`GetWorkspaceSize()` returns 0, which means there is no extra workspace; it does not mean the operator does not need the preceding buffers.

## Constraint Description

- All ranks use the same M, H, T, E, and grouping/scheduling configurations, and select the same kernel; this example does not provide a run mode where each rank has a different input M.
- `M>0`, `H>0`, `commBlockM>0`; `commBlockM` may be greater than M, and tail blocks are trimmed by the actual number of rows.
- `R*M` must not exceed the upper limit of `uint32_t`; the routing counts and the prefix must also be representable as INT32. The SHMEM allocation must be within the available heap capacity.
- H is not required to be 32 B aligned. The UB requirement of quantization is `2048 + 11*roundUp(H,128) + 32` bytes,
  which must not exceed `Catlass::Arch::Ascend950::UB_SIZE` (248 KiB); `BlockQuantizeBf16Int8::CanImplement(H)` is authoritative.
- Only limited BF16 values are supported for inputs. All-zero rows output all-zero INT8 with scale=0; for non-zero rows, `127/max(abs(x))` must be representable as FP32.
- The expert indices, mask, per-target counts, and global prefix must describe the same routing; capacity reservation does not automatically fix inconsistent routing.
- Group scheduling only changes the access order and work allocation; it cannot eliminate destination rank/group hotspots, nor guarantee that all shapes use all cores.
- The Direct and rearrangement kernels must not be mixed within the same communication round; their synchronization stages differ.

## Data Layout and Memory Allocation

### Receiving and Rearrangement Layouts

Let `D[s,d]` be the number of deduplicated tokens sent from source rank s to target rank d. Then:

```text
rankPrefixMatrix[s,d] = sum(D[0..s,d])
recvBegin(s,d) = s == 0 ? 0 : rankPrefixMatrix[s-1,d]
recvEnd(s,d)   = rankPrefixMatrix[s,d]
N[d]          = rankPrefixMatrix[R-1,d]

stageBegin(d) = sum(numTokensPerRank[0..d-1])
stageEnd(d)   = stageBegin(d) + numTokensPerRank[d]
```

Source rank s writes the `[recvBegin,recvEnd)` rows of target d. Each source owns a non-overlapping interval, and the original token order is kept within the interval.
The rearrangement area is segmented by target rank. X, scale, top-k indices, top-k weights, and srcIdx are stored independently, without interleaved packing.

The number of copies sent by each source satisfies `S <= M*T`; the reception upper limit of a single target is `R*M`,
and is not limited by `M*T`. The output N is the actual routing count, not a balanced value derived from fixed shapes.

### SHMEM Capacity

The SHMEM heap capacity per rank initialized by `main.cpp` is 1 GB (1024³ B), and the operator buffers are allocated at once according to the shape upper limits.
Define `roundUp(x,32)` as rounding up to a multiple of 32:

| Region | Reserved capacity | Per-row budget |
|---|---|---|
| Receiving area | `recvCapacity = roundUp(R*M,32)` | X, scale, top-k indices/weights, and srcIdx, five classes of fields in total |
| Rearrangement area | 0 for Direct; otherwise `stageCapacity = roundUp(M*T,32)` | X, scale, top-k indices/weights, and srcIdx, five classes of fields in total |
| Quantization area | `quantCapacity = roundUp(M,32)` | INT8 X and FP32 scale |

The per-row budget and total bytes of the five classes of fields are:

```text
rowBytes = H*sizeof(ElementToken)
         + T*(sizeof(ElementTopkIdx) + sizeof(ElementTopkW))
         + sizeof(ElementIdx) + sizeof(ElementScale)

symmetricBytes = (recvCapacity + stageCapacity)*rowBytes
               + quantCapacity*(H*sizeof(ElementToken) + sizeof(ElementScale))
```

The capacity is rounded up in units of 32 rows so that the start addresses of each field region satisfy 32 B alignment; this is only tail reservation of the regions, and does not increase the number of valid output rows,
the GM row stride, or the communication volume. The row stride of 2D UB tiles is separately aligned to 32 B, and the padding bytes are not written to GM.
For example, with INT8 and H=129, the UB row stride can be 160 B, while the GM row stride remains 129 B.

With EP16, H3584, T8, and M256, the Direct path is used: the per-row budget is 3688 B, and the allocation per rank is 16,024,576 B, about 15.282 MB.
This allocation and the 1 GB heap capacity at initialization are two different concepts.

## Execution Flow and Layering

`main.cpp` selects one of two kernels that share the input/output interface according to M:

| Condition | Kernel / Device configuration | Execution flow |
|---|---|---|
| `M<512` | `Ascend950DispatchDirect` / `Ascend950DispatchDirectConfig::Device` | Quantization → Publish quantization results → UB gathering and direct write to the target receiving area → Publish remote writes → Complete |
| `M>=512` | `Ascend950Dispatch` / `Ascend950DispatchConfig::Device` | Quantization → Publish quantization results → GM rearrangement → Publish rearrangement results → Blocked AllToAllV → Publish remote writes → Complete |

Both paths use `aclshmem_fence + AscendC::SyncAll<true>()` after quantization to complete the AIV synchronization of this card,
and use `aclshmem_fence + aclshmemx_barrier_all_vec()` after remote writes to complete the cross-rank synchronization.
The rearrangement + AllToAllV path also uses
`aclshmem_fence + AscendC::SyncAll<true>()` to synchronize the AIVs of this card after the local GM rearrangement completes, and then starts sending.
Direct has no GM rearrangement area; the `Complete` of both paths skips copying when the output aliases the receiving area, and copies valid rows when an independent output buffer is used.
When reusing the same receiving area, the caller must ensure that the output copying or subsequent consumption of the previous round on each rank has completed before starting the next round of writes;
in the current example, the output directly aliases the receiving area, and consecutive performance tests do not perform extra output copying or intermediate consumption.
512 is the algorithm selection threshold of the example, and does not represent a verified performance crossover under all EPs and topologies.

### Core Splitting and Blocking

- `blockNum` takes `PlatformAscendCManager::GetInstance()->GetCoreNumAic()`; the AIC side does not execute computation.
  All AIVs complete quantization stepping by token, and each token is quantized only once.
- Direct sending, rearrangement, and AllToAllV use `GetBlockIdx()` as the worker ID and
  `GetBlockNum()*GetSubBlockNum()` as the number of workers W; all AIVs participate in quantization and necessary synchronization, and the actual number of sending tasks can be smaller than W.
- The rearrangement evenly splits the S valid sending rows, and worker w is responsible for `[floor(S*w/W),floor(S*(w+1)/W))`.
  Direct assigns consecutive-row tasks within a target following the group-interleaved destination order: non-empty targets get at least one task,
  heavy targets can be handled by multiple workers, but each row has only one writer.
- AllToAllV separates the per-target, per-round windows from single communication blocks: a window contains at most
  `commInterval*ceil(W/R)` blocks of `commBlockM` rows, and no more than M rows. The task index modulo R selects the target and
  division by R selects the row block; workers claim tasks with a stride of W, and there is no extra barrier between rounds.
- `commBlockM` limits the number of rows of 2D tiles; actual tiles are also constrained by the column counts of the fields and the UB capacity; increasing it or `commInterval` does not guarantee a speedup.

GM→UB and UB→GM directly reuse the `CopyGm2Ub` / `CopyUb2Gm` of CATLASS,
transferring data according to `TileM × TileN` and the corresponding layouts, preserving the precise writes of unaligned hidden, UB row padding, and tail blocks.
Communication data is not additionally padded; the `TileRemoteCopy` path of AllToAllV remains unchanged.

The blocks shared by direct sending and rearrangement load the tokens in the input that are consecutive and belong to the current target rank and worker interval
into the existing 2D X tile through one CATLASS `CopyGm2Ub`; non-consecutive tokens are still gathered separately.
Preloading does not cross the tile capacity or the worker interval, the metadata is still processed in the original token order,
and `FlushX` still sends when the original tile row count or the end of the target interval is reached, without adding sending thresholds or synchronization.
Routing, top-k indices, weights, and scales are still read from GM on demand, and no extra input metadata cache is allocated.

### Implementation Components

| Component | Responsibility |
|---|---|
| `Ascend950DispatchConfig` / `Ascend950DispatchDirectConfig` | Configures field types, RowMajor layouts, tile copies, and kernel/device types |
| `Ascend950Dispatch` / `Ascend950DispatchDirect` | Parameter conversion, stage orchestration, and synchronization |
| `BlockCommSchedulerDispatch` | Group-aware destination order, communication rounds, and block task scheduling |
| `CommBlockDispatch` | UB buffering, token gathering, metadata conversion, blocked transfer, and output copying |
| `CopyGm2Ub` / `CopyUb2Gm` / `TileRemoteCopy<Put,Mte>` | GM↔UB directly reuses CATLASS, and remote tile transfer reuses CATCCOS |
| `BlockQuantizeBf16Int8` | Independent per-token dynamic quantization interface |

The field template parameters are, in order, `ElementToken=int8_t`, `ElementScale=float`,
`ElementTopkIdx=int64_t`, `ElementTopkW=float`, and `ElementIdx=int32_t`.
`ElementToken` represents the communication/output type, and the original input is BF16.

The quantization interface is located in `include/catccos/comm/block/block_quantize.hpp`:

```cpp
BlockQuantizeBf16Int8 quantize;
quantize(resource, input, output, scales, rows, hidden, aicoreIdx, aicoreNum);
```

Quantization first computes the FP32 `amax=max(abs(x))`, `multiplier=127/amax`, and
`scale=1/multiplier`, and then converts FP32→INT32 (RINT)→FP16 (ROUND, dequantization factor 1)→INT8 (TRUNC).
The interface uses the caller's UB and event ID0, without built-in cross-core synchronization; after returning, the write-back of this worker is complete, and synchronization must be established before other workers consume the data.

## Build and Accuracy Test

The following commands are all executed in the **CATCCOS repository root directory**. Prepare the CANN/Bisheng, SHMEM, and Python 3 environments for Ascend 950PR&950DT products;
the build script calls the repository `examples/utils/setup.sh` to configure dependencies.

```bash
bash examples/ascend950_dispatch/scripts/build.sh

# 8-card function test
bash examples/ascend950_dispatch/scripts/run.sh 0,1,2,3,4,5,6,7

# 16-card function test
bash examples/ascend950_dispatch/scripts/run.sh \
  0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

`run.sh` reads `scripts/test_shapes.csv` line by line, calls `get_data.py` to generate inputs/goldens,
launches the native program of each rank, and then `verify.py` verifies the five classes of outputs.
Data is written to `examples/ascend950_dispatch/out/`, and the next shape replaces the binary test data in that directory.

### Custom Shapes and Verification

The columns of `scripts/test_shapes.csv` are as follows; modifying or adding rows adjusts the function test shapes:

| Column | Meaning |
|---|---|
| `M` | Number of input tokens per rank |
| `K` | Hidden dimension H |
| `group_size` | Number of ranks per group |
| `top_k` | Number of expert slots per token, T |
| `experts_per_rank` | Number of experts per rank; the total number of experts is R multiplied by this value |
| `comm_block_m` | Maximum number of rows of the communication block / UB tile |
| `comm_interval` | Number of blocks per window per round in the rearrangement path |
| `route_mode` | Optional: `balanced` (default), `duplicate` (the same token hits multiple experts on the same rank), `skewed` (destinations concentrated in the first group, with zero reception on other ranks) |

Function shapes cover BS=1, 2, 4, 8, 12, 16, 20, 24, 28, and 32, as well as unaligned hidden, the 511/512/513 algorithm switching boundaries, and unbalanced routing.
`recv_x`, `recv_topk_idx`, `recv_topk_weights`, and `recv_src_idx` are verified bit by bit;
`recv_x_scales` uses an FP32 relative error of `1e-5` and an absolute error of 0, and the scale of all-zero inputs must be 0.

The generator uses deterministic routing:

```text
dstRank     = (srcRank + tokenIdx + topkSlot) % R
localExpert = (3*tokenIdx + topkSlot) % expertsPerRank
expertId    = dstRank*expertsPerRank + localExpert
```

This is the default `balanced` mode: under the T≤R constraint, one token hits T different ranks; after global accumulation, each rank receives exactly M*T rows.
The `duplicate` mode routes adjacent top-k slots to the same rank to verify deduplicated sending; the `skewed` mode hits only the ranks of the first group to verify hotspots and zero reception. The mask, counts, prefix, and golden of each mode are generated from the same routing.

The parameter order of the native program is:

```text
ascend950_dispatch rank_size rank_id ip_port num_tokens hidden group_size top_k
                   experts_per_rank comm_interval comm_block_m data_path
                   [device_id_list] [warmup_iterations performance_iterations]
```

The parameter order of `get_data.py` is `rank_size num_tokens hidden group_size top_k experts_per_rank data_dir`;
the parameters of `verify.py` are `data_dir rank`. The function and performance scripts organize these calls, and the C++ code does not generate test data.

## Performance Test

### Test Scenarios

`scripts/run_perf.py` uses `msprof` to profile the native binary of this example, without calling the MoE operators of other frameworks.

| Configuration | Value |
|---|---|
| Machine / EP | Single machine; the number of ranks is specified by `--ep`, default 16; the same number of available devices is required |
| group | `--group-size` specifies the number of ranks per group, default 4; it must divide EP, and the device order should match the actual topology |
| Number of experts / topK | 384 experts in total, with `384 / EP` automatically assigned per rank; topK=8 |
| hidden / Data type | H=3584; BF16 input, INT8 communication and output |
| token per rank | Default 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, and 256, 13 groups in total; can be specified with `--tprs` |
| kernel | The default 13 groups all satisfy M<512 and use Direct; a custom M still selects the kernel through the 512 threshold in main |
| Default iterations | 100 times, with no extra warmup |
| Default communication configuration | `comm_block_m=2`, `comm_interval=1`; Direct does not use the latter for scheduling |

Performance inputs reuse the balanced routing of `get_data.py`. Input generation is not timed, performance runs do not perform accuracy verification, and the function test should pass first.
The default performance shapes are centrally defined in `TOKENS` of `run_perf.py`, independent of the function test CSV, and not bound to EP.
Currently topK=8 and the number of experts is 384 are fixed, requiring `8 <= EP <= 128` and EP dividing 384.
`--experts-per-rank` can be passed explicitly, but it must satisfy `EP * experts_per_rank = 384`.

### Running and Summarizing

The following commands are all executed in the CATCCOS repository root directory, and results are saved under `./tmp/` inside the project.
Complete the build first, load the matching CANN environment and SHMEM environment in the running terminal, and confirm that `msprof` is in PATH:

```bash
source 3rdparty/shmem/install/set_env.sh

python3 examples/ascend950_dispatch/scripts/run_perf.py run \
  --ep 16 \
  --output ./tmp/dispatch_perf_run01
```

The script automatically launches EP ranks and does not need a host configuration file. When `--devices` is not passed, devices `0,...,EP-1` are used;
when passed, it must contain EP unique devices. Every consecutive `group_size` logical ranks should correspond to one real group.
The initialization address defaults to `tcp://127.0.0.1:27029`, and `--master` can modify the address/port.
`--iters` must be at least 100; `--comm-block-m` can adjust the tile row count; `--timeout` defaults to 1800 seconds per shape.

For example, EP12, 3 groups, and 32 experts per rank, testing the default 13 groups of shapes:

```bash
python3 examples/ascend950_dispatch/scripts/run_perf.py run \
  --ep 12 \
  --devices 0,1,2,3,4,5,6,7,8,9,10,11 \
  --group-size 4 \
  --comm-block-m 2 \
  --output ./tmp/dispatch_perf_ep12_run01
```

The device list is only an example and must be replaced with 12 healthy cards arranged as 3 complete real groups.
Adding `--tprs 256` tests only BS=256; for EP8, use `--ep 8` in the same way, with 48 experts automatically assigned per rank.
Only test parameters are adjusted here; no kernel modification or recompilation is needed.

The `node_0` under the output directory must not exist; use a new output directory for repeated runs to avoid mixing in existing traces.
Each shape saves `rank_*.log`, profiler traces, and `samples_rank_*.json`; after completion, it generates
`./tmp/dispatch_perf_run01/performance.csv`; the result of the preceding EP12 command is
`./tmp/dispatch_perf_ep12_run01/performance.csv`.

Re-summarize from the saved sampling results:

```bash
# EP16
python3 examples/ascend950_dispatch/scripts/run_perf.py summarize \
  ./tmp/dispatch_perf_run01 --output ./tmp/dispatch_perf_run01/performance.csv

# EP12
python3 examples/ascend950_dispatch/scripts/run_perf.py summarize \
  ./tmp/dispatch_perf_ep12_run01 --output ./tmp/dispatch_perf_ep12_run01/performance.csv
```

Summarization reads the actual EP and the shapes selected this time from the sampling JSONs, so `--ep` does not need to be specified again.
Multiple collection directories can be accepted, but they must not contain duplicate ranks/shapes, and must cover all shapes of this run and ranks `0,...,EP-1`.
Results with different EPs, device mappings, or communication parameters must not be mixed in summarization; the sampling JSONs of the old EP16 version can still be summarized by the default 13 groups of shapes.
`--binary` can specify the path of the native program, defaulting to `build/bin/ascend950_dispatch`.

### Sampling Rules

1. Read `Task Duration(us)` from `op_summary*.csv`, match dispatch tasks by name/type,
   exclude `AI_CPU`, `N/A`, and `HCCL` records, and do not use `MIX_AIV` as the only filter condition.
2. Each rank must have exactly one matching export file, and the task count must equal iters exactly; the last 100 durations are taken.
   With the default iters=100, the first execution is included; for example, with iters=110, only the last 100 are counted.
3. Each rank sorts its 100 durations in ascending order, takes the fastest 70, and computes the arithmetic mean; then the means of the EP ranks are averaged as the final average duration.
   p50/p95/p99 are computed with linear interpolation over the 70 samples selected by each rank (EP * 70 samples in total).
   This is the rule of independently removing the 30 slow samples per rank; it does not represent the completion latency of the whole Dispatch round, nor the sum of the durations of all ranks.
4. The duration covers the quantization, routing/gathering, communication, and synchronization of the selected kernel; the rearrangement path also includes the GM rearrangement.
   When an independent output buffer is used, the Complete copy inside the kernel is also within the timing range.
5. It excludes host data generation, SHMEM initialization, or compilation time; no extra all_reduce or compute load is inserted between iterations.
   The caches and preceding load conditions of different test frameworks need to be aligned separately.

`op_summary*.csv` supports comma or Tab separation. If `No op_summary*.csv found` is reported,
check the `rank_*.log` of that shape and the profiler exports in the corresponding `rank_*` directory;
if `got []` is reported, an export file was found but no matching records; check the header, the actual operator name, and `--op-pattern`,
and do not conclude that the operator execution failed based on this error alone.

If the name differs, a regular expression can be specified with `--op-pattern`. The script reports an error when the CSV is missing, the task count does not match, or the sampling is invalid,
and does not fall back to host timing; if msprof does not export the CSV automatically, complete the export first according to the tool version in use.
When locating run errors, check the corresponding `node_0/tprs_<M>/rank_<r>.log`.

### Result Fields and Bandwidth Calculation

The header keeps the following order. Unit conventions: **KB=1024 B, MB=1024² B, GB=1024³ B**.

| Data item | Unit / Meaning |
|---|---|
| OP | `CATCCOS Dispatch BF16-INT8` |
| token per rank | Number of input tokens M per rank |
| EP | Actual number of ranks specified by `--ep` |
| p50_us | 50% percentile after summarizing the fastest 70 samples of each of the EP ranks, μs |
| p95_us | 95% percentile after summarizing the fastest 70 samples of each of the EP ranks, μs |
| p99_us | 99% percentile after summarizing the fastest 70 samples of each of the EP ranks, μs |
| Data volume KB | Logical INT8 payload per rank `M*3584*8*1 / 1024` |
| Average duration | Mean of the fastest 70 samples per rank, then averaged over the EP rank means, μs |
| Algorithm bandwidth | `Data volume B * 1,000,000 / Average duration / 1024³`, GB/s |
| Bandwidth utilization | `Algorithm bandwidth / 196 * 100`, percentage; not forcibly truncated to 100% |

At BS=32, the logical payload is 917,504 B, that is, 896 KB. `1,000,000` is only for converting microseconds to seconds.
The 196 baseline is interpreted in binary GB/s; if the decimal hardware nominal bandwidth is used, convert the units first.

The logical payload includes local routing, is not multiplied by EP, and does not include the scale, top-k indices/weights, srcIdx, or control overhead.
Therefore, the "bandwidth utilization" is **the ratio of the agreed logical payload to 196 GB/s**, not the cross-group protocol bandwidth utilization,
nor the physical link occupancy; the 196 reference value is not automatically adjusted with EP, and data of different EPs must not be converted into EP16 performance.
When real routing has multiple experts hitting the same rank, the actual traffic should be computed separately according to the deduplicated sending count.
When comparing different implementations, besides shapes, the routing, deduplication semantics, quantization types, output layouts, and timing ranges must also be aligned.

## File Index

| File | Responsibility |
|---|---|
| `main.cpp` | Loads inputs, SHMEM allocation, algorithm selection, launching, and output saving |
| `ascend950_dispatch_host.h` | Type definitions, shape checks, binary read/write, and device memory management |
| `ascend950_dispatch_device.h` | Device configurations of the two kernels |
| `scripts/build.sh` / `scripts/run.sh` | Build and multi-rank accuracy test |
| `scripts/get_data.py` | Input and golden generation, including a CPU quantization reference |
| `scripts/verify.py` | Accuracy verification of the five classes of outputs |
| `scripts/run_perf.py` | Performance profiling and CSV summarization |
| `scripts/test_shapes.csv` | Function test shape list |

The core implementation is located in `include/catccos/comm/kernel/ascend950_dispatch.hpp`,
`ascend950_dispatch_direct.hpp`, and, under `include/catccos/comm/block/`,
in `comm_block_dispatch.hpp`, `comm_block_scheduler_dispatch.hpp`, and `block_quantize.hpp`.
