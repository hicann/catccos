# Dispatch-FFN-Combine Sample Description

This sample is used to verify the `dispatch + FFN + combine` fusion flow in MoE scenarios. The overall operator flow includes:

```text
Raw token input
    -> moe_init_routing_v2
    -> AllToAllV_GMM
    -> Swiglu
    -> GMM_AllToAllV
    -> MoeTokenUnpermute
    -> Final combine output
```

Where:

- `moe_init_routing_v2`: Expands and rearranges tokens according to the expert routing results, and generates metadata such as `expandedRowIdx` and `tokensPerExpert`.
- `AllToAllV_GMM`: Completes token communication after dispatch and executes the first GroupedMatMul.
- `Swiglu`: Performs Swiglu activation on the output of the first FFN stage.
- `GMM_AllToAllV`: Executes the second GroupedMatMul and returns the results along the reverse path of dispatch.
- `MoeTokenUnpermute`: Aggregates the `M * topK` expanded tokens back into the original `M` tokens according to `expandedRowIdx` and `probs`.

---

# Usage

## 1. Build the project

Enter the sample directory and run the build script:

```bash
cd examples/dispatch_ffn_combine
bash scripts/build.sh
```

After the build completes, the executable and operator-related artifacts are generated in the corresponding `build` directory.

If the build fails, first confirm that the CANN environment variables have been loaded correctly:

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

Also confirm whether environment variables such as `ASCEND_HOME_PATH`, `LD_LIBRARY_PATH`, and `PYTHONPATH` are correct.

---

## 2. Run the Dispatch-FFN-Combine Sample Program

Run the run script in the sample directory:

```bash
bash scripts/run.sh <device_list>
```

### Parameter Description

| Parameter | Meaning | Description |
|---|---|---|
| `device_list` | List of NPU devices used | Multiple device IDs are separated by commas (English), for example `0,1` and `0,1,2,3,4,5,6,7` |

`ep_size` and `expert_num` are no longer passed through the command line, and are uniformly configured inside the run script or configuration file. When running with a different number of cards, you only need to modify `device_list`.

Example: Use the 6th and 7th NPU devices to run the 2-card scenario:

```bash
bash scripts/run.sh 6,7
```

Example: Use the 0th to 7th NPU devices to run the 8-card scenario:

```bash
bash scripts/run.sh 0,1,2,3,4,5,6,7
```

---

# Configure the Compute Scale

Matrix shape parameters can be set in the configuration file:

```bash
scripts/test_shapes.csv
```

This file configures the main shape parameters of the test cases:

| Parameter | Meaning |
|---|---|
| `M` | Number of original tokens |
| `K` | Input hidden size |
| `N` | Output dimension of the first FFN stage, usually becoming `N / 2` after Swiglu |

After modifying `scripts/test_shapes.csv`, rerun:

```bash
bash scripts/run.sh <device_list>
```

If the shapes, number of experts, topK, or EP configuration changes, it is recommended to clear the old test data in sync, avoiding reading the input files generated in the previous round.

---

# Data Generation and Input/Output

The run script usually completes the following steps:

```text
1. Generate input data according to scripts/test_shapes.csv
2. Generate local input token, expert index, probs, weight, and other files for each rank
3. Launch the multi-card operator run
4. Dump the actual output of each rank
5. Compare accuracy against the golden output
```

Typical inputs include:

| Data | Meaning |
|---|---|
| `in_routing_matrix_a_{rank}.bin` | Raw token input of the current rank |
| `in_gmm_matrix_b_{rank}.bin` / `in_gmm_matrix_b2_{rank}.bin` | Weights of the two GMM stages of the FFN |
| `in_routing_expert_idx_{rank}.bin` | topK expert routing result of each token |
| `in_gather_gate_weight_{rank}.bin` | Combine weight of the topK experts corresponding to each token |

Typical outputs include:

| Data | Meaning |
|---|---|
| `output_{rank}.bin` | Final combine output of the current rank |
| `golden_output_{rank}.bin` | CPU or PyTorch reference result |
| `real_scatter_index_{rank}.bin` | Expanded row index actually used at runtime, commonly used for debugging unpermute |

The concrete file names follow the current `scripts/run.sh` and data generation scripts.

---

# Operator Flow Description

## 1. Routing Stage

`moe_init_routing_v2` expands the original input tokens into `M * topK` tokens according to `expert_idx`, and rearranges them in expert / rank order.

This stage generates:

```text
symmetricA       : Token data after routing
expandedRowIdx   : Mapping from expanded tokens to the original token/topK slots
tokensPerExpert  : Number of tokens each rank sends to each expert
```

`expandedRowIdx` is used in the final `MoeTokenUnpermute` stage to aggregate the expanded `M * topK` tokens back into the original `M` tokens.

---

## 2. AllToAllV_GMM Stage

This stage completes the cross-rank token transfer after dispatch and executes the first GroupedMatMul:

```text
A: [M * topK, K]
B: [K, N]
C: [M * topK, N]
```

The output is written to the intermediate workspace, serving as the input of the subsequent Swiglu.

---

## 3. Swiglu Stage

Swiglu performs activation computation on the output of the first GMM:

```text
Input : [M * topK, N]
Output : [M * topK, N / 2]
```

The Swiglu output serves as the input of the second GMM.

In the current implementation, Swiglu synchronizes with the GMMs before and after it through callbacks / cross-core flags:

```text
GMM1 AIC completes
    -> Notifies the Swiglu AIV to start

Swiglu AIV completes
    -> Notifies the GMM2 AIC to start
```

---

## 4. GMM_AllToAllV Stage

The second GMM executes:

```text
A: [M * topK, N / 2]
B: [N / 2, K]
C: [M * topK, K]
```

Then the token results are returned through the reverse path of AllToAllV.

The output of this stage is written to the symmetric workspace, used for the final unpermute.

---

## 5. MoeTokenUnpermute Stage

`MoeTokenUnpermute` uses:

```text
expandedRowIdx
probs
GMM2 output
```

to perform weighted aggregation:

```text
output[token] = sum_{i=0}^{topK-1} GMM2Output[expandedRowIdx[token, i]] * probs[token, i]
```

The final output shape is:

```text
[M, K]
```

---

# Workspace Description

In the current sample, the local workspace is managed uniformly by `WorkspaceInfo`, mainly including:

| Field | Description |
|---|---|
| `expandedRowIdx` | Expanded token mapping generated in the routing stage |
| `moeInitRoutingWorkspace` | Temporary workspace of the routing stage |
| `allToAllVGmmWorkspace` | Temporary workspace used by the first AllToAllV_GMM |
| `allToAllVGmmOut` | Output of the first GMM |
| `swigluOutput` | Swiglu output |
| `gmmAllToAllWorkspace` | Temporary workspace used by the second GMM_AllToAllV |

The symmetric workspace mainly includes:

| Field | Description |
|---|---|
| `symmetricA` | Token data after routing, also reused as the result after the GMM2 reverse return |
| `tokensPerExpert` | Global expert token statistics after allgather |
| `perTokenScale` | Reserved for quantization scenarios |

When allocating `gmWorkSpace` on the host side, the size must cover all local workspace fields in `WorkspaceInfo`.
When `rankSize` expands from 2 cards to 4 or 8 cards, the workspace grows linearly with the number of ranks. If the host-side allocation is insufficient, problems such as MTE out-of-bounds access, `aclrtMemcpy` errors, and abnormal accuracy of some ranks may occur.

---

# Accuracy Verification

After the run completes, the script compares the actual output with the golden output.

The common output format is as follows:

```text
Index | FP16 | FP32 | AbsErr | RelErr
...
error num: xxx
precision: xx.xxxxx
```

If the error is small, it usually belongs to FP16 / BF16 rounding errors; if an entire row has large errors, it is recommended to check the following first:

```text
1. Whether expandedRowIdx is correct
2. Whether probs is read correctly
3. Whether the GMM2 output is correct
4. Whether the workspace is out of bounds
5. Whether the input shape of unpermute is [M * topK, K]
6. Whether the final output shape is [M, K]
```

---

# Precautions and Troubleshooting Suggestions

## Scenario where gmA passes a null pointer

In the current dispatch-FFN-combine flow, the raw input `gmA` has already been transferred and rearranged into `symmetricA` in the `moe_init_routing_v2` stage. The subsequent `AllToAllV_GMM` actually uses the post-routing `symmetricA`, so `gmA` in `AllToAllVGMMSwigluImpl` can pass `nullptr`.

## unpermute input location

After the second `GMM_AllToAllV` executes, the results are returned to the symmetric workspace through the reverse AllToAllV. The current implementation reuses `symmetricA` to store the returned `[M * topK, K]` results, so the final `MoeTokenUnpermute` reads:

```cpp
workspaceInfo.symmetricA
```

as the input.

## Synchronized update after shape modification

The workspace size depends on the following parameters:

```text
M
topK
K
N
rankSize
expertNum
epSize
expertPerRank
```

After modifying `topK`, `M`, `K`, `N`, `expert_num`, or `ep_size`, the input data needs to be regenerated, and it is recommended to confirm the host-side workspace allocation size in sync.

## Multi-Card Run

In multi-card runs, the `ep_size` used inside the script should be consistent with the actual number of NPUs used, and `expert_num` must be divisible by `ep_size`. For example:

```text
2 cards: ep_size=2, expert_num=8
4 cards: ep_size=4, expert_num=8
8 cards: ep_size=8, expert_num=8
```

The current run script only receives `device_list` as its single input parameter, so when switching the number of cards, confirm that the `ep_size` and `expert_num` inside the script or configuration file are consistent with the target scenario. When `expert_num / ep_size` is too small or not evenly divisible, the distribution of some experts may not match the assumptions of the current test script or the operator.

---

# Recommended Run Flow

It is recommended to verify in the following order:

```bash
# 1. Build
cd examples/dispatch_ffn_combine
bash scripts/build.sh

# 2. Run the basic 2-card scenario
bash scripts/run.sh 6,7

# 3. Run the 4-card or 8-card scenario
bash scripts/run.sh 0,1,2,3
bash scripts/run.sh 0,1,2,3,4,5,6,7

# 4. Rerun after modifying scripts/test_shapes.csv
bash scripts/run.sh 0,1,2,3,4,5,6,7
```

When the 2-card, 4-card, and 8-card scenarios all pass the accuracy verification, the routing, dispatch, FFN, combine, and unpermute chain is basically correct.
