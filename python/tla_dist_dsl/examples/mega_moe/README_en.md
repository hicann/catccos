# DeepEP MegaMoE DSL

This directory contains the operator implementation, configuration, run entry points, and verification tools for A8W4 decode and prefill.
The sample uses FP8 E4M3 inputs, FP4 E2M1 weights, E8M0 scales, and no shared experts,
with MTE/SHMEM, TopkWeightsPrefetch=false, and COMBINE_NO_QUANT.
The complete pipeline is executed in one MIX kernel launch.

| Actual tokens per card | GMM1 weight column layout | Dispatch | Combine row buffer |
| --- | --- | --- | --- |
| `1 <= B <= 256`, `world <= 8` | `[gate128, up128]`, with one physical N256 projection per pair | Located and transferred by the prefix of the source rank as contiguous rows | 6 slots |
| `B > 256` | `[gate \| up]`, executing the gate and up projections separately | Polling peer quotas | 2 slots |

The default wave budget of decode is `ceil_div(2 * AIC core count, ceil_div(intermediate, 128))`.
After the local packing completes, the source rank sends the routing directly, and then publishes the count with an epoch by source rank.
Each receiver can Dispatch after checking the epoch of the count. After Combine completes, the ranks handshake again and execute Unpermute.

When calling the kernel directly, import `prepare_gmm1_weights` from `examples.mega_moe.weights`, and call
`prepare_gmm1_weights(weights, scales, layout)` before launch to convert the normal NZ weights and scales into the layout of the current batch.
On first use, clear the valid slots of count and `rank_sync`.
All ranks use the same layout and launch order; when launching consecutively with the same layout, count and `rank_sync` are preserved.
Reinitialize the symmetric workspace when switching layouts.

| File | Responsibility |
| --- | --- |
| `mega_moe.py` | Complete kernel, tensor parameter order, offline IR, and command-line entry |
| `prepare.py` / `dispatch.py` / `communication.py` | Pack, Route, Count/Prefix, Dispatch, and AIV1 communication scheduling |
| `compute.py` / `gmm.py` / `weight_prologue.py` | GMM1/2, weight expansion, and the L1/L0 pipeline |
| `weights.py` | Prepares GMM1 weights and scales before launch |
| `activation.py` / `combine.py` | SwiGLU/MX quantization, Combine, and Unpermute |
| `layouts.py` / `policy.py` / `constants.py` | Layouts, host buffer configuration, and constants |
| `schedule.py` / `protocol.py` | Core splitting and synchronization protocols |

The verification and test entry points are as follows.

- The pytest cases of MegaMoE are located in [tests/](../../tests/), with file names starting with `test_mega_moe`.
- [Verification tools](validation/): input construction, CPU numerical reference, and result checking
- Run artifacts and caches: `artifacts/deepep_mega_moe/`, ignored by Git

Run from the configured CANN/DSL environment of `python/tla_dist_dsl`:

```bash
# Offline entry, without initializing the NPU.
python -m examples.mega_moe.mega_moe --help
python -m examples.mega_moe.mega_moe --dump-tlair
```

Directly importing the kernel does not load the verification tools. `dump_tlair`, `_fake_args`, and the run entry load
`examples.mega_moe.validation` on demand; the production device stage does not depend on the test package.

## Accuracy Verification of the Eight-Card Operator with the DeepSeek V4 Pro Configuration

On a single machine with 8 Ascend 950 cards, verify the accuracy of the A8W4 routed expert operator with synthetic inputs and weights.
The model configuration uses hidden dimension 7168, expert intermediate dimension 3072, 384 routed experts, Top-K of 6,
and a SwiGLU clamp of 10. Evenly split across 8 cards, each card has 48 routed experts. Whole-model accuracy requires separately loading the official
checkpoint and covering the shared experts. [DeepSeek V4 Pro official configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json)

The accuracy entry generates FP8 inputs, FP4 expert weights, E8M0 scales, routing indices, and weights according to the rules of the DeepEP MegaMoE benchmark through `reference.make_inputs()`. The default seed is `20260922`,
and `balanced` routing is used by default. With the same seed, model shapes, tokens per card, EP count, and routing mode,
the first-round data is the same as DeepEP, and the DSL converts the weights into the NZ layout required by the device.
Subsequent iterations increment the seed by 1.

After completing dependency installation and the build, run from `python/tla_dist_dsl`. The following command uses 256 tokens per card
and random routing.
[Dependency installation and build](../../README.md#dependencies-and-build)

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 \
  -m examples.mega_moe.mega_moe \
  --hidden 7168 --intermediate 3072 \
  --experts-per-rank 48 --topk 6 --clamp-limit 10 \
  --tokens 256 --repeat 1 --pattern random
```

In each iteration, the final output is independently computed on the CPU with the same batch of raw inputs, routing, and weights, and compared with
all valid tokens of each rank. According to the rules of DeepEP MegaMoE, all values must be finite; at most 5% of elements may have a
mixed error greater than 0.01, and the upper limit of the mixed error of a single element is 0.1. Quantization bytes, cross-card
Combine write-back, Unpermute, and sentinels still have independent stage checks.
The pass condition is that the command exit code is `0` and ranks 0–7 all print `passed=True`.
Use `--tokens 1` to cover the small token count, `--tokens 257` to cover the prefill switching point,
and `--pattern skewed` to cover skewed routing.

## EP8 Performance Test

The following is the performance comparison between the DeepEP C++ baseline and the catccos DSL under EP8. The time reduction is computed as `(1 − catccos time / DeepEP time) × 100%`.

| Tokens per card | DeepEP (µs) | catccos (µs) |  Time reduction |
| ---: | ---: | ---: | ---: |
| 1 | 154.95 | 140.12 | 9.57% |
| 64 | 898.75 | 873.49 | 2.81% |
| 128 | 931.13 | 904.27 | 2.88% |
| 256 | 967.91 | 940.44 | 2.84% |
| 257 | 902.00 | 885.26 | 1.86% |
| 512 | 958.93 | 941.31 | 1.84% |
| 1024 | 1293.17 | 1264.05 | 2.25% |
| 2048 | 2315.93 | 2292.90 | 0.99% |
| 4096 | 4460.41 | 4333.91 | 2.84% |

- **Hardware and software**  A single machine with 8 Ascend 950DT cards, EP=8, with 1 rank and 32 AICs per card.
  CANN 9.2.0, PyTorch 2.10.0, torch_npu 2.10.0.post7.
- **Model and inputs**  H=7168, I=3072, 384 routed experts (48 per card), Top-K=6,
  no shared experts, and no SwiGLU clamp. A8W4 is used, with FP8 E4M3 inputs and FP4 E2M1 weights,
  both using E8M0 scales, and BF16 output. Each implementation uses the same synthetic inputs, weights, and normalized
  Top-K weights (seed=2026), with deterministic balanced routing prioritized by rank.
- **Timing**  Both versions warm up for 5 rounds after compilation, weight packing, and host copies complete, and then execute `exp` 20 times on a
  `100000 × 30000` FP32 tensor to align the device queue. The NPU profiler is used to collect the fused kernel durations from Pack to Unpermute over 30 rounds.
  The last 15 rounds are taken, and for each round the maximum duration of the 8 ranks is taken; these 15 values are then averaged.
