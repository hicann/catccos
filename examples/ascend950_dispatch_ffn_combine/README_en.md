# `ascend950_dispatch_ffn_combine` Sample

This sample completes the routing, dispatch, two-stage FFN, combine, and unpermute of MoE on Ascend 950PR&950DT products. The operator inputs and outputs are BF16, and the two matrix multiplications of the FFN use E4M3 data with E8M0 block scales.

The main execution flow is as follows:

```text
BF16 tokens
  -> moe_init_routing_v2
  -> per-token MXFP8 quant + packed dispatch
  -> MXFP8 GMM1
  -> SwiGLU + dynamic MXFP8 quant
  -> MXFP8 GMM2
  -> BF16 combine
  -> moe_token_unpermute
  -> BF16 output
```

## Directory Structure

```text
ascend950_dispatch_ffn_combine/
├── CMakeLists.txt
├── README.md
├── ascend950_dispatch_ffn_combine_device.h
├── ascend950_dispatch_ffn_combine_host.h
├── main.cpp
└── scripts/
    ├── build.sh
    ├── run.sh
    └── test_shapes.csv
```

## Environment Preparation

- NPU for Ascend 950PR&950DT products, with available drivers and CANN environment.
- Repository dependencies are initialized, and CATLASS and ACLSHMEM are built and installed.
- `3rdparty/shmem/install/set_env.sh` exists and can be loaded normally.
- Python 3 has PyTorch, NumPy, and SciPy installed; when `torch_npu` is installed, the NPU is used to generate goldens; otherwise it automatically falls back to the CPU.

## Build

Execute in the repository root directory:

```bash
cd examples/ascend950_dispatch_ffn_combine
bash scripts/build.sh
```

The executable is generated at:

```text
build/bin/ascend950_dispatch_ffn_combine
```

## Running and Accuracy Verification

```bash
bash scripts/run.sh <device_id_list> [expert_num]
```

Parameter description:

| Parameter | Description | Default value |
|---|---|---|
| `device_id_list` | Comma-separated NPU numbers, which also determines the number of ranks | Required |
| `expert_num` | Global number of experts, which must be divisible by the number of ranks | `16` |

For example, running on cards 0 and 1:

```bash
bash scripts/run.sh 0,1 16
```

The script reads `scripts/test_shapes.csv` in sequence, generates input and golden data, launches one rank per card, and verifies the output of each rank. All cases should display `PASS` in the logs.

Run parameters can be adjusted through environment variables:

| Environment variable | Description | Default value |
|---|---|---|
| `TOPK` | Number of experts selected per token | `6` |
| `GMM1_M_TILE` | M-dimension tile of GMM1; optional `128` or `256` | `128` |
| `ROUTING_MODE` | Routing data mode; optional `random` or `balanced` | `random` |
| `CSV_FILE` | Custom shape CSV file | `scripts/test_shapes.csv` |
| `EXEC_BIN` | Custom executable path | `build/bin/ascend950_dispatch_ffn_combine` |
| `IPPORT` | ACLSHMEM communication address | `tcp://127.0.0.1:27008` |

Example: run on four cards with balanced routing and M tile 256:

```bash
ROUTING_MODE=balanced GMM1_M_TILE=256 bash scripts/run.sh 0,1,2,3 16
```

## Configuring Test Shapes

`scripts/test_shapes.csv` uses the following format:

```csv
M,K,N
4,7168,4096
64,7168,4096
256,7168,1024
512,7168,4096
```

The current MXFP8 implementation requires:

- `M`, `K`, and `N` are all positive integers.
- `K` is divisible by `256`.
- `N` is divisible by `512`.
- `expert_num >= TOPK`, and `expert_num` is divisible by the number of ranks.
- `device_id_list` contains at most 8 cards.

## Outputs

Test data and results are written to the `output/` directory of the current sample. The main files include:

- `output_<rank>.bin`: Operator output.
- `out_gather_combine_<rank>.bin`: Golden output.
- `verify_<rank>.log`: Per-rank accuracy verification log.

If any rank fails to execute, the output files are incomplete, or the accuracy verification does not show `PASS`, `run.sh` returns a non-zero status.

## PyTorch Eager Integration

In an environment with CANN and torch_npu installed, build the PyTorch binding for Ascend 950PR&950DT products from the repository root directory.

```bash
source examples/utils/setup.sh -soc_type Ascend950
cmake -S . -B build-torch -DCATLASS_BISHENG_ARCH=a5 -DCATCCOS_TORCH_EXTENSION=ON   -DCATCCOS_BUILD_TESTS=OFF -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build-torch --target catccos_torch -j8
export LD_LIBRARY_PATH="$PWD/build-torch/lib:$LD_LIBRARY_PATH"
```

Each rank uses one process, selects the NPU first, and then calls init, forward, and finalize in the same order.

```python
import torch
import torch_npu

torch.npu.set_device(device_id)
torch.ops.load_library("build-torch/lib/libcatccos_torch.so")
torch.ops.catccos.init(rank, world_size, 2 * 1024**3, "tcp://host:port")
y = torch.ops.catccos.ascend950_dispatch_ffn_combine(x, expert_idx, gate_weight, w1, w1_scale, w2, w2_scale)
torch.ops.catccos.finalize()
```

All tensors must be located on the NPU selected by init, with contiguous strides and `ACL_FORMAT_ND` storage.
`x` and `y` are BF16 `[M,K]`; global expert IDs (int32, distinct within each row) and gate (float32) are `[M,TopK]`.
`w1` and `w2` are E4M3 `[localExperts,N,K]` and `[localExperts,K,N/2]`,
with corresponding E8M0 scales `[localExperts,N,K/32]` and `[localExperts,K,N/64]`.
M>0, K is a multiple of 256, and N is a multiple of 512. Call sequentially within the same process, and coordinate finalize across ranks.
