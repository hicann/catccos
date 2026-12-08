# MxQuant + AllGather Fusion Operator Sample

Dynamically quantizes the BF16 input with MX quantization, and broadcasts the quantized data and MxScale to all ranks through IPC AllGather.

## Supported Quantization Formats

| Format | ElementOutput type | PACK_RATIO | target_emax | Build macro |
|------|-------------------|------------|-------------|--------|
| MXFP8 E4M3 | `float8_e4m3_t` | 1 | 8 | `MX_QUANT_DTYPE=0` |
| MXFP8 E5M2 | `float8_e5m2_t` | 1 | 15 | `MX_QUANT_DTYPE=1` |
| MXFP4 E2M1 | `float4_e2m1x2_t` | 2 | 2 | `MX_QUANT_DTYPE=2` |
| MXFP4 E1M2 | `float4_e1m2x2_t` | 2 | 0 | `MX_QUANT_DTYPE=3` |

## Build

Build all formats:

```bash
cmake --build build
```

Build a specified format:

```bash
cmake --build build --target ascend950_mx_quant_allgather              # fp8_e4m3 (default)
cmake --build build --target ascend950_mx_quant_allgather_e5m2         # fp8_e5m2
cmake --build build --target ascend950_mx_quant_allgather_fp4_e2m1     # fp4_e2m1
cmake --build build --target ascend950_mx_quant_allgather_fp4_e1m2     # fp4_e1m2
```

Build artifacts are located in the `build/bin/` directory.

## Test

### Run Script

```bash
# Usage: bash scripts/run.sh <device_id_list> [dtype]

# Test fp8_e4m3 (default)
bash scripts/run.sh 0,1

# Test fp8_e5m2
bash scripts/run.sh 0,1 fp8_e5m2

# Test fp4_e2m1
bash scripts/run.sh 0,1 fp4_e2m1

# Test fp4_e1m2
bash scripts/run.sh 0,1 fp4_e1m2
```

`run.sh` automatically selects the corresponding binary according to dtype.

### Manual Run

```bash
# 1. Generate golden data
python3 examples/utils/gen_mx_quant_allgather_data.py \
    --rankSize 2 -m 512 -n 512 -k 1 \
    --block_size 32 --dtype fp8_e4m3 --data_dir ./out

# 2. Multi-process launch (using 2 cards as an example)
EXEC_BIN=build/bin/ascend950_mx_quant_allgather
IPPORT="tcp://127.0.0.1:8789"
${EXEC_BIN} 2 0 ${IPPORT} 512 512 1 ./out 0,1 &
${EXEC_BIN} 2 1 ${IPPORT} 512 512 1 ./out 0,1 &
wait

# 3. Verify the result
python3 -c "
import numpy as np
a = np.fromfile('./out/rank_0_output.bin', dtype=np.uint8)
b = np.fromfile('./out/rank_0_golden.bin', dtype=np.uint8)
diff = np.where(a != b)[0]
print(f'quant: {\"PASS\" if len(diff)==0 else \"FAIL\"} ({len(a)-len(diff)}/{len(a)} matched)')
"
```

### Test Case Configuration

Test shapes are defined in `scripts/test_shapes.csv`, in the format:

```
M,K,N
512,1,512
1024,1,1024
```

## Architecture Overview

```
┌──────────────────────────────────────────────────────────┐
│  Kernel: MxQuantAllGather                                │
│                                                          │
│  Subcore 1 (Quant)          Subcore 0 (Comm)             │
│  ┌──────────────────┐       ┌──────────────────────┐     │
│  │ CommBlockMxQuant  │──────▶│ BlockAllGather       │     │
│  │ bf16 → fp8/fp4   │ IPC   │ (quant data copy)    │     │
│  │ + MxScale (E8M0) │ sync  │                      │     │
│  │                  │──────▶│ BlockScaleGather     │     │
│  │                  │       │ (scale data copy)    │     │
│  └──────────────────┘       └──────────────────────┘     │
│                                                          │
│  Sync: aclshmem_fence() + aclshmemx_signal_op()         │
│  Backpressure: aclshmem_signal_wait_until()              │
└──────────────────────────────────────────────────────────┘
```
