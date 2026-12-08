# MatmulReduceScatterShallowFusion

This sample is a migration template that calls SHMEM through the backbone `OperatorRegistry` / `CatccosOperator`. It supports Atlas A2 products, FP16, RowMajor A, and RowMajor/ColumnMajor B (transB=0/1).

Run it in a Bash shell with initialized conda in the repository root directory. For build dependencies and tool version requirements, see [Repository Environment Preparation](../../README_en.md). The Python environment needs mutually compatible `torch`, `torch_npu`, `numpy`, and `scipy` installed; dual-golden generation actually calls the NPU. The current verification environment is CANN 9.1.1, PyTorch/torch_npu 2.12.0, and the `zystorch` environment.

`setup.sh` initializes the repository submodules and, when needed, builds and loads SHMEM; the first run requires access to the submodule sources. If a SHMEM installation matching the submodule versions of this repository already exists, you can load its `install/set_env.sh` first, and the common setup reuses it. The following CANN default path can be changed to the local installation directory through `CANN_INSTALL_PATH`.

```bash
source "${CANN_INSTALL_PATH:-/usr/local/Ascend/ascend-toolkit}/set_env.sh"
conda activate zystorch
source examples/utils/setup.sh
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
python -c 'import torch, torch_npu, numpy, scipy'
bash examples/matmul_reduce_scatter_shallow_fusion/scripts/build.sh /tmp/catccos-build
run_root=$(mktemp -d /tmp/matmul_reduce_scatter_shallow_fusion.XXXXXX)
CATCCOS_SEED=2026 bash examples/matmul_reduce_scatter_shallow_fusion/scripts/run.sh 0,2 3 257 255 \
    /tmp/catccos-build/bin "$run_root/case"
```

`0,2` is an example of two devices; replace it with the device IDs available on the local machine that support SHMEM mutual access. The build directory should be empty or nonexistent on first use, and can later be shared by the four samples of this branch; after switching the source directory, the CANN/SHMEM installation, or switching to Ascend 950PR&950DT products, use a new directory instead to avoid reusing the old CMake cache. This sample targets Atlas A2 products, with the build target `dav-c220`. At runtime, keep the complete `bin` directory, which contains the executable and its dependent `libmatmul_reduce_scatter_shallow_fusion_impl.so`, and load the preceding environment in the running terminal.

CSV batch regression (reads [scripts/test_shapes.csv](scripts/test_shapes.csv) of this sample):

```bash
bash examples/matmul_reduce_scatter_shallow_fusion/scripts/run.sh 0,2 /tmp/catccos-build/bin
```

The CSV invocation format is `run.sh device_id_list [bin_dir [new_output_dir]]`. `bin_dir` defaults to `/tmp/catccos-build/bin`, consistent with the default build directory of `build.sh`; when the output directory is not specified, a temporary directory is created automatically and its path is printed. The result of each row is placed under `case-<index>/`, and a run or accuracy check failure of any row makes the whole batch return a non-zero exit code. The specified output directory must not exist yet.

The first three CSV columns follow the `M,K,N` order of other samples, and the following columns record `transB` and `seed`. The current cases cover aligned sizes and unaligned tail blocks, as well as transB=0/1. CSV regression supports 2, 4, 8, and 16 cards. The fixed seed=2026 makes the data reproducible in the same Python/PyTorch environment, avoiding accuracy determination fluctuations caused by re-drawing random inputs each time. After modifying the shapes, seeds, or toolchain, re-verification is required; the shapes alone cannot guarantee that arbitrary random inputs pass.

Script parameters for a single custom shape:

```text
run.sh device_id_list M N K bin_dir new_output_dir [transB]
```

The custom mode still uses random inputs by default; set `CATCCOS_SEED=2026` before the command to reproduce the inputs. This setting takes effect through the optional `--seed` parameter of the common generator, and the CSV mode uses the seeds recorded in each row. `new_output_dir` must not exist yet.

Binary parameters:

```text
matmul_reduce_scatter_shallow_fusion rank_size rank_id ip_port M N K data_path [device_id_list [transB]]
```

The B file is stored as K×N / N×K for transB=0/1 respectively. The script parameter M is the number of output rows per rank; the M passed to the generator and the binary is this value multiplied by the number of ranks. The inputs are `rank_<id>_a.bin` and `rank_<id>_b.bin`, and each rank writes to the same `output.bin` with a row offset, consistent with the file conventions of the existing ReduceScatter.

`run.sh` directly calls the existing `gen_double_golden_data_mmrs.py mmrs` to generate the CPU FP32 and ACLNN FP16 dual goldens, launches each rank to execute once, and then calls the common `verify_result.py --golden_low`. The accuracy formula and threshold follow the common implementation. All data of a single case is located under `output/` in its output directory; the generation log is `gen-data.log`, the run log is `rank-<id>.log`, and the verification log is `verify.log`; a run or verification failure returns a non-zero exit code.

The custom mode supports 2–16 cards; the binary parameter M is the global number of rows, which must be divisible by the number of cards, and the script performs the conversion. The device IDs in the script must be unique and sorted in ascending order (required by the visible device list of the current CANN). All modes require M/N/K to be positive integers; transA is fixed to 0, and transB defaults to 0.

This sample requires `N <= 32768`: the current fully synchronized reduction path must place a whole row of FP16 output into the 64 KiB communication buffer. Computed with the per-card M in the script, the shared data area requires `2 × ranks × M × N < 1073741824` bytes; when calling the binary directly, its M is already the global number of rows and is no longer multiplied by ranks.

Using `run.sh` also requires `K <= 65535` and `N <= 65535`, which is the inner-axis limit of the current A2 common ACLNN dual-golden invocation; the preceding kernel constraints must still be satisfied at the same time. The generator first computes the golden with non-transposed inputs and then dumps the files according to transB, so both transB=0/1 have this limit.

The preceding capacity constraints target the fixed 1 GiB SHMEM data area per card and do not represent the total memory requirement; memory must also be reserved for synchronization flags, A/B/C, and the workspace, and generating dual goldens also requires host memory and NPU memory. M/N/K must be representable as uint32_t, and even if the capacity constraints are satisfied, sufficient actual memory must be guaranteed.

`run.sh` launches all ranks with the local loopback address, suitable for single-machine multi-card; it writes the device list into `ASCEND_RT_VISIBLE_DEVICES` and passes the local indices `0,1,...` within the visible devices to the binary. When calling the binary directly, the device numbers must also be consistent with its visible device range, one process must be launched for each rank, and the shape, layout, and communication parameters of each rank must be kept consistent.

The startup port can be set through `CATCCOS_PORT` (default 18871), and the run timeout in seconds of each rank can be set through `CATCCOS_TIMEOUT` (default 120, excluding data generation and accuracy verification). When running multiple tasks concurrently, use different ports, output directories, and idle devices.
