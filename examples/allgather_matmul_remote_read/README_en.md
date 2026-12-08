# allgather_matmul_remote_read

This sample verifies the remote-read mode of `allgather_matmul`.

The current sample supports two kernel variants:

```text
ALLGATHER_MATMUL_REMOTE_READ_LOCAL_MM_OPT=1
    Calls allgather_matmul_with_remote_read_local_mm_opt.hpp.
    The A * B of this rank is computed directly from gmA, and the A of other ranks enters gmSymmetric through remote get before computation.

ALLGATHER_MATMUL_REMOTE_READ_LOCAL_MM_OPT=0
    Default value.
    Calls allgather_matmul_with_remote_read.hpp.
    The A of all ranks enters gmSymmetric through remote get before computation.
```

## Build the Operator Sample

Enter the sample directory:

```bash
cd examples/allgather_matmul_remote_read
```

By default, the basic `remote-read` variant is built:

```bash
bash scripts/build.sh
```

Which is equivalent to:

```bash
bash scripts/build.sh -DALLGATHER_MATMUL_REMOTE_READ_LOCAL_MM_OPT=0
```

To build the `remote-read + local_mm_opt` variant:

```bash
bash scripts/build.sh -DALLGATHER_MATMUL_REMOTE_READ_LOCAL_MM_OPT=1
```

At build time, the macro is passed to C++ through the following chain:

```text
Command line -DALLGATHER_MATMUL_REMOTE_READ_LOCAL_MM_OPT
    -> scripts/build.sh
    -> cmake configure
    -> CMakeLists.txt COMPILE_DEFINITIONS
    -> allgather_matmul_remote_read_device.h
```

## Run the Operator Sample

Execute in the sample directory:

```bash
bash scripts/run.sh <device_list>
```

Example:

```bash
bash scripts/run.sh 6,7
```

At runtime, the current macro value is printed:

```text
[TEST] ALLGATHER_MATMUL_REMOTE_READ_LOCAL_MM_OPT: 0
```

Where:

```text
1 means remote-read + local_mm_opt
0 means the basic remote-read
```

The following output indicates that the operator runs successfully and the accuracy comparison passes:

```bash
error num: 0
PASS
```

The test matrix shapes can be modified in `scripts/test_shapes.csv`.
