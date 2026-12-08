# `ascend950_allgather_matmul_shmem` Sample (Optional SHMEM Backend)

This sample uses the `Ascend950AllGatherMatmulWithLocalOptionalBackend` template and selects
`Catccos::Arch::ShmemComm` as the communication backend. The SHMEM backend resolves the
symmetric memory addresses of each rank, and the communication block performs the data transfer from the local GM to the target peer GM.

## Usage

1. **Build the project**
   Enter the sample directory and run the build script:
   ```bash
   cd examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem
   bash scripts/build.sh
   ```

2. **Run the `ascend950_allgather_matmul_shmem` sample program**
   Run the run script in the sample directory:
   ```bash
   bash scripts/run.sh <device_list>
   ```

   - **Parameter description**:
     - `device_list`: Specifies the comma-separated list of device (NPU) IDs used for running.
     - Example: Use the 6th and 7th NPU devices to run the 2-card `ascend950_allgather_matmul_shmem` sample:
       ```bash
       bash scripts/run.sh 6,7
       ```

   - **Configure the compute scale**:
     Matrix shape parameters (M, K, N) can be set in the configuration file `scripts/test_shapes.csv`.
     Modify this file to define the input dimensions of test cases.
