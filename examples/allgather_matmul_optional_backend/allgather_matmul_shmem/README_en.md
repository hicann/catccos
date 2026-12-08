### Usage

1. **Build the project**
   Enter the sample directory and run the build script:
   ```bash
   cd examples/allgather_matmul_optional_backend/allgather_matmul_shmem
   bash scripts/build.sh
   ```

2. **Run the AllGather-MatMul sample program**
   Run the run script in the sample directory:
   ```bash
   bash scripts/run.sh <device_list>
   ```

   - **Parameter description**:
     - `device_list`: Specifies the comma-separated list of device (NPU) IDs used for running.
     - Example: Use the 6th and 7th NPU devices to run the 2-card AllGather-MatMul sample:
       ```bash
       bash scripts/run.sh 6,7
       ```

   - **Configure the compute scale**:
     Matrix shape parameters (M, K, N) can be set in the configuration file `scripts/test_shapes.csv`.
     Modify this file to define the input dimensions of test cases.

This sample builds only the standalone `allgather_matmul_shmem` C++ executable, does not integrate into the PyTorch extension, and is not added to the execution list of `run_all_examples.sh`.
