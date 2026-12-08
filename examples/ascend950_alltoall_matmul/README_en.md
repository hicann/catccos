### Usage

1. **Build the project**
   Enter the sample directory and run the build script:
   ```bash
   cd examples/ascend950_alltoall_matmul
   bash scripts/build.sh
   ```

2. **Run the `ascend950_alltoall_matmul` sample program**
   Run the run script in the sample directory:
   ```bash
   bash scripts/run.sh <device_list>
   ```

   - **Parameter description**:
     - `device_list`: Specifies the comma-separated list of device (NPU) IDs used for running.
     - Example: Use the 6th and 7th NPU devices to run the 2-card `ascend950_alltoall_matmul` sample:
       ```bash
       bash scripts/run.sh 6,7
       ```

   - **Configure the compute scale**:
     Matrix shape parameters (M, K, N) can be set in the configuration file `scripts/test_shapes.csv`.
     Modify this file to define the input dimensions of test cases.

   - **Precautions**:
     - M must be divisible by rankSize (required by uniform AllToAll).
     - The input A of each rank is M×K. After AllToAll, each rank obtains the redistributed M×K data,
       and then performs MatMul with the local B (K×N). The output C is M×N.
