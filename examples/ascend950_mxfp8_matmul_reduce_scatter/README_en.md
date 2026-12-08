### Usage

1. **Build the project**
   Enter the sample directory and run the build script:
   ```bash
   cd examples/ascend950_mxfp8_matmul_reduce_scatter
   bash scripts/build.sh
   ```

2. **Run the `ascend950_mxfp8_matmul_reduce_scatter` sample program**
   Run the run script in the sample directory:
   ```bash
   bash scripts/run.sh <device_list>
   ```

   - **Parameter description**:
     - `device_list`: Specifies the comma-separated list of device (NPU) IDs used for running.
     - Example: Use the 6th and 7th NPU devices to run the 2-card `ascend950_mxfp8_matmul_reduce_scatter` sample:
       ```bash
       bash scripts/run.sh 6,7
       ```

   - **Configure the compute scale**:
     Matrix shape parameters (M, K, N) can be set in the configuration file `scripts/test_shapes.csv`.
     Modify this file to define the input dimensions of test cases.

   - **Data format**:
     - Input matrices A/B: MX FP8 (float8_e5m2)
     - Input scales: MX FP8 Scale (float8_e8m0)
     - Output matrix D: bfloat16
