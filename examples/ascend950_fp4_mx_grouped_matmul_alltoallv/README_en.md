### Usage

1. **Build the project**
   Enter the sample directory and run the build script:
   ```bash
   cd examples/ascend950_fp4_mx_grouped_matmul_alltoallv
   bash scripts/build.sh
   ```

2. **Run the `ascend950_fp4_mx_grouped_matmul_alltoallv` sample program**
   Run the run script in the sample directory:
   ```bash
   bash scripts/run.sh <device_list> [ep_size] [expert_num]
   ```

   - **Parameter description**:
     - `device_list`: Specifies the comma-separated list of device (NPU) IDs used for running.

     - `ep_size`: Specifies the expert parallelism, which must be consistent with the number of devices (NPUs) used for running. If not explicitly specified, the default value is 2.

     - `expert_num`: Specifies the number of experts. If not explicitly specified, the default value is 8.

         Example: Use the 6th and 7th NPU devices to run the 2-card `ascend950_fp4_mx_grouped_matmul_alltoallv` sample, with expert parallelism of 2 and 8 experts:
       ```bash
       # When modifying the run parameter configuration, the shape file may need to be updated in sync
       bash scripts/run.sh 6,7 2 8
       ```

   - **Configure the compute scale**:
     Matrix shape parameters (M, K, N) can be set in the configuration file `scripts/test_shapes.csv`.
     Modify this file to define the input dimensions of test cases.
