### Usage

1. **Build the project**
   Enter the sample directory and run the build script:
   ```bash
   cd examples/alltoallv_gmm_v2
   bash scripts/build.sh
   ```

2. **Run the AllToAllV-GMM sample program**
   Run the run script in the sample directory:
   ```bash
   bash scripts/run.sh <device_list> [expert_num]
   ```

   - **Parameter description**:
     - `device_list`: Specifies the comma-separated list of device (NPU) IDs used for running.

     - `expert_num`: Specifies the number of experts. If not explicitly specified, the default value is 4.

         Example: Use the 0th and 1st NPU devices to run the 2-card AllToAllV-GMM, with 4 experts (expert parallelism of 2):
       ```bash
       # When modifying the run parameter configuration, the shape file may need to be updated in sync
       bash scripts/run.sh 0,1 4
       ```

   - **Configure the compute scale**:
     Matrix shape parameters (M, K, N) can be set in the configuration file `scripts/test_shapes.csv`.
     Modify this file to define the input dimensions of test cases.

   - **Constraints**:
     - This operator requires the number of experts to be an integer multiple of the number of NPU devices participating in the computation.
     - The shared memory space must be greater than the total space occupied by all A matrices.
     - The number of AIV cores must be greater than or equal to the number of NPU devices participating in the computation.
