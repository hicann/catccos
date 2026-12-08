### Usage

1. **Build the project**
   Enter the sample directory and run the build script:
   ```bash
   cd examples/ascend950_matmul_alltoall
   bash scripts/build.sh
   ```

2. **Run the `ascend950_matmul_alltoall` sample program**
   Run the run script in the sample directory:
   ```bash
   bash scripts/run.sh <device_list>
   ```

   - **Parameter description**:
     - `device_list`: Specifies the comma-separated list of device (NPU) IDs used for running.
     - Example: Use the 6th and 7th NPU devices to run the 2-card sample:
       ```bash
       bash scripts/run.sh 6,7
       ```

   - **Configure the compute scale**:
     Matrix shape parameters (M, K, N) can be set in the configuration file `scripts/test_shapes.csv`.

   - **Precautions**:
     - M must be divisible by rankSize (required by uniform AllToAll).
     - MatMul is performed first: C = A (M×K) × B (K×N), producing the M×N result.
     - Then AllToAll is performed: C is evenly split along the M dimension into R chunks, and chunk[j] is sent to rank j.
     - The final output D of each rank is M×N, assembled from different row segments from all ranks.
