### Usage

1. **Build the project**
   Enter the sample directory and run the build script:
   ```bash
   cd examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_hccl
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

This sample uses the `Ascend950`/`CATLASS_ARCH=3510` compute configuration. If the installed CANN
toolkit uses the concrete model names of Ascend 950PR&950DT products, you can override them before building:

```bash
ASCEND950_NPU_MODULE=<msopgen product name> \
ASCEND950_COMPUTE_UNIT=<CANN compute unit name> \
bash scripts/build.sh
```

The communication side uses the `Arch::Ascend950HcommComm` backend, executing AllGather in blocks through the CCU HCCL
high-level APIs supported by Ascend 950PR&950DT products, and writes the results into the local double-buffered workspace. This implementation does not depend on
window interfaces such as `GetWindowsInAddr` and `GetRankDim` of Atlas A2 products and Atlas A3 products; the Host-side MC2 prototype is also explicitly registered
as `HcclServerType::CCU`.
