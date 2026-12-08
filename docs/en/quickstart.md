
# CATCCOS Introduction

## Layered Design

**CATCCOS (**CA**NN **T**emplates for **C**ompute-**C**ommunication **O**verlap **S**ubroutines) continues the top-down layered architecture of [CATLASS (**CA**NN **T**emplates for **L**inear **A**lgebra **S**ubroutine**s**)](https://gitcode.com/cann/catlass) and adds support for remote memory access at each layer, further enhancing the layered compute and communication capabilities of the system.**

![image](images/api_level.drawio.svg)

### New Remote Memory Access Support, Extended Layered Compute Capability

- **Kernel layer**: Implements complete operators that support compute-communication fusion, extending Matmul computation to multi-card parallel computing scenarios.
- **Block layer**: Defines the communication logic of a single AICore. Combined with the compute logic of a single AICore in Catlass, it enables flexible fine-grained compute-communication fusion combinations.
- **Tile layer**: Provides abstractions of common steps, built on the underlying basic ACLSHMEM operations.

## Quick Start

Take matmul_reduce_scatter as an example to quickly use catccos compute-communication fusion operators:

1. **Build the project**
   Enter the sample directory and run the build script:

   ```bash
   cd examples/matmul_reduce_scatter
   bash scripts/build.sh
   ```

2. **Run the sample program**
   Run the run script in the sample directory:

   ```bash
   bash scripts/run.sh <device_list>
   ```

   - **Parameter description**:
     - `device_list`: Specifies the comma-separated list of device (NPU) IDs used for running.
     - Example: Use the 6th and 7th NPU devices to run the 2-card MatMul-ReduceScatter sample:

       ```bash
       bash scripts/run.sh 6,7
       ```

   - **Configure the compute scale**:
     Matrix shape parameters (M, K, N) can be set in the configuration file `scripts/test_shapes.csv`.
     Modify this file to define the input dimensions of test cases.

## Developing Compute-Communication Fusion Operators

Take matmul_reduce_scatter as an example. This section describes how to quickly develop compute-communication fusion operators based on catccos.

### Matmul-ReduceScatter Pipeline Diagram

![image](../zh/images/pipeline.png)

### Pseudocode

**The following pseudocode describes the kernel logic of Matmul-ReduceScatter:**

```c++
// Catccos::DGemm::Kernel::MatmulReduceScatter, AIC part
commLoops = (blockMatmulM * blockMatmulN) / blockPerComm
for (int blockCluster = 0; blockCluster < commLoops; blockCluster++) {
    WaitCommunicationFinish();
    // AICBlockTile loops run in parallel on AICs
    for (int block = 0; block < blockPerComm; block += AICBlockTile) {

        // Catlass::Gemm::Block::BlockMmad: Catlass BlockMmad, iterates over kTile
        // BlockMmad outputs to shmem
        for (int kTile = 0; kTile < blockMatmulK; kTile++) {

            // Catlass::Gemm::Tile::TileMmad
            // TileMmad uses the instruction Ascend::Mmad
            for (int tileMmaM = 0; tileMmaM < m; tileMmaM++) {
                for (int tileMmaN = 0; tileMmaN < n; tileMmaN++) {
                    for (int tileMmaK = 0; tileMmaK < k; tileMmaK++) {
                        mmad.call(c, a, b);
                    } // tileMmaK
                } // tileMmaN
            } // tileMmaM

        } // kTile mainloop

    } // block
    SetComputeFinish();
} // blockCluster, pipeline stages

// Catccos::DGemm::Kernel::MatmulReduceScatter, AIV part
commLoops = (blockMatmulM * blockMatmulN) / blockPerComm
for (int blockCluster = 0; blockCluster < commLoops; blockCluster++) {
    WaitComputeFinish();
    // The block shapes of matmul and communication may differ (usually they differ for performance)
    blockPerComm = mmadBlockToCommBlock(blockPerComm);
    // AIVBlockTile loops run in parallel on AIVs
    for (int block = 0; block < blockPerComm; block += AIVBlockTile) {

        // Catccos::Comm::Block
        for (int tile = 0; tile < tileLoops; tile++) {

            // Catccos::Comm::Tile
            // Tile uses the instructions shmem_mte_get/put_mem_nbi
            for (int tileRepeat = 0; tileRepeat < r; tileRepeat++) {
                for (int tileLength = 0; tileLength < l; tileLength++) {
                    dataCopy.call(dst, src);
                } // tileLength
            } // tileRepeat

        } // comm mainloop

    } // block
    SetCommunicationFinish();
} // blockCluster, pipeline stages
```

### Code Implementation

#### 📌 Overall Architecture Diagram

```text
+---------------------+
| Host (CPU)          |  <-- Launches ShmemMatmulReduceScatter
+----------+----------+
           |
           v
+----------------------------------------------------------+
| Device (Ascend NPU)                                      |
| +-------------------+    +----------------------------+  |
| | AICore (Compute)  |<-->| AIV Core (Comm)            |  |
| | - BlockMmad       |    | - ReduceScatter            |  |
| | - GEMM Pipeline   |    | - Cross-core Sync          |  |
| +-------------------+    +----------------------------+  |
|                                                          |
| Intermediate buffer: __gm__ symmetricPtr  <- Exchanges data across Ranks |
| Output:              __gm__ d           <- Final accumulated result          |
+----------------------------------------------------------+
```

#### 📌 Adding the matmul_reduce_scatter Kernel

Enter the kernel folder `cd include/catccos/dgemm/kernel`, and create the new kernel `matmul_reduce_scatter.hpp`

The MatmulReduceScatter kernel logic is implemented in the following three parts:

1. **Configure header files and define the MatmulReduceScatter type**

``` c++
// Include required header files
#include "catccos/catccos.hpp"

#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"

namespace Catccos::DGemm::Kernel {

using Catlass::MatrixCoord;
using Catlass::GemmCoord;

// Define the MatmulReduceScatter template class
template <
    class BlockMmad_,
    class BlockComm_,
    class BlockMmadScheduler_,
    class BlockCommScheduler_,
    uint32_t WORKSPACE_STAGES_
>
class MatmulReduceScatter {
public:
    //// Use the externally passed-in BlockMmad template to perform core Mmad computation
    // Block-layer Mmad computation type
    using BlockMmad = BlockMmad_;
    // Specify the hardware architecture tag targeted by the current computation, used for template specialization and hardware adaptation
    using ArchTag = typename BlockMmad::ArchTag;
    // Define the block shape (M, N, K) at the L1 cache level, controlling the compute granularity on each AICore
    using L1TileShape = typename BlockMmad::L1TileShape;
    // Define the data types and memory layouts (layout) of matrices A, B, and C
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;

    //// Use the externally passed-in Block-layer communication template to perform core communication logic
    // Block-layer communication
    using BlockComm = BlockComm_;
    // Specify the parameters of Block-layer communication
    using BlockCommParams = typename BlockComm::Params;
    // Specify the data type and memory layout of the Block-layer communication output
    using ElementD = typename BlockComm::ElementDst;
    using LayoutD = typename BlockComm::LayoutDst;

    // Block Mmad scheduling type (swizzle)
    using BlockMmadScheduler = BlockMmadScheduler_;

    // Block communication scheduling type (swizzle)
    using BlockCommScheduler = BlockCommScheduler_;
    // Communication scheduling parameters
    using CommSwizzleParams = typename BlockCommScheduler::Params;

    // Compute-communication pipeline stages
    static constexpr uint32_t WORKSPACE_STAGES = WORKSPACE_STAGES_;

    // Define the kernel parameters
    struct Params {
        GemmCoord problemShape;
        uint32_t rankIdx;
        uint32_t rankSize;

        uint32_t commInterval;

        __gm__ ElementA *ptrA;
        LayoutA layoutA;
        __gm__ ElementB *ptrB;
        LayoutB layoutB;
        __gm__ ElementD *ptrD;
        LayoutD layoutD;
        GM_ADDR ptrSymmetric;

        BlockCommParams blockCommParams;
        CommSwizzleParams commSwizzleParams;

        CATLASS_DEVICE
        Params() = default;

        CATLASS_DEVICE
        Params(
            GemmCoord const &problemShape_, uint32_t rankIdx_, uint32_t rankSize_,
            uint32_t commInterval_,
            GM_ADDR ptrA_, LayoutA const &layoutA_,
            GM_ADDR ptrB_, LayoutB const &layoutB_,
            GM_ADDR ptrD_, LayoutD const &layoutD_,
            GM_ADDR ptrSymmetric_,
            BlockCommParams const &blockCommParams_,
            CommSwizzleParams const &commSwizzleParams_
        ) : problemShape(problemShape_), rankIdx(rankIdx_), rankSize(rankSize_),
            commInterval(commInterval_),
            ptrA(reinterpret_cast<__gm__ ElementA *>(ptrA_)), layoutA(layoutA_),
            ptrB(reinterpret_cast<__gm__ ElementB *>(ptrB_)), layoutB(layoutB_),
            ptrD(reinterpret_cast<__gm__ ElementD *>(ptrD_)), layoutD(layoutD_),
            ptrSymmetric(ptrSymmetric_),
            blockCommParams(blockCommParams_),
            commSwizzleParams(commSwizzleParams_)
        {
        }
    };

    /**
    * Constructor: MatmulReduceScatter
    *
    * Description:
    * Initializes the cross-core flags required for the coordinated execution of AICs and AIVs in the MatMul + ReduceScatter fusion operator.
    * On the Ascend architecture, multiple AICs and AIVs execute compute and communication tasks in parallel, so inter-core synchronization is implemented through shared flag bits.
    *
    * Synchronization mechanism:
    * - Uses the double buffering or multi-stage pipelining mechanism, with WORKSPACE_STAGES stages in total.
    * - Each stage corresponds to an independent set of synchronization flags, avoiding read/write conflicts and improving parallel efficiency.
    */
    CATLASS_DEVICE
    MatmulReduceScatter()
    {
        for (uint32_t stageIdx = 0; stageIdx < WORKSPACE_STAGES; ++stageIdx) {
            flagAicFinishStore[stageIdx] = Catlass::Arch::CrossCoreFlag(stageIdx);
            flagAivFinishCompute[stageIdx] = Catlass::Arch::CrossCoreFlag(stageIdx);
        }
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE
    void operator()(Params const &params);

private:
    Catlass::Arch::CrossCoreFlag flagAicFinishStore[WORKSPACE_STAGES];
    Catlass::Arch::CrossCoreFlag flagAivFinishCompute[WORKSPACE_STAGES];
    Catlass::Arch::Resource<ArchTag> resource;
};

}  // namespace Catccos::DGemm::Kernel

```

1. **Implement the Matmul part of the fusion operator**

```c++
/**
* Template specialization: implementation of the Matmul compute logic (AIC) in the MatMul + ReduceScatter kernel function
*
* Description:
* Executes local matrix multiplication (MatMul) on each AIC, and the results are used in the subsequent ReduceScatter communication stage.
* Supports multi-stage pipelining (WORKSPACE_STAGES) to improve throughput
*
*/

template <>
CATLASS_DEVICE
void operator()<AscendC::AIC>(Params const &params)
{
    uint32_t aicoreIdx = AscendC::GetBlockIdx();
    uint32_t aicoreNum = AscendC::GetBlockNum();

    // Number of blocks that can execute in parallel in each compute/communication round
    // params.commInterval specifies the number of blocks after which communication is triggered once (used to control the fusion granularity)
    uint32_t blockPerComm = aicoreNum * params.commInterval;
    // Based on the Mesh communication policy, partition the number of blocks each rank is responsible for in each communication round
    uint32_t blockPerCommInRank = blockPerComm / params.rankSize;


    // Get the compute block shape (M, N, K) of a single AICore, from the L1 cache optimization configuration
    GemmCoord blockShape = L1TileShape::ToCoord();
    // Compute the problem size to process when scattered to each rank (the M dimension is split by rankSize)
    GemmCoord problemShapeInRank = params.problemShape / Catlass::MakeCoord<uint32_t>(params.rankSize, 1, 1);
    // Create the MMA scheduler, which divides the compute tasks on each rank into block-level subtasks and supports block scheduling and edge handling
    BlockMmadScheduler mmadScheduler(problemShapeInRank, blockShape.GetCoordMN());
    // Compute the total number of block loop iterations required across all ranks
    // Note: the scheduler returns the number of loops for a single rank only, so it must be multiplied by rankSize,
    // to obtain the global total number of blocks, which drives the complete ReduceScatter communication process
    uint32_t coreLoops = mmadScheduler.GetCoreLoops() * params.rankSize;
    // Compute the number of communication-compute loop rounds (that is, the number of ReduceScatter triggers)
    uint32_t commLoops = CeilDiv(coreLoops, blockPerComm);

    // Instantiate the underlying MMA compute module (Matrix Multiply-Add)
    BlockMmad blockMmad(resource);

    // Define global memory tensors
    AscendC::GlobalTensor<ElementA> gmA;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrA)); // Bind the global address of matrix A
    AscendC::GlobalTensor<ElementB> gmB;
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrB)); // Bind the global address of matrix B
    AscendC::GlobalTensor<ElementC> gmSymmetric;
    gmSymmetric.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrSymmetric)); // Note: the symmetric memory is bound to gmSymmetric here (used as the ReduceScatter input)
    AscendC::GlobalTensor<ElementC> gmD;
    gmD.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD *>(params.ptrD));  // Bind the global address of matrix D, the global output of Matmul-ReduceScatter

    // -----------------------------
    // Intermediate buffer layout design (multi-stage circular buffer)
    // -----------------------------
    // Define the data layout of the storage space for each stage and each comm block
    auto layoutSymmetric = Catlass::layout::RowMajor{
        WORKSPACE_STAGES * blockPerComm * L1TileShape::M,  // Total rows
        L1TileShape::N,  // Columns
        L1TileShape::N   // stride
    };

    // Logical shape: [stage, block_in_comm, M_per_block]
    auto layoutSymmetricRowLogicShape = Catlass::MakeCoord<int>(WORKSPACE_STAGES, blockPerComm, L1TileShape::M);
    // Use an affine layout for compact arrangement, supporting efficient indexing
    auto layoutSymmetricRow = layout::AffineRankN<3>::Packed(layoutSymmetricRowLogicShape);

    // -----------------------------
    // Main loop: execute by communication round (commIdx)
    // Goal: overlap computation and communication in a pipeline
    // -----------------------------
    for (uint32_t commIdx = 0; commIdx < commLoops; ++commIdx) {
        uint32_t stageId = commIdx % WORKSPACE_STAGES; // Buffer stage currently in use (recycled)

        // From round WORKSPACE_STAGES onward, wait for the AIVs (or communication threads) of the previous stage to finish processing
        // That is, the ReduceScatter of the previous stage must complete before the buffer of that stage can be overwritten
        if (commIdx >= WORKSPACE_STAGES) {
            Catlass::Arch::CrossCoreWaitFlag(flagAivFinishCompute[stageId]);
        }

        // In the last round, the actual number of blocks may be less than blockPerComm
        uint32_t actualBlockPerComm = (commIdx == commLoops - 1) ?
            (coreLoops - blockPerComm * commIdx) : blockPerComm;
        uint32_t actualBlockPerCommInRank = actualBlockPerComm / params.rankSize;

        // Starting block offset within each rank in the current communication round
        uint32_t commBlockOffsetInRank = commIdx * blockPerCommInRank;
        // Multi-AIC parallelism: blocks are assigned to AICs in a strided manner
        for (
            uint32_t blockIdxInComm = aicoreIdx;
            blockIdxInComm < actualBlockPerComm;
            blockIdxInComm += aicoreNum
        ) {
            // Compute the loop index of the current block within the rank
            uint32_t loopIdxInRank = commBlockOffsetInRank + blockIdxInComm % actualBlockPerCommInRank;
            // Determine which rank this block is scattered to (for cross-card ReduceScatter)
            uint32_t targetRankIdx = blockIdxInComm / actualBlockPerCommInRank;
            // The scheduler obtains the logical coordinates (M, N, 0) of the current block
            // Note: this logic is within a single rank
            GemmCoord blockCoord = mmadScheduler.GetBlockCoord(loopIdxInRank);
            // Get the actual block size (edge blocks may be incomplete)
            GemmCoord actualBlockShape = mmadScheduler.GetActualBlockShape(blockCoord);

            // Compute data offsets
            GemmCoord offsetCoord = blockCoord * blockShape; // Global offset (in blocks)
            // Matrix A offset: consider rank splitting (M dimension) and the block offset within the rank
            auto rankOffsetA = problemShapeInRank.GetCoordMK() * Catlass::MakeCoord<uint32_t>(targetRankIdx, 0);
            auto blockOffsetA = offsetCoord.GetCoordMK() + rankOffsetA;
            // Matrix B offset: K and N dimensions
            auto blockOffsetB = offsetCoord.GetCoordKN();

            // Compute the final memory addresses according to the layouts
            auto gmBlockA = gmA[params.layoutA.GetOffset(blockOffsetA)];
            auto gmBlockB = gmB[params.layoutB.GetOffset(blockOffsetB)];

            // Compute the memory address and data layout of output matrix C
            // Data finally scattered to the current rank is stored in matrix D
            // Data finally scattered to other ranks is stored in the symmetric memory, and the ReduceScatter operation is performed later
            AscendC::GlobalTensor<ElementC> gmBlockC;
            Catlass::layout::RowMajor layoutC;
            if (targetRankIdx == params.rankIdx) {
                MatrixCoord blockOffsetD = offsetCoord.GetCoordMN();
                gmBlockC = gmD[params.layoutD.GetOffset(blockOffsetD)];
                layoutC = params.layoutD;
            } else {
                MatrixCoord blockOffsetSymmetric = MatrixCoord{
                    layoutSymmetricRow(Catlass::MakeCoord<int>(stageId, blockIdxInComm, 0)), 0
                };
                gmBlockC = gmSymmetric[layoutSymmetric.GetOffset(blockOffsetSymmetric)];
                layoutC = layoutSymmetric;
            }

            // Perform the core MMA computation
            blockMmad(
                gmBlockA, params.layoutA,
                gmBlockB, params.layoutB,
                gmBlockC, layoutC,
                actualBlockShape
            );
        }

        // The MatMul computation of the current stage is complete; set the flag
        // Notify the AIV or communication threads that the ReduceScatter operation can start
        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(flagAicFinishStore[stageId]);
    }
    // After all compute and communication stages complete, insert a global pipeline barrier
    // Ensure all AI Cores finish the current task, preventing subsequent operations from executing early
    AscendC::PipeBarrier<PIPE_ALL>();
}
```

1. **Implement the ReduceScatter part of the fusion operator**

```c++
/**
* Template specialization: implementation of the ReduceScatter communication logic (AIV) in the MatMul + ReduceScatter kernel function
*
* Description:
* After MatMul completes, the AIVs perform the ReduceScatter operation, which:
* - Reduces the partial sums across ranks (Reduce)
* - Splits the reduction results along the M dimension and distributes them to each rank (Scatter)
* - Forms a pipeline with the MatMul computation on the AI Cores, implementing compute-communication fusion
*
*/
template <>
CATLASS_DEVICE
void operator()<AscendC::AIV>(Params const &params)
{
    uint32_t aicoreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    uint32_t aicoreNum = AscendC::GetBlockNum();
    uint32_t subcoreIdx = AscendC::GetSubBlockIdx();
    // Number of blocks processed in each communication round (controlled by commInterval)
    uint32_t blockPerComm = aicoreNum * params.commInterval;
    // Number of blocks per rank in each communication round (Mesh communication partitioning)
    uint32_t blockPerCommInRank = blockPerComm / params.rankSize;
    // Get the MN shape of a single block in Matmul
    MatrixCoord blockShapeMN = L1TileShape::ToCoordMN();
    // Problem size into which each rank is scattered (the M dimension is already split by rankSize)
    GemmCoord problemShapeInRank = params.problemShape / Catlass::MakeCoord<uint32_t>(params.rankSize, 1, 1);
    // Create the MMA scheduler to determine the number of blocks and block coordinates
    BlockMmadScheduler mmadScheduler(problemShapeInRank, blockShapeMN);
    // Total number of blocks (across all ranks), used to control communication rounds
    uint32_t coreLoops = mmadScheduler.GetCoreLoops() * params.rankSize;
    // Compute the number of communication rounds to execute
    uint32_t commLoops = CeilDiv(coreLoops, blockPerComm);

    // Instantiate the ReduceScatter post-processing module
    // Responsible for performing remote memory access operations
    BlockComm blockRemoteCopy(resource, params.blockCommParams);

    // Matmul intermediate result buffer: stores partial results from other Ranks
    AscendC::GlobalTensor<ElementC> gmSymmetric;
    gmSymmetric.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrSymmetric));
    // -----------------------------
    // Intermediate result buffer layout design (multi-stage circular buffer)
    // -----------------------------
    // Define the data layout of the storage space for each stage and each comm block
    auto layoutSymmetric = Catlass::layout::RowMajor{
        WORKSPACE_STAGES * blockPerComm * L1TileShape::M, L1TileShape::N,
        L1TileShape::N
    };

    // Define the global memory view of output tensor D (final result)
    AscendC::GlobalTensor<ElementD> gmD;
    gmD.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD *>(params.ptrD));

    // Get the communication block shape and core split policy of the ReduceScatter module
    MatrixCoord commBlockShape = params.blockCommParams.BlockShape();
    MatrixCoord commCoreSplit = params.commSwizzleParams.CoreSplit();
    // Create the communication scheduler to manage cross-rank reduction and distribution tasks
    BlockCommScheduler commScheduler(commBlockShape, commCoreSplit);

    // -----------------------------
    // Main loop: execute ReduceScatter by communication round (commIdx)
    // -----------------------------
    for (uint32_t commIdx = 0; commIdx < commLoops; ++commIdx) {
        uint32_t stageId = commIdx % WORKSPACE_STAGES; // Buffer stage currently in use

        // Compute the number of blocks actually processed in this round (the last round may be less than blockPerComm)
        uint32_t actualBlockInComm = Min(blockPerComm, coreLoops - commIdx * blockPerComm);
        // Global matrix shape of the current communication task, including distributed information (M / rankSize, N, rankSize)
        auto actualCommShape
            = DistMatrixCoord(actualBlockInComm * blockShapeMN.row() / params.rankSize, blockShapeMN.column(), params.rankSize);
        // Compute the number of communication loops required for the data of each Rank
        MatrixCoord loopsInRank = CeilDiv(MatrixCoord(actualCommShape.GetCoordInRank()), commBlockShape);
        // Update the state of the communication scheduler (dynamically adapts to the sizes of different rounds)
        commScheduler.UpdateProblem(actualCommShape, loopsInRank);
        auto commAicoreNum = commScheduler.GetRealCore(); // Number of AI Cores actually participating in communication
        auto commCoreLoops = commScheduler.GetCoreLoop(); // Number of loops on the communication side

        // Compute the offset of the current stage in the intermediate buffer (used to locate the src data)
        MatrixCoord stageOffset = MatrixCoord{stageId * blockPerComm, 0} * blockShapeMN;
        // Starting loop index of the Mmad computation for the current communication round (within the Rank)
        uint32_t mmadStartLoopIdxInComm = commIdx * blockPerCommInRank;

        // Wait for the AICs to complete the MatMul computation of the current stage
        // flagAicFinishStore[stageIdx] is set by the AIC, indicating that data has been written to the shared buffer
        Catlass::Arch::CrossCoreWaitFlag(flagAicFinishStore[stageId]);

        // === Global barrier: ensure tasks on all devices have reached this point ===
        aclshmemx_barrier_all_vec();
        // Set the atomic operation mode: subsequent writes use atomic add
        AscendC::SetAtomicAdd<ElementD>();
        AscendC::PipeBarrier<PIPE_ALL>();

        // Initialize the block-level loop of ReduceScatter
        blockRemoteCopy.InitBlockLoop();

        // Communication tasks are executed only by threads with subcoreIdx == 0 in each AIV
        if (subcoreIdx == 0 && aicoreIdx < commAicoreNum) {
            // Multiple AIVs communicate in parallel; communication tasks are assigned to AIVs in a strided manner
            for (uint32_t commLoopIdx = aicoreIdx; commLoopIdx < commCoreLoops; commLoopIdx += commAicoreNum) {
                // Get the block coordinates of the current communication task (including the target Rank)
                DistMatrixCoord commBlockCoord = commScheduler.GetBlockCoord(commLoopIdx);
                // Compute the global offset of this block in params.rankIdx (logical coordinates)
                MatrixCoord blockOffset = commScheduler.GetBlockOffset(
                    DistMatrixCoord{commBlockCoord.GetCoordInRank(), params.rankIdx});
                // Local offset of this block within a Rank
                MatrixCoord blockOffsetInRank = commScheduler.GetBlockOffsetInRank(commBlockCoord.GetCoordInRank());
                // Get the actual communication block size (edge handling)
                MatrixCoord actualCommBlockShape = commScheduler.GetActualBlockShapeByOffset(blockOffsetInRank);
                // Source Rank of the data
                uint32_t remoteRankIdx = commBlockCoord.rank();
                // If the target is this rank itself, skip (already computed locally, no communication needed)
                if (remoteRankIdx == params.rankIdx) {
                    continue;
                }

                // === Map to the compute loop index of the original GEMM ===
                uint32_t mmadLoopIdx = mmadStartLoopIdxInComm + blockOffsetInRank.row() / blockShapeMN.row();
                // Get the block coordinates of this loop in the original GEMM
                GemmCoord mmadBlockCoordMNK = mmadScheduler.GetBlockCoord(mmadLoopIdx);
                MatrixCoord mmadBlockCoord = mmadBlockCoordMNK.GetCoordMN();
                MatrixCoord actualMmadBlockShape =
                    mmadScheduler.GetActualBlockShape(mmadBlockCoordMNK).GetCoordMN();

                 // Offset of the current communication block relative to its GEMM block
                MatrixCoord offsetInMmadBlock = blockOffsetInRank % blockShapeMN;
                // Compute the remaining space (to prevent out-of-bounds access)
                MatrixCoord residueInMmadBlock =
                    actualMmadBlockShape - Min<uint32_t, 2>(actualMmadBlockShape, offsetInMmadBlock);
                // Compute the remaining space (to prevent out-of-bounds access)
                actualCommBlockShape = Min<uint32_t, 2>(actualCommBlockShape, residueInMmadBlock);

                // === Source address: read from the intermediate buffer (with stage offset) ===
                auto offsetSrc = stageOffset + blockOffset;
                auto gmBlockSrc = gmSymmetric[layoutSymmetric.GetOffset(offsetSrc)];
                auto layoutBlockSrc = layoutSymmetric.GetTileLayout(actualCommBlockShape);

                // === Destination address: write to the final output D (accumulation) ===
                MatrixCoord mmadBlockOffset = mmadBlockCoord * blockShapeMN; // Start of the GEMM block
                auto offsetDst = mmadBlockOffset + offsetInMmadBlock;        // Actual write offset
                auto gmBlockDst = gmD[params.layoutD.GetOffset(offsetDst)];
                auto layoutBlockDst = params.layoutD.GetTileLayout(actualCommBlockShape);

                // === Perform the remote memory access operation ===
                // Accumulate the partial result from remoteRankIdx into the local output
                blockRemoteCopy(
                    gmBlockSrc, layoutBlockSrc,
                    gmBlockDst, layoutBlockDst,
                    actualCommBlockShape, remoteRankIdx % params.rankSize
                );
            }
        }
        // End the block loop of ReduceScatter
        blockRemoteCopy.FinalizeBlockLoop();

        // Disable the atomic operation
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetAtomicNone();
        AscendC::PipeBarrier<PIPE_ALL>();

        // === Global barrier: wait for all devices to complete ReduceScatter ===
        aclshmemx_barrier_all_vec();
        // === Notify the AIC: communication of the current stage is complete and the workspace can be reused ===
        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(flagAivFinishCompute[stageId]);
    }
}
```

#### 📌 Instantiating the matmul_reduce_scatter Kernel

Create the example folder `mkdir -p examples/matmul_reduce_scatter`, and create the file `matmul_reduce_scatter.cpp`

The instantiation and invocation logic of MatmulReduceScatter is implemented in the following three parts:

1. **Configure header files and define the input parameter parsing struct**

```c++
#include <acl/acl.h>

#include <iostream>
#include <vector>
#include <cstring>
#include <filesystem>

// from catlass
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/epilogue/tile/tile_swizzle.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

// shmem_init
#include "shmem_init.h"

// utils
#include "utils.h"

#include "catccos/catccos.hpp"
#include "catccos/comm/comm_dispatch_policy.hpp"
#include "catccos/comm/block/comm_block.hpp"
#include "catccos/comm/block/comm_block_swizzle.hpp"
#include "catccos/comm/tile/tile_remote_copy.hpp"
#include "catccos/detail/remote_copy_type.hpp"
#include "catccos/dgemm/kernel/matmul_reduce_scatter.hpp"

using namespace AscendC;
using namespace Catccos;

constexpr size_t SHMEM_MALLOC_MAX_SIZE = 1024UL * 1024 * 1024;

constexpr uint32_t BLOCK_NUM = 20;

using LayoutA = Catlass::layout::RowMajor;
using LayoutB = Catlass::layout::RowMajor;
using LayoutC = Catlass::layout::RowMajor;
using LayoutD = Catlass::layout::RowMajor;

using ElementA = half;
using ElementB = half;
using ElementC = half;
using ElementD = half;

// Parameter parsing struct
struct Options {
    static constexpr auto HELPER =
       "Usage: matmul_reduce_scatter rank_size rank_id ip_port m n k [device_id_list]\n";

    int rankSize;
    int rankId;
    std::string ipPort;
    uint32_t m{0};
    uint32_t n{0};
    uint32_t k{0};
    std::filesystem::path dataPath{};
    std::vector<int> deviceIdList{};

    int Parse(int argc, char **argv)
    {
        enum ArgsIndex {
            RANK_SIZE_INDEX = 1,
            RANK_ID_INDEX,
            IP_PORT_INDEX,
            M_INDEX,
            N_INDEX,
            K_INDEX,
            DATA_PATH_INDEX,
            DEVICE_LIST_INDEX,
            INDEX_MAX
        };

        if (argc > INDEX_MAX) {
            printf(HELPER);
            return -1;
        }

        rankSize = std::atoi(argv[RANK_SIZE_INDEX]);
        rankId = std::atoi(argv[RANK_ID_INDEX]);
        ipPort = argv[IP_PORT_INDEX];
        m = std::atoi(argv[M_INDEX]);
        n = std::atoi(argv[N_INDEX]);
        k = std::atoi(argv[K_INDEX]);
        dataPath = std::filesystem::path(argv[DATA_PATH_INDEX]);
        if (argc > DEVICE_LIST_INDEX) {
            char *idListStr = argv[DEVICE_LIST_INDEX];
            for (char *idToken = std::strtok(idListStr, ","); idToken; idToken = std::strtok(nullptr, ",")) {
                deviceIdList.push_back(std::atoi(idToken));
            }
        } else {
            for (size_t i = 0; i < rankSize; ++i) {
                deviceIdList.push_back(i);
            }
        }
        return 0;
    }

    std::string GetDataPath(std::string const &fileName = "") const
    {
        return (dataPath / fileName).string();
    }
};
```

1. **Assemble the operator based on the Kernel layer and complete the kernel function**

```c++
CATLASS_GLOBAL
void ShmemMatmulReduceScatter(
    uint64_t fftsAddr,              // FFTS synchronization base address
    GM_ADDR gmA,                      // Global memory address of input matrix A (__gm__ pointer)
    GM_ADDR gmB,                      // Global memory address of input matrix B
    GM_ADDR gmD,                      // Global memory address of output matrix D (the output shard of this rank)
    GM_ADDR symmetricPtr,           // Intermediate buffer address, used to exchange partial results across ranks
    uint32_t m, uint32_t n, uint32_t k  // GEMM sizes: C = A(m×k) * B(k×n)
)
{
    // === 1. Initialize the FFTS synchronization system ===
    AscendC::SetSyncBaseAddr(fftsAddr);

    // === 2. Specify the target hardware architecture ===
    using ArchTag = Catlass::Arch::AtlasA2;

    // === 3. Obtain the distributed communication context ===
    // shmem_my_pe(): obtains the rank ID (0 ~ rankSize-1) of the current processing element (PE)
    // shmem_n_pes(): obtains the total number of PEs participating in communication (that is, the world size)
    uint32_t rank = shmem_my_pe();
    uint32_t rankSize = shmem_n_pes();

    // === 4. Define the memory layouts of the matrices ===
    // Wrap the GEMM problem size as a standard Catlass struct
    Catlass::GemmCoord problemShape{m, n, k};
    // LayoutA: describes the logical dimensions (m × k) of matrix A
    LayoutA layoutA{m, k};
    // LayoutB: describes the logical dimensions (k × n) of matrix B
    LayoutB layoutB{k, n};
    // LayoutD: output D is split across rankSize devices, and each device owns (m/rankSize) × n
    LayoutD layoutD{m / rankSize, n};

    // === 5. Configure the Block-level GEMM compute core (Matrix Multiply-Add Unit) ===

    // Select the scheduling policy: ping-pong buffering
    constexpr bool enableUnitFlag = true;
    using MmadDispatchPolicy = Catlass::Gemm::MmadAtlasA2Pingpong<enableUnitFlag>;

    // L1TileShape: size of each compute tile in the L1 cache (M=128, N=256, K=256)
    using L1TileShape = Catlass::GemmShape<128, 256, 256>;

    // L0TileShape: finer-grained vector compute unit (K is sharded into 64)
    using L0TileShape = Catlass::GemmShape<128, 256, 64>;

    // Define the type wrappers of the matrices (data type + layout)
    using AType = Catlass::Gemm::GemmType<ElementA, LayoutA>;
    using BType = Catlass::Gemm::GemmType<ElementB, LayoutB>;
    using DType = Catlass::Gemm::GemmType<ElementD, LayoutD>;  // Output result type
    using SymmetricType = DType; // Intermediate accumulation result type

    // Instantiate BlockMmad: responsible for performing block-level GEMM computation on a single AICore
    using BlockMmad = Catlass::Gemm::Block::BlockMmad<
        MmadDispatchPolicy,
        L1TileShape, L0TileShape,
        AType, BType, SymmetricType
    >;

    // === 6. Configure the Block scheduler of the compute stage ===
    // Define the Block execution order as swizzle<7, 1>. For the swizzle policy, refer to catlass
    using BlockMmadScheduler = typename Catlass::Gemm::Block::GemmIdentityBlockSwizzle<7, 1>;

    // === 7. Configure the Block scheduler of the communication stage (for ReduceScatter) ===
    // Comm::Block::BlockCommSwizzle<0, true>
    // 0 specifies the scheduling order, and IsDeterministic=true enables deterministic computation
    constexpr bool IsDeterministic = true;
    constexpr bool IS_DYNAMIC = true;
    using BlockCommScheduler = typename Catccos::Comm::Block::BlockCommSwizzle<IS_DYNAMIC, void, 0, IsDeterministic>;

    // === 8. Configure the Block-level communication core (ReduceScatter) ===
    // Number of buffer stages used for data transfer within the ReduceScatter Block (double buffering)
    constexpr uint32_t UB_STAGES = 2;
    // Communication backend scheduling policy: Atlas-based remote copy in Scatter mode
    using CommDispatchPolicy = Comm::AtlasCommRemoteCopy<ArchTag, UB_STAGES, IS_DYNAMIC>;

    // Define the type wrappers and transfer mode of the remote copy
    using RemoteSrcType = SymmetricType; // RemoteSrcType: source data type (intermediate partial result)
    using RemoteDstType = DType; // RemoteDstType: destination data type (output D type)
    using CopyDirect = Catccos::detail::CopyDirect;  // CopyDirect::Get means remote reads use the "pull" mode
    using CopyTransport = Catccos::detail::CopyTransport; // CopyTransport::Mte means MTE load/store semantics are used
    using TileRemoteCopy = Comm::Tile::TileRemoteCopy<ArchTag, IS_DYNAMIC, RemoteSrcType, RemoteDstType, void, CopyDirect::Get, CopyTransport::Mte>; // TileRemoteCopy: implements tile-level remote data reads across devices
    using TileScheduler = Catlass::Epilogue::Tile::EpilogueIdentityTileSwizzle; // TileScheduler: tile-level scheduling policy

    // Instantiate the Block-level ReduceScatter Epilogue
    using BlockComm = Comm::Block::CommBlock<
        CommDispatchPolicy,
        RemoteSrcType, RemoteDstType,
        void,
        TileRemoteCopy, TileScheduler
    >;

    // === 9. Configure the main kernel function (MatmulReduceScatterKernel) ===
    constexpr uint32_t WORKSPACE_STAGES = 2;  // Multi-stage pipeline (double buffering)

    // Main kernel function template: integrates compute (BlockMmad) and communication (BlockEpilogueReduceScatter)
    using MatmulReduceScatterKernel =
        DGemm::Kernel::MatmulReduceScatter<
            BlockMmad,
            BlockComm,
            BlockMmadScheduler,
            BlockCommScheduler,
            WORKSPACE_STAGES
        >;

    // === 10. Construct all parameters required by the main kernel function ===
    // Construct the communication parameter object
    uint32_t dataSplit = 20;
    uint32_t n0 = 256;
    uint32_t m0 = 64;
    Catlass::MatrixCoord commCoreSplit{dataSplit, 1};
    Catlass::MatrixCoord commBlockShape{m0, n0};
    Catlass::MatrixCoord commTileShape{m0 / 2, n0};
    constexpr uint32_t commInterval = 10; // Communicate every 10 blocks

    typename TileRemoteCopy::Params tileParams {
        commTileShape
    };
    typename BlockComm::Params blockParams{
        commBlockShape,
        tileParams
    };
    typename BlockCommScheduler::Params swizzleParams {
        commCoreSplit
    };

    // Construct the kernel parameter object
    typename MatmulReduceScatterKernel::Params params{
        problemShape,
        rank, rankSize,
        commInterval,
        gmA, layoutA,
        gmB, layoutB,
        gmD, layoutD,
        symmetricPtr,
        blockParams,
        swizzleParams
    };

    // === 11. Instantiate the kernel function and execute it ===
    MatmulReduceScatterKernel matmulReduceScatterKernel;
    matmulReduceScatterKernel(params);  // Run the operator
}
```

1. **Write the main function to complete initialization work such as data memory allocation and launch the operator**

```c++
int main(int argc, char **argv)
{
    int status = ACLSHMEM_SUCCESS;
    Options options;
    if (options.Parse(argc, argv) != 0) {
        std::cerr << "Invalid arguments\n";
        return 1;
    }
    int rankSize = options.rankSize;
    int rankId = options.rankId;
    std::string ipPort = options.ipPort;
    uint32_t m = options.m;
    uint32_t n = options.n;
    uint32_t k = options.k;
    int32_t deviceId = options.deviceIdList[rankId];

    std::cout << "[TEST] input rank_size: " << rankSize << " rank_id:" << rankId << " input_ip: " << ipPort << "\n";

    aclrtStream stream = nullptr;
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(deviceId));
    ACL_CHECK(aclrtCreateStream(&stream));
    aclshmemx_init_attr_t attributes;
    aclshmemx_uniqueid_t default_flag_uid;
    set_attr(rankId, rankSize, SHMEM_MALLOC_MAX_SIZE, ipPort.c_str(), &attributes, &default_flag_uid);
    status = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attributes);

    size_t aSize = static_cast<size_t>(m) * k * sizeof(__fp16);
    size_t bSize = static_cast<size_t>(k) * n * sizeof(__fp16);
    size_t dSize = static_cast<size_t>(m) * n * sizeof(__fp16);
    size_t dSizeScatter = dSize / options.rankSize;

    uint8_t *aDevice;
    ACL_CHECK(aclrtMalloc((void **)(&aDevice), aSize, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t *aHost;
    ACL_CHECK(aclrtMallocHost((void **)(&aHost), aSize));
    ReadFile(options.GetDataPath("rank_" + std::to_string(rankId) + "_a.bin"), aHost, aSize);
    ACL_CHECK(aclrtMemcpy(aDevice, aSize, aHost, aSize, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *bDevice;
    ACL_CHECK(aclrtMalloc((void **)(&bDevice), bSize, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t *bHost;
    ACL_CHECK(aclrtMallocHost((void **)(&bHost), bSize));
    ReadFile(options.GetDataPath("rank_" + std::to_string(rankId) + "_b.bin"), bHost, bSize);
    ACL_CHECK(aclrtMemcpy(bDevice, bSize, bHost, bSize, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *dDevice;
    ACL_CHECK(aclrtMalloc((void **)(&dDevice), dSizeScatter, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t *dHost;
    ACL_CHECK(aclrtMallocHost((void **)(&dHost), dSize));

    void *symmPtr = aclshmem_malloc((204 * 1024 * 1024) * sizeof(__fp16));
    uint8_t *symmetricPtr = reinterpret_cast<uint8_t *>(symmPtr);

    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::cout << "Before calling MM_RS kernel " << std::endl;
    for (int i = 0; i < 1; i++) {
        ShmemMatmulReduceScatter<<<BLOCK_NUM, nullptr, stream>>>(
            shmemx_get_ffts_config(),
            aDevice, bDevice, dDevice, symmetricPtr,
            m, n, k
        );
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::cout << "After calling MM_RS kernel " << std::endl;

    ACL_CHECK(aclrtMemcpy(dHost, dSizeScatter, dDevice, dSizeScatter, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteFile(options.GetDataPath("shmem_output.bin"), dHost, dSizeScatter, rankId * dSizeScatter);
    if (rankId == 0) {
        std::printf("test finished\n");
    }

    aclshmem_free(symmPtr);

    ACL_CHECK(aclrtFreeHost(aHost));
    ACL_CHECK(aclrtFreeHost(bHost));
    ACL_CHECK(aclrtFreeHost(dHost));
    ACL_CHECK(aclrtFree(aDevice));
    ACL_CHECK(aclrtFree(bDevice));
    ACL_CHECK(aclrtFree(dDevice));

    std::cout << "[TEST] begin to exit...... rankId: " << rankId << std::endl;
    status = aclshmem_finalize();
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());

    return 0;
}
```

# Copyright Notice

Copyright (c) 2025 Huawei Technologies Co., Ltd.

This file is a part of the CANN Open Software. Licensed under CANN Open Software License Agreement Version 1.0 (the "License"). Please refer to the License for details. You may not use this file except in compliance with the License.

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for the full text of the License.
