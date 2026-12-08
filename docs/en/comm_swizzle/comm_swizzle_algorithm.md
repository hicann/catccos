# CommSwizzle Communication Scheduling Algorithm Explained

## Overview

[CommSwizzle](../../../include/catccos/catccos.hpp) is the swizzle algorithm in the catccos library for **multi-core parallel communication scheduling**. The core problem it solves is: when multiple cores need to communicate data with multiple remote ranks at the same time, **how to schedule the communication order so that different cores access different ranks at the same moment, thereby avoiding communication link congestion**.

## Core Data Structures

| Parameter | Type | Meaning |
|------|------|------|
| `gridShape` | [DistMatrixCoord(row, column, rank)](../../../include/catccos/dist_coord.hpp) | Three-dimensional grid shape of the communication data: row × column are the data dimensions, and rank is the number of remote nodes |
| `coreSplit` | [MatrixCoord(row, column)](../../../include/catccos/dist_coord.hpp) | Partition of the parallel cores along the data dimension (row) and the rank dimension (column) |
| `loopIdx` | `uint32_t` | Iteration index, ranging over `[0, Numel(gridShape))` |

## Algorithm Steps

### Step 1: Flatten 3D → 2D

Flatten the three-dimensional `gridShape(row, column, rank)` into a two-dimensional matrix:

``` cpp
flattenGridShape = { row * column /* data dim (rows) */,  rank /* rank dim (columns) */}
```

### Step 2: Grouped Column-Major Traversal

Use `swizzleOffset = coreSplit[ROW_DIM]` (the core parallelism along the data dimension) as the group size:

1. **Grouping**: split the `ROW_DIM` dimension into groups by `swizzleOffset`
2. **Within-group traversal**: within each group, traverse `ROW_DIM` first and then `COL_DIM`, that is, the swizzleOffset data items along the `ROW_DIM` direction are assigned consecutively

```text
groupSize = swizzleOffset × numRanks
Within-group loopIdx → coord[COL] = groupOffset / inGroupRows   (ROW_DIM index)
              coord[ROW] = groupIdx * swizzleOffset + groupOffset % inGroupRows
```

The specific effect is shown in the figure:

![image](../../zh/comm_swizzle/comm_swizzle_animation_without_rank_shift.gif)

> [!NOTE]
> Configuration
>
> - GRID_ROW = 4             # gridShape.row
> - GRID_COL = 4             # gridShape.column
> - GRID_RANK = 4            # gridShape.rank
> - CORE_SPLIT_ROW = 8       # coreSplit.row  (data-dim parallelism)
> - CORE_SPLIT_COL = 1       # coreSplit.column > (rank-dim parallelism)
> - SWIZZLE_DIRECTION = 0    # 0: row-major swizzle

### Step 3: Rank Shift (Core Innovation)

Apply an **offset that depends on the row index** to the column index (rank dimension):

```cpp
uint32_t nStride = gridShape.rank() / coreSplit.column();
uint32_t offset = coord[1] * nStride;
coord[1] = (offset + offset / gridShape.rank() + coord[0]) % gridShape.rank();
```

Effect: **cores in different rows access different ranks under the same loopIdx**, staggering communication:

![image](../../zh/comm_swizzle/comm_swizzle_animation_with_rank_shift.gif)

> [!NOTE]
> Configuration
>
> - GRID_ROW = 4             # gridShape.row
> - GRID_COL = 4             # gridShape.column
> - GRID_RANK = 4            # gridShape.rank
> - CORE_SPLIT_ROW = 8       # coreSplit.row  (data-dim parallelism)
> - CORE_SPLIT_COL = 1       # coreSplit.column > (rank-dim parallelism)
> - SWIZZLE_DIRECTION = 0    # 0: row-major swizzle

### Step 4: Restore 2D → 3D

Restore the flattened coordinates into [DistMatrixCoord](../../../include/catccos/dist_coord.hpp):

```cpp
return DistMatrixCoord{coord[0] / gridShape.column(),   // row
                       coord[0] % gridShape.column(),   // column
                       coord[1]};                       // rank
```

## Algorithm Effect Illustration

Assume `gridShape = (2, 2, 4)` and `coreSplit = (2, 2)`:

| loopIdx | Flattened coordinates (data, rank) | rank after Shift | Final (row, col, rank) |
|---------|----------------------|-------------|----------------------|
| 0 | (0, 0) | 0 | (0, 0, 0) |
| 1 | (1, 0) | 1 | (0, 1, 1) |
| 2 | (0, 1) | 2 | (0, 0, 2) |
| 3 | (1, 1) | 3 | (0, 1, 3) |
| ... | ... | ... | ... |

> [!TIP]
> This effect is similar to **Latin Square** scheduling — at any moment, the ranks accessed by each core are as different as possible, maximizing communication bandwidth utilization.

## Design Goals

1. **Avoid communication conflicts**: Rank Shift ensures that different cores access different remote ranks in a staggered manner at the same moment
2. **Improve bandwidth utilization**: Grouped traversal + Rank Shift staggered access keeps the load on communication links even
3. **Support deterministic mode**: In `IS_DETERMINISTIC` mode, only one core is fixedly responsible for the data at the same position (the same data index) across different ranks, avoiding the situation where multiple cores transfer the data at the same position (the same data index), which makes the data arrival order uncontrollable. When transferring data of different ranks and using the `atomic add` operation to perform `reduce add`, this mode ensures the reproducibility of computation results.

   - As shown in the following figure, without deterministic computation, in step4 three cores operate in parallel on the data of the same data dimension of different ranks each time:

   ![image](../../zh/comm_swizzle/comm_swizzle_animation_non_deterministic.gif)

    - After deterministic computation is enabled, only one core operates on the data of one rank in step4 to step7, and the number of steps increases from 6 to 8:

    ![image](../../zh/comm_swizzle/comm_swizzle_animation_deterministic.gif)

> [!NOTE]
> Configuration
>
> - GRID_ROW = 4             # gridShape.row
> - GRID_COL = 4             # gridShape.column
> - GRID_RANK = 4            # gridShape.rank
> - CORE_SPLIT_ROW = 12      # coreSplit.row  (data-dim parallelism)
> - CORE_SPLIT_COL = 1       # coreSplit.column > (rank-dim parallelism)
> - SWIZZLE_DIRECTION = 0    # 0: row-major swizzle

## Simulation

Run `python comm_swizzle_animation.py` to simulate `comm_swizzle`. Modify it with the following configuration:

``` python
GRID_ROW = 4             # gridShape.row
GRID_COL = 4             # gridShape.column
GRID_RANK = 4            # gridShape.rank
CORE_SPLIT_ROW = 8       # coreSplit.row  (data-dim parallelism)
CORE_SPLIT_COL = 1       # coreSplit.column (rank-dim parallelism)
SWIZZLE_DIRECTION = 0    # 0: row-major swizzle
IS_DETERMINISTIC = False # false: not deterministic
```
