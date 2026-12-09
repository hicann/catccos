# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

add_library(TlaDistCompilePipeline STATIC TlaDistCompilePipeline.cpp)
set_target_properties(TlaDistCompilePipeline PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(TlaDistCompilePipeline
  PUBLIC
    "${TLA_DIST_DSL_MLIR_SOURCE_DIR}/include"
  PRIVATE
    "${CATLASS_TLA_DSL_ROOT}/csrc/mlir/include"
    "${CATLASS_TLA_DSL_ROOT}/csrc/mlir/lib"
    "${TLA_DIST_UPSTREAM_MLIR_BINARY_DIR}/tblgen"
)
target_link_libraries(TlaDistCompilePipeline PUBLIC TlaDistPasses TlaCompilePipeline)
add_dependencies(TlaDistCompilePipeline TlaDistPasses TlaCompilePipeline)

# Only the downstream objects belong in the plugin. All MLIR, TLA and LLVM
# symbols resolve against the aggregate already loaded by catlass._mlir.
Python3_add_library(_pipeline MODULE PythonExtension.cpp WITH_SOABI)
target_compile_definitions(_pipeline PRIVATE "MLIR_PYTHON_PACKAGE_PREFIX=catlass._mlir.")
target_include_directories(_pipeline PRIVATE
  "${TLA_DIST_DSL_MLIR_SOURCE_DIR}/include" "${CATLASS_TLA_DSL_ROOT}/csrc/mlir/include" ${MLIR_INCLUDE_DIRS})
target_link_libraries(_pipeline PRIVATE $<TARGET_FILE:TlaDistCompilePipeline> $<TARGET_FILE:TlaDistPasses>
  $<TARGET_FILE:CatlassAggregateCAPI>)
add_dependencies(_pipeline TlaDistCompilePipeline TlaDistPasses CatlassAggregateCAPI)
set_target_properties(_pipeline PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${TLA_DIST_PYTHON_OUTPUT_DIR}"
  BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN/../../catlass/_mlir/_mlir_libs")
