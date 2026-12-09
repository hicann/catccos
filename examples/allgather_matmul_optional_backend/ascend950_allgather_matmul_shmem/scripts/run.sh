#!/bin/bash
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
set -eo pipefail

CURRENT_DIR=$(pwd)
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../../.." &>/dev/null && pwd)
UTILS_PATH="${PROJECT_ROOT}/examples/utils"
CSV_FILE="${SCRIPT_DIR}/test_shapes.csv"

if [ "$#" -ne 1 ] || [ -z "$1" ]; then
    echo "Usage: bash scripts/run.sh <device_list>"
    exit 1
fi

SHMEM_ENV="${PROJECT_ROOT}/3rdparty/shmem/install/set_env.sh"
if [ ! -f "${SHMEM_ENV}" ]; then
    echo "[ERROR] SHMEM environment ${SHMEM_ENV} not found. Please build SHMEM first."
    exit 1
fi
source "${SHMEM_ENV}" || {
    echo "[ERROR] Sourcing set_env.sh in $PROJECT_ROOT/3rdparty/shmem/install failed."
    exit 1
}

IFS=',' read -ra DEVICE_ID_LIST <<< "$1"
RANK_SIZE=${#DEVICE_ID_LIST[@]}
if [ "$RANK_SIZE" -lt 1 ] || [ "$RANK_SIZE" -gt 8 ]; then
    echo "Rank size is illegal"
    exit 1
fi

cd "${PROJECT_ROOT}/examples/allgather_matmul_optional_backend/ascend950_allgather_matmul_shmem"

mkdir -p ./out
DATA_DIR=$(realpath ./out)
echo "DATA_DIR: $DATA_DIR"
EXEC_BIN="${PROJECT_ROOT}/build_a5/bin/ascend950_allgather_matmul_shmem"
if [ ! -x "${EXEC_BIN}" ]; then
    echo "[ERROR] Executable ${EXEC_BIN} not found. Please run scripts/build.sh first."
    exit 1
fi

tail -n +2 "$CSV_FILE" | while IFS=',' read -r M K N; do
    echo "Processing test case: M=${M}, K=${K}, N=${N}"

    #Generate golden data
    rm -rf ./out/*.bin
    python3 "${UTILS_PATH}/gen_data.py" "agmm" 1 "${RANK_SIZE}" "${M}" "${N}" "${K}" 0 0 "${DATA_DIR}"

    # Set necessary parameters
    IPPORT="tcp://127.0.0.1:8788"

    # Start Process
    pids=()
    for (( idx = 0; idx < ${RANK_SIZE}; idx = idx + 1 )); do
        "${EXEC_BIN}" "$RANK_SIZE" "$idx" "$IPPORT" "$M" "$N" "$K" "${DATA_DIR}" "$1" &
        pids+=("$!")
    done

    # Wait until all process exit
    rank_status=0
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then
            rank_status=1
        fi
    done
    if [ "${rank_status}" -ne 0 ]; then
        echo "[ERROR] ascend950_allgather_matmul_shmem failed for M=${M}, K=${K}, N=${N}"
        exit 1
    fi

    # Verify output
    python3 "${UTILS_PATH}/verify_result.py" \
        "${DATA_DIR}/output.bin" "${DATA_DIR}/golden.bin" 1 "${M}" "${N}" "${K}"
done

cd "${CURRENT_DIR}"
