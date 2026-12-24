#!/usr/bin/env bash
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# One-click functional test suite for tvm-ffi-mars (hpcc device type).
#
# Run conditions:
#   - Mars GPU machine with HPCC SDK; GPU1 reserved for testing.
#   - GPU lock convention: acquire the card BEFORE invoking this script,
#     e.g.  flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh
#     (this script does not self-lock, to avoid nesting deadlocks).
#   - Interpreters (override via env):
#       TVMFFI_VENV   venv with apache-tvm-ffi (mars build)  [tests 01/02/04]
#       TILELANG_VENV venv with tilelang + apache-tvm-ffi + torch [tests 03/05]
#   - HPCC_PATH is exported here BEFORE any python/torch import (mars torch
#     gates USE_HPCC on it); each test file also setdefaults it as fallback.
#
# Expected output: one TEST_0N_PASS line per test file; final ALL_PASS.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export LD_LIBRARY_PATH="${HPCC_PATH}/ompi/lib:${LD_LIBRARY_PATH:-}"
# Test on the reserved test GPU only.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

TVMFFI_VENV="${TVMFFI_VENV:-/home/test/tvmffi-test-venv}"
TILELANG_VENV="${TILELANG_VENV:-/home/test/tileops-venv}"
PY_FFI="${TVMFFI_VENV}/bin/python"
PY_TL="${TILELANG_VENV}/bin/python"

PASS=0
FAIL=0
declare -a RESULTS=()

run_test() {
  local name="$1" py="$2" script="$3"
  if [ ! -x "$py" ]; then
    RESULTS+=("SKIP $name (interpreter $py missing)")
    echo "== SKIP $name: interpreter $py missing"
    return
  fi
  echo "== RUN $name ($script)"
  if "$py" "${HERE}/${script}"; then
    RESULTS+=("PASS $name")
    PASS=$((PASS + 1))
  else
    RESULTS+=("FAIL $name")
    FAIL=$((FAIL + 1))
  fi
}

run_test test_01_device_type      "$PY_FFI" test_01_device_type.py
run_test test_02_stream_remap     "$PY_FFI" test_02_stream_remap.py
run_test test_04_call_chain       "$PY_FFI" test_04_call_chain.py
run_test test_03_dlpack_exchange  "$PY_TL"  test_03_dlpack_exchange.py
run_test test_05_tilelang_abi     "$PY_TL"  test_05_tilelang_abi.py

echo
echo "=================== SUMMARY ==================="
for r in "${RESULTS[@]}"; do echo "  $r"; done
echo "  passed=$PASS failed=$FAIL"
if [ "$FAIL" -eq 0 ]; then
  echo "ALL_PASS"
  exit 0
else
  echo "ALL_FAIL"
  exit 1
fi