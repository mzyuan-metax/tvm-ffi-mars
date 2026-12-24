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
# Offline-aware dependency install for tvm-ffi-mars.
#
# Usage:
#   bash mars/scripts/install_deps.sh [VENV_DIR]
#
# Behavior:
#   - If a local wheelhouse dir exists (WHEELHOUSE env or ./wheelhouse),
#     install fully offline: pip install --no-index --find-links.
#   - Otherwise fall back to the configured package index (online).
#   - Installs: the built apache-tvm-ffi wheel from dist/ (if present)
#     plus mars/requirements.txt entries.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
VENV="${1:-${ROOT}/.venv-test}"
WHEELHOUSE="${WHEELHOUSE:-${ROOT}/wheelhouse}"

PY="${VENV}/bin/python"
if [ ! -x "$PY" ]; then
  echo "venv not found: ${VENV} (create with: python3 -m venv ${VENV})" >&2
  exit 1
fi

PIP_ARGS=(install --upgrade pip)
if [ -d "$WHEELHOUSE" ]; then
  echo "[install_deps] offline mode: wheelhouse=${WHEELHOUSE}"
  PIP_ARGS+=(--no-index --find-links "$WHEELHOUSE")
else
  echo "[install_deps] online mode (no wheelhouse at ${WHEELHOUSE})"
fi

# 1) requirements.txt entries
"$PY" -m pip install "${PIP_ARGS[@]}" -r "${ROOT}/mars/requirements.txt"

# 2) the package under test, if a wheel was built
WHL="$(ls -1 "${ROOT}"/dist/apache_tvm_ffi-*.whl 2>/dev/null | tail -1 || true)"
if [ -n "$WHL" ]; then
  echo "[install_deps] installing ${WHL}"
  "$PY" -m pip install "${PIP_ARGS[@]}" --force-reinstall "$WHL"
else
  echo "[install_deps] no dist/apache_tvm_ffi-*.whl found; skip package install"
fi

"$PY" -c "import tvm_ffi; print('tvm_ffi', tvm_ffi.__version__, 'OK')"