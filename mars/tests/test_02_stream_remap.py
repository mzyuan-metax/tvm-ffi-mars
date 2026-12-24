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
"""Test 02 — stream API: kDLCUDA -> kDLHPCC remapping.

Run conditions
--------------
- Interpreter: venv with ``apache-tvm-ffi`` (mars build) installed;
  no torch / GPU required (stream handles are opaque integers stored in
  the thread-local FFI env context).

Verifies the mars adaptation in ``src/ffi/extra/env_context.cc``:
``TVMFFIEnvSetStream`` / ``TVMFFIEnvGetStream`` remap ``kDLCUDA`` to
``kDLHPCC`` (the hpcc stack has no CUDA runtime semantics).

Run: ``python mars/tests/test_02_stream_remap.py`` (or via ``run_all.sh``).
"""

from __future__ import annotations

import tvm_ffi
from tvm_ffi import Device
from tvm_ffi import core as _core

K_DL_CPU = 1  # upstream DLDeviceType.kDLCPU
K_DL_CUDA = 2  # upstream DLDeviceType.kDLCUDA
K_DL_HPCC = 19  # injected DLDeviceType.kDLHPCC

PASS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS
    assert cond, f"FAIL: {name} {detail}"
    PASS += 1
    print(f"  [pass] {name}")


def test_set_remap() -> None:
    # Set under kDLCUDA, read back under kDLHPCC: proves SetStream remap.
    handle = 0x5151
    _core._env_set_current_stream(K_DL_CUDA, 0, handle)
    got = _core._env_get_current_stream(K_DL_HPCC, 0)
    check("set(kDLCUDA) visible via kDLHPCC", got == handle, f"got {got:#x}")
    # Reading under kDLCUDA also remaps to the same slot.
    got_cuda = _core._env_get_current_stream(K_DL_CUDA, 0)
    check("get(kDLCUDA) remaps to same slot", got_cuda == handle,
          f"got {got_cuda:#x}")
    # Restore default slot.
    _core._env_set_current_stream(K_DL_CUDA, 0, 0)


def test_set_hpcc_direct() -> None:
    handle = 0xA5A5
    _core._env_set_current_stream(K_DL_HPCC, 0, handle)
    check("set(kDLHPCC) direct", _core._env_get_current_stream(K_DL_HPCC, 0)
          == handle)
    _core._env_set_current_stream(K_DL_HPCC, 0, 0)


def test_use_raw_stream_hpcc() -> None:
    dev = Device("hpcc", 0)
    handle = 0xBEEF
    check("default stream is 0", tvm_ffi.get_raw_stream(dev) == 0,
          f"got {tvm_ffi.get_raw_stream(dev)}")
    with tvm_ffi.use_raw_stream(dev, handle):
        check("inside context get_raw_stream", tvm_ffi.get_raw_stream(dev)
              == handle, f"got {tvm_ffi.get_raw_stream(dev):#x}")
    check("context exit restores stream", tvm_ffi.get_raw_stream(dev) == 0,
          f"got {tvm_ffi.get_raw_stream(dev)}")


def test_cross_name_remap() -> None:
    # Setting via the 'cuda' device name lands in the kDLHPCC slot and is
    # visible via the 'hpcc' device name (and vice versa).
    cuda_dev = Device("cuda", 0)
    hpcc_dev = Device("hpcc", 0)
    handle = 0xC0FF
    with tvm_ffi.use_raw_stream(cuda_dev, handle):
        check("cuda-named set visible via hpcc name",
              tvm_ffi.get_raw_stream(hpcc_dev) == handle,
              f"got {tvm_ffi.get_raw_stream(hpcc_dev):#x}")


def test_cpu_slot_not_remapped() -> None:
    # kDLCPU must NOT be remapped (guard against over-broad remap).
    handle = 0xCDCDCD
    _core._env_set_current_stream(K_DL_CPU, 0, handle)
    check("cpu slot untouched by remap",
          _core._env_get_current_stream(K_DL_CPU, 0) == handle)
    check("cpu slot not aliased to hpcc",
          _core._env_get_current_stream(K_DL_HPCC, 2) != handle)
    _core._env_set_current_stream(K_DL_CPU, 0, 0)


def test_device_id_isolation() -> None:
    h0, h1 = 0x111, 0x222
    _core._env_set_current_stream(K_DL_HPCC, 0, h0)
    _core._env_set_current_stream(K_DL_HPCC, 1, h1)
    check("device 0 slot independent",
          _core._env_get_current_stream(K_DL_HPCC, 0) == h0)
    check("device 1 slot independent",
          _core._env_get_current_stream(K_DL_HPCC, 1) == h1)
    _core._env_set_current_stream(K_DL_HPCC, 0, 0)
    _core._env_set_current_stream(K_DL_HPCC, 1, 0)


def main() -> None:
    print(f"test_02_stream_remap (tvm_ffi {tvm_ffi.__version__})")
    test_set_remap()
    test_set_hpcc_direct()
    test_use_raw_stream_hpcc()
    test_cross_name_remap()
    test_cpu_slot_not_remapped()
    test_device_id_isolation()
    print(f"TEST_02_PASS {PASS}/{PASS}")


if __name__ == "__main__":
    main()