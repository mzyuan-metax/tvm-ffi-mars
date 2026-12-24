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
"""Test 04 — tvm_ffi call chain: global registry + packed function calls.

Run conditions
--------------
- Interpreter: venv with ``apache-tvm-ffi`` (mars build) installed;
  no torch / GPU required.

Verifies the FFI call chain carries hpcc-capable values end to end:
``register_global_func`` / ``get_global_func`` / ``Function`` packed calls
with Tensor arguments and device round trips.

Run: ``python mars/tests/test_04_call_chain.py`` (or via ``run_all.sh``).
"""

from __future__ import annotations

import tvm_ffi
from tvm_ffi import Device, from_dlpack, get_global_func, register_global_func

PASS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS
    assert cond, f"FAIL: {name} {detail}"
    PASS += 1
    print(f"  [pass] {name}")


def _echo_device(device_type: int, device_id: int) -> "tvm_ffi.Device":
    return Device(device_type, device_id)


def _add_shapes(*shapes) -> tuple:
    total = 0
    for s in shapes:
        total += len(s)
    return total


def _raise() -> None:
    raise ValueError("boom")


def test_registry_call_chain() -> None:
    register_global_func("tvm_ffi_mars_test.echo_device", _echo_device)
    fn = get_global_func("tvm_ffi_mars_test.echo_device")
    check("get_global_func returns Function", isinstance(fn, tvm_ffi.Function),
          f"got {type(fn)!r}")
    # hpcc device survives a packed call round trip (int device type in,
    # Device object out).
    out = fn(19, 0)
    check("packed call returns hpcc Device", out == Device("hpcc", 0),
          f"got {out!r}")
    out2 = fn(20, 1)
    check("packed call returns hpcc_host Device",
          out2.type == "hpcc_host" and out2.index == 1, f"got {out2!r}")
    # metadata query
    meta = tvm_ffi.get_global_func_metadata("tvm_ffi_mars_test.echo_device")
    check("global func metadata queryable", isinstance(meta, dict),
          f"got {type(meta)!r}")


def test_tensor_arg_call() -> None:
    # A packed function receiving/returning a DLPack-backed tensor: the
    # tensor type converter is the same path hpcc GPU tensors travel.
    import array

    def _sum_ints(x):
        # x arrives as a tvm_ffi Tensor (CPU); read via dlpack-free path
        return x.shape

    register_global_func("tvm_ffi_mars_test.shape_of", _sum_ints)
    fn = get_global_func("tvm_ffi_mars_test.shape_of")
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is None:
        print("  [skip] numpy unavailable for tensor-arg call")
        return
    t = from_dlpack(np.arange(12, dtype="int32").reshape(3, 4))
    out = fn(t)
    check("tensor arg call returns shape", tuple(out) == (3, 4), f"got {out}")
    del array


def test_error_propagation() -> None:
    register_global_func("tvm_ffi_mars_test.raise", _raise)
    fn = get_global_func("tvm_ffi_mars_test.raise")
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        check("error propagates through packed call", "boom" in str(e),
              f"got {e!r}")
    else:
        check("error propagates through packed call", False)


def test_remove_global_func() -> None:
    tvm_ffi.remove_global_func("tvm_ffi_mars_test.echo_device")
    check("removed func missing",
          get_global_func("tvm_ffi_mars_test.echo_device",
                          allow_missing=True) is None)


def main() -> None:
    print(f"test_04_call_chain (tvm_ffi {tvm_ffi.__version__})")
    test_registry_call_chain()
    test_tensor_arg_call()
    test_error_propagation()
    test_remove_global_func()
    print(f"TEST_04_PASS {PASS}/{PASS}")


if __name__ == "__main__":
    main()