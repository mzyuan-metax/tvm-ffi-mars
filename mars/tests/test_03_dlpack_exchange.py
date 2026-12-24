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
"""Test 03 — DLPack tensor exchange (CPU + Mars GPU via torch).

Run conditions
--------------
- Interpreter: venv with ``apache-tvm-ffi`` (mars build) **and** torch
  (default ``/home/test/tileops-venv``); Mars GPU required (GPU part).
- ``HPCC_PATH`` must be exported **before** importing torch (mars torch
  gates ``USE_HPCC`` on it); this file sets it as a fallback and
  ``run_all.sh`` exports it process-wide.

Covers: from_dlpack exchange (CPU / GPU), Tensor.__dlpack__ /
__dlpack_device__ round trip, hpcc device representation of GPU tensors,
``tvm_ffi.use_torch_stream`` integration.

Run: ``python mars/tests/test_03_dlpack_exchange.py`` (or via ``run_all.sh``).
"""

from __future__ import annotations

import os

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch  # noqa: E402  (HPCC_PATH must be set before torch import)

import tvm_ffi  # noqa: E402
from tvm_ffi import DLDeviceType, Device, from_dlpack  # noqa: E402

PASS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS
    assert cond, f"FAIL: {name} {detail}"
    PASS += 1
    print(f"  [pass] {name}")


def test_cpu_roundtrip() -> None:
    x = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    t = from_dlpack(x)
    check("cpu from_dlpack shape", tuple(t.shape) == (4, 6), f"got {t.shape}")
    check("cpu from_dlpack device", t.device == Device("cpu", 0),
          f"got {t.device!r}")
    check("cpu from_dlpack dtype", str(t.dtype) == "float32",
          f"got {t.dtype}")
    # exchange back out and compare
    y = torch.from_dlpack(t._to_dlpack())
    check("cpu roundtrip data", torch.equal(x, y))
    # __dlpack__ protocol path
    z = torch.from_dlpack(t.__dlpack__())
    check("cpu __dlpack__ roundtrip", torch.equal(x, z))
    check("__dlpack_device__ cpu", t.__dlpack_device__() == (int(DLDeviceType.kDLCPU), 0),
          f"got {t.__dlpack_device__()}")


def test_gpu_exchange() -> None:
    if not torch.cuda.is_available():
        print("  [skip] torch.cuda unavailable")
        return
    a = torch.randn(128, 256, device="cuda", dtype=torch.float32)
    t = from_dlpack(a)
    dev = t.device
    check("gpu from_dlpack shape", tuple(t.shape) == (128, 256),
          f"got {t.shape}")
    # The exchanged tensor must carry a device recognized by the FFI layer;
    # on the mars stack GPU tensors are represented with the hpcc device
    # family (kDLHPCC) or the CUDA-compatible enum remapped to it.
    check("gpu device in hpcc family",
          dev.type in ("hpcc", "cuda"), f"got {dev!r}")
    check("gpu device type is int-enum",
          isinstance(dev.dlpack_device_type(), int))
    # roundtrip back to torch, data preserved
    b = torch.from_dlpack(t._to_dlpack())
    check("gpu roundtrip data", torch.equal(a, b))
    check("gpu roundtrip device preserved", b.device.type == a.device.type,
          f"{b.device!r} vs {a.device!r}")
    print(f"  [info] torch cuda device: {a.device!r}; "
          f"tvm_ffi gpu device: {dev!r} "
          f"(dlpack_device_type={t.__dlpack_device__()})")


def test_torch_stream_integration() -> None:
    if not torch.cuda.is_available():
        print("  [skip] torch.cuda unavailable")
        return
    s = torch.cuda.Stream()
    with tvm_ffi.use_torch_stream(torch.cuda.stream(s)):
        got = tvm_ffi.get_raw_stream(Device("hpcc", 0))
        check("torch stream visible via hpcc device",
              got == s.cuda_stream, f"got {got:#x} expected {s.cuda_stream:#x}")
    check("after torch stream context restored",
          tvm_ffi.get_raw_stream(Device("hpcc", 0)) == 0,
          f"got {tvm_ffi.get_raw_stream(Device('hpcc', 0))}")


def main() -> None:
    print(f"test_03_dlpack_exchange (tvm_ffi {tvm_ffi.__version__}, "
          f"torch {torch.__version__})")
    test_cpu_roundtrip()
    test_gpu_exchange()
    test_torch_stream_integration()
    print(f"TEST_03_PASS {PASS}/{PASS}")


if __name__ == "__main__":
    main()