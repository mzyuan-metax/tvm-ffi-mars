#!/usr/bin/env python3
"""tvm-ffi-mars perf baseline (host-side FFI overhead, CPU-only).

tvm-ffi-mars is the FFI/tensor-exchange layer (Device type, DLPack exchange,
packed calls); its perf surface is host-side call/conversion overhead, not
device kernels. Measures import cost, device-type resolution, CPU tensor
DLPack round-trip, and packed-function call overhead.

Usage:
  python mars/benchmarks/mars_perf.py
"""
import statistics
import time

t0 = time.perf_counter()
import tvm_ffi
t_import = time.perf_counter() - t0

from tvm_ffi import core

t0 = time.perf_counter()
for _ in range(1000):
    core.Device(core.DLDeviceType.kDLHPCC, 0)
t_device = (time.perf_counter() - t0) / 1000

import torch
x = torch.randn(1024, dtype=torch.float32)
t0 = time.perf_counter()
for _ in range(1000):
    t = core.from_dlpack(x)
t_dlpack = (time.perf_counter() - t0) / 1000

import tvm_ffi as _tf
f = None
for _name in ("device_api.cpu", "device_api.hpcc"):
    try:
        f = _tf.get_global_func(_name)
        break
    except Exception:
        continue
if f is not None:
    t0 = time.perf_counter()
    for _ in range(1000):
        f()
    t_call = (time.perf_counter() - t0) / 1000
else:
    t_call = float("nan")

print(f"import_s={t_import:.4f}")
print(f"device_create_us={t_device*1e6:.2f}")
print(f"dlpack_roundtrip_us={t_dlpack*1e6:.2f}")
print(f"packed_call_us={t_call*1e6:.2f}")
print("TVMDFFI_PERF_OK")
