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
"""Test 01 — first-class hpcc device type: enumeration and attributes.

Run conditions
--------------
- Interpreter: venv with ``apache-tvm-ffi`` (mars build) installed
  (default ``/home/test/tvmffi-test-venv``); no torch / GPU required.
- Pure type-layer checks: device enum values, name mapping, attributes.

Run: ``python mars/tests/test_01_device_type.py`` (or via ``run_all.sh``).
"""

from __future__ import annotations

import tvm_ffi
from tvm_ffi import DLDeviceType, Device

PASS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS
    assert cond, f"FAIL: {name} {detail}"
    PASS += 1
    print(f"  [pass] {name}")


def test_enum_values() -> None:
    check("kDLHPCC == 19", int(DLDeviceType.kDLHPCC) == 19,
          f"got {int(DLDeviceType.kDLHPCC)}")
    check("kDLHPCCHost == 20", int(DLDeviceType.kDLHPCCHost) == 20,
          f"got {int(DLDeviceType.kDLHPCCHost)}")
    check("kDLHPCC is IntEnum member",
          isinstance(DLDeviceType.kDLHPCC, DLDeviceType))


def test_device_construction() -> None:
    d = Device("hpcc")
    check("Device('hpcc') type", d.type == "hpcc", f"got {d.type!r}")
    check("Device('hpcc') default index 0", d.index == 0, f"got {d.index}")
    d1 = Device("hpcc", 1)
    check("Device('hpcc', 1) index", d1.index == 1, f"got {d1.index}")
    d2 = Device(19, 0)
    check("Device(19, 0) == Device('hpcc', 0)", d2 == d, f"{d2!r} vs {d!r}")
    d3 = Device("hpcc:2")
    check("Device('hpcc:2') parsed", d3.type == "hpcc" and d3.index == 2,
          f"got {d3!r}")


def test_name_mapping() -> None:
    check("type->name hpcc", str(Device("hpcc", 0)) == "hpcc:0",
          f"got {str(Device('hpcc', 0))!r}")
    check("repr contains hpcc", "hpcc" in repr(Device("hpcc", 0)),
          f"got {repr(Device('hpcc', 0))!r}")
    check("dlpack_device_type hpcc",
          Device("hpcc", 0).dlpack_device_type() == int(DLDeviceType.kDLHPCC))
    # hpcc_host: type->name direction only (upstream parity: no *_host
    # entries in the name->type map for cuda/rocm either).
    host = Device(int(DLDeviceType.kDLHPCCHost), 0)
    check("kDLHPCCHost roundtrip via int",
          Device(int(host.dlpack_device_type()), host.index).type == "hpcc_host",
          f"got {Device(int(host.dlpack_device_type()), host.index).type!r}")


def test_equality_hash() -> None:
    a, b = Device("hpcc", 0), Device("hpcc", 0)
    check("eq same device", a == b)
    check("neq different index", a != Device("hpcc", 1))
    check("neq different type", a != Device("cpu", 0))
    check("hash consistent", hash(a) == hash(b))
    check("usable as dict key", {a: 1}[b] == 1)


def test_invalid() -> None:
    try:
        Device("not_a_device")
    except ValueError:
        check("unknown device raises ValueError", True)
    else:
        check("unknown device raises ValueError", False)


def main() -> None:
    print(f"test_01_device_type (tvm_ffi {tvm_ffi.__version__})")
    test_enum_values()
    test_device_construction()
    test_name_mapping()
    test_equality_hash()
    test_invalid()
    print(f"TEST_01_PASS {PASS}/{PASS}")


if __name__ == "__main__":
    main()