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
"""Test 05 — ABI pairing with tilelang-mars: kernel via tvm_ffi on hpcc.

Run conditions
--------------
- Interpreter: venv with ``tilelang`` (0.1.13+mars) and ``apache-tvm-ffi``
  (>=0.1.11,<0.1.13, mars build) both installed (default
  ``/home/test/tileops-venv``); Mars GPU required.
- ``HPCC_PATH`` must be exported **before** importing torch;
  ``LD_LIBRARY_PATH`` must include ``$HPCC_PATH/ompi/lib`` (tilelang
  import needs libmpi.so.40). ``run_all.sh`` sets both.

Verifies the tilelang -> tvm_ffi ABI pairing end to end: tilelang compiles
kernels for the hpcc target with ``execution_backend="tvm_ffi"`` (module
loaded through the tvm_ffi module loader, tensors exchanged via DLPack),
and kernels execute on the Mars GPU with correct results. Also passes a
``tvm_ffi.Tensor`` (produced by ``from_dlpack``) directly as a kernel
argument — the cross-package tensor exchange path.

Run: ``python mars/tests/test_05_tilelang_abi.py`` (or via ``run_all.sh``).
"""

from __future__ import annotations

import os

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")
os.environ.setdefault(
    "TILELANG_CACHE_DIR",
    os.path.join(os.path.expanduser("~"), ".tilelang-cache-tvmffi-tests"),
)

import torch  # noqa: E402  (HPCC_PATH must be set before torch import)

import tilelang  # noqa: E402
import tilelang.language as T  # noqa: E402
import tvm_ffi  # noqa: E402
from tvm_ffi import from_dlpack  # noqa: E402

PASS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS
    assert cond, f"FAIL: {name} {detail}"
    PASS += 1
    print(f"  [pass] {name}")


def test_versions_pair() -> None:
    check("tilelang version", tilelang.__version__.startswith("0.1.13"),
          f"got {tilelang.__version__}")
    check("tvm_ffi version in pair range",
          tvm_ffi.__version__.startswith("0.1.11"),
          f"got {tvm_ffi.__version__}")
    check("torch cuda available", torch.cuda.is_available())


def test_elementwise_add_tvm_ffi_backend() -> None:
    @tilelang.jit(out_idx=[-1], execution_backend="tvm_ffi")
    def add_kernel(M, N, block_N=128):
        @T.prim_func
        def main(
            A: T.Tensor((M, N), "float32"),
            B: T.Tensor((M, N), "float32"),
            C: T.Tensor((M, N), "float32"),
        ):
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, 1),
                          threads=128) as (bx, by):
                for i, j in T.Parallel(1, block_N):
                    C[by, bx * block_N + j] = (
                        A[by, bx * block_N + j] + B[by, bx * block_N + j]
                    )

        return main

    k = add_kernel(256, 1024)
    a = torch.randn(256, 1024, device="cuda", dtype=torch.float32)
    b = torch.randn(256, 1024, device="cuda", dtype=torch.float32)
    c = k(a, b)
    ref = a + b
    check("add kernel exact", torch.allclose(c, ref, rtol=1e-5, atol=1e-6),
          f"max_abs_err={(c - ref).abs().max().item()}")


def test_tvm_ffi_tensor_as_kernel_arg() -> None:
    # Cross-package exchange: hand the kernel a tvm_ffi.Tensor obtained
    # via from_dlpack (the same converter path hpcc GPU tensors use).
    @tilelang.jit(out_idx=[-1], execution_backend="tvm_ffi")
    def mul_kernel(M, N, block_N=128):
        @T.prim_func
        def main(
            A: T.Tensor((M, N), "float32"),
            B: T.Tensor((M, N), "float32"),
            C: T.Tensor((M, N), "float32"),
        ):
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, 1),
                          threads=128) as (bx, by):
                for i, j in T.Parallel(1, block_N):
                    C[by, bx * block_N + j] = (
                        A[by, bx * block_N + j] * B[by, bx * block_N + j]
                    )

        return main

    k = mul_kernel(128, 512)
    a = torch.randn(128, 512, device="cuda", dtype=torch.float32)
    b = torch.randn(128, 512, device="cuda", dtype=torch.float32)
    ta, tb = from_dlpack(a), from_dlpack(b)
    check("from_dlpack gpu tensor device recognized",
          ta.device.type in ("hpcc", "cuda"), f"got {ta.device!r}")
    c = k(ta, tb)
    ref = a * b
    check("kernel accepts tvm_ffi.Tensor args",
          torch.allclose(c, ref, rtol=1e-5, atol=1e-6),
          f"max_abs_err={(c - ref).abs().max().item()}")


def test_f32_matmul_tf32_tolerance() -> None:
    # hpcc backend lowers f32 gemm to the Tensor Core TF32 path (no SIMT
    # f32 fallback); compare against fp64 reference with TF32-level
    # tolerance (skill-established caliber).
    @tilelang.jit(out_idx=[-1], execution_backend="tvm_ffi")
    def matmul(M, N, K, block_M=128, block_N=128, block_K=32):
        @T.prim_func
        def main(
            A: T.Tensor((M, K), "float32"),
            B: T.Tensor((K, N), "float32"),
            C: T.Tensor((M, N), "float32"),
        ):
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M),
                          threads=128) as (bx, by):
                A_shared = T.alloc_shared((block_M, block_K), "float32")
                B_shared = T.alloc_shared((block_K, block_N), "float32")
                C_local = T.alloc_fragment((block_M, block_N), "float32")
                T.clear(C_local)
                for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                    T.copy(A[by * block_M, k * block_K], A_shared)
                    T.copy(B[k * block_K, bx * block_N], B_shared)
                    T.gemm(A_shared, B_shared, C_local)
                T.copy(C_local, C[by * block_M, bx * block_N])

        return main

    M = N = K = 256
    k = matmul(M, N, K)
    a = torch.randn(M, K, device="cuda", dtype=torch.float32)
    b = torch.randn(K, N, device="cuda", dtype=torch.float32)
    c = k(a, b)
    ref = (a.double() @ b.double()).float()
    max_err = (c - ref).abs().max().item()
    check("f32 matmul TF32-level accuracy",
          torch.allclose(c, ref, rtol=1e-2, atol=1e-1),
          f"max_abs_err={max_err}")


def main() -> None:
    print(f"test_05_tilelang_abi (tilelang {tilelang.__version__}, "
          f"tvm_ffi {tvm_ffi.__version__}, torch {torch.__version__})")
    test_versions_pair()
    test_elementwise_add_tvm_ffi_backend()
    test_tvm_ffi_tensor_as_kernel_arg()
    test_f32_matmul_tf32_tolerance()
    print(f"TEST_05_PASS {PASS}/{PASS}")


if __name__ == "__main__":
    main()