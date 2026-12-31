[中文版](README_CN.md)

# tvm-ffi-mars

## 1. Overview

**Apache TVM FFI** is the Python/C++ FFI and DLPack tensor-exchange layer of the
TVM ecosystem: a stable C ABI, a C++17 API, Python/Rust bindings, and core
abstractions (type-erased values, reference-counted objects, packed functions).
This repository is the **Mars HTHPCC (hpcc) source port** of TVM FFI:

1. Adds a first-class `hpcc` device type on top of upstream, so the FFI/DLPack
   layer can represent and exchange Mars HTHPCC GPU tensors.
2. Injection-style adaptation: the hpcc enum is injected into the upstream
   dlpack submodule via a CMake configure hook (the submodule stays
   upstream-pristine).
3. Verified on real Mars GPU hardware.

> Upstream source: [apache/tvm-ffi](https://github.com/apache/tvm-ffi) (Apache-2.0).
> Version line and release identifiers live in tags and [AGENTS.md](AGENTS.md);
> upstream README backup: [mars/README.orig.md](mars/README.orig.md).

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 0.1.11 | Only version line: first-class hpcc device type + injection-style adaptation |

## 2. Features

**Supported**:

1. First-class `hpcc` device type: `Device('hpcc')` / `DLDeviceType.kDLHPCC`
   wired into device enumeration and DLPack exchange.
2. Injection-style adaptation: the hpcc enum is injected into the upstream
   dlpack submodule via a CMake configure hook (the submodule stays
   upstream-pristine).
3. abi3 wheel distribution; Python/C++ name mapping and stream API adaptation
   (`kDLCUDA` → `kDLHPCC` remap).
4. Pairing with tilelang-mars (ABI pairing constraint in AGENTS.md).

**Not supported / known limitations**:

1. The hpcc device type is a local extension of upstream DLPack; it is not
   interoperable with the upstream official device enum.
2. This package is the FFI/DLPack type layer only — no compute kernels, no
   quantization paths (dtype/quantization capability is decided by consumers in
   their kernel layer).
3. The stream API remaps `kDLCUDA` to `kDLHPCC` (the hpcc stack has no CUDA
   runtime semantics).

## 3. Functionality

1. Represent Mars GPU tensors in the FFI layer (`Device('hpcc')`,
   `DLDeviceType.kDLHPCC`).
2. Exchange tensors via DLPack (torch ↔ FFI, CPU + GPU).
3. Stream API remap for the hpcc stack (set `kDLCUDA` → get `kDLHPCC`).
4. Serve as the FFI base for consumers such as tilelang-mars.

**Test coverage** (this project only involves the function-API category — the
FFI/DLPack type layer; no operators/CLI/service/Web):

| Category | Coverage | List |
|---|---|---|
| Function API | 31/36 = 86.1% support | [api-coverage.md](mars/reports/api-coverage.md) |

> Real-card run: 5/5 test files PASS (56 assertions) — device & device type
> 9/9, DLPack exchange 6/6, stream remap 7/7, FFI call chain 5/5, tilelang-mars
> ABI pairing 4/4; the 5 unsupported items (intentional trim / out of scope /
> upstream not implemented, each with reason) are listed in the report. Test
> code: [mars/tests/](mars/tests/) (one-click `bash mars/tests/run_all.sh`).

## 4. Prompt

Copy the following prompt to your AI agent (full version and constraints:
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Build and verify tvm-ffi-mars on a Mars HTHPCC real-machine environment:
git submodule update --init --recursive --depth 1 3rdparty/dlpack 3rdparty/libbacktrace
SETUPTOOLS_SCM_PRETEND_VERSION=<version> pip wheel . --no-deps --no-build-isolation -w dist
pip install --force-reinstall dist/apache_tvm_ffi-*.whl
flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh   # expect ALL_PASS
```

## 5. Build

Prerequisites: C++17 compiler + CMake ≥ 3.18 + Ninja + cython ≥ 3.0 (the build
itself needs no GPU); submodules: `3rdparty/dlpack` and
`3rdparty/libbacktrace` only.

```bash
git submodule update --init --recursive --depth 1 3rdparty/dlpack 3rdparty/libbacktrace
SETUPTOOLS_SCM_PRETEND_VERSION=<version> pip wheel . --no-deps --no-build-isolation -w dist
```

> Full build environment, dependencies, and real-machine notes (incl. version
> derivation): [AGENTS.md](AGENTS.md).

## 6. Verify

Smoke test (no GPU needed):

```bash
python -c "import tvm_ffi; print(tvm_ffi.Device('hpcc', 0)); print(tvm_ffi.DLDeviceType.kDLHPCC)"
# expected: hpcc:0 and 19
```

One-click functional test (real Mars GPU; queue via the GPU lock first):

```bash
flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh
# expected: PASS lines for TEST_01..TEST_05 + ALL_PASS
```

> Test conditions and per-item results: [AGENTS.md](AGENTS.md) and
> [mars/reports/api-coverage.md](mars/reports/api-coverage.md).

## 7. Run (Demo)

1. Usage shape: after install, use the `tvm_ffi` API (`Device('hpcc')` for
   device representation and DLPack tensor exchange).
2. Acts as the FFI base for consumers such as tilelang.
3. Pairing details: [AGENTS.md](AGENTS.md).

## 8. Requirements

1. **Hardware**: Mars GPU (device enumeration and DLPack exchange checks are
   pure type-layer; the GPU is used for kernel-execution checks paired with
   tilelang).
2. **Software floor**: HTHPCC SDK ≥ 3.10.2.6 (when paired with tilelang-mars,
   build with the matching SDK).
3. **Key dependencies**:

| Dependency | Version | Notes |
|---|---|---|
| [tilelang-mars](https://github.com/mzyuan-metax/tilelang-mars) | 0.1.13 | Downstream pairing (ABI constraint `apache-tvm-ffi >= 0.1.11, < 0.1.13`) |
| typing-extensions | ≥ 4.5 | Only runtime dependency (upstream declared) |

> Dependency file: [mars/requirements.txt](mars/requirements.txt); install
> script: [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)
> (offline-aware).

## 9. Release

1. Each version is released as a tag (source release; no prebuilt wheel
   attached); see the [Releases](../../releases) page.
2. License and citation: see [LICENSE](LICENSE) (Apache-2.0); if it helps your
   research, please cite the original work (citation info in the upstream repo).

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
