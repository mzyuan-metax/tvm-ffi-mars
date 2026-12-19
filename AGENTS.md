# AGENTS.md — tvm-ffi-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：**Apache TVM FFI**（TVM 生态的 Python/C++ FFI 与 DLPack 张量交换层）的 Mars HTHPCC（hpcc）源码移植版：在上游 v0.1.11 基础上新增一等 `hpcc` 设备类型，使 TVM FFI / DLPack 层能够表示与交换 Mars HTHPCC GPU 张量。
- **Mars 版本**：`tvm-ffi0.1.11-hpcc3.10.2.6`（abi3 wheel；对应 HPCC SDK 3.10.2.6）。历史 wheel 本地版本段为 `0.1.11+mars3.10.2.6`，只存量保留、不回填。
- **上游源**：[apache/tvm-ffi](https://github.com/apache/tvm-ffi) v0.1.11（Apache-2.0；上游无厂商 fork，本仓直接取上游源码）。
- **迁移概要**：源码移植 + hpcc 设备类型适配（注入式，不改上游 dlpack 子模块）。
- **配对关系**：与 tilelang 0.1.13 配对（其元数据要求 `apache-tvm-ffi >= 0.1.11, < 0.1.13`）。
- **分支**：`main`。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- 转换 CLI 与权威规则表见本地技能 `mars-hpcc-convert`（scan / apply / verify）；离线真机构建流程见 `mars-hpcc-offline-build`。

## 3. 目录结构

- `3rdparty/dlpack/` — dlpack 子模块（保持上游原样；`kDLHPCC=19` / `kDLHPCCHost=20` 由 CMake hook 注入其 `dlpack.h`，子模块文件本身不改）
- `3rdparty/libbacktrace/` — 子模块（仅此两个子模块）
- `CMakeLists.txt` — 幂等 CMake configure hook（向 `3rdparty/dlpack/dlpack.h` 注入 hpcc 设备枚举）
- Python 侧 `device.pxi` / `base.pxi` — 枚举与 `'hpcc'`/`'hpcc_host'` 名字映射
- C++ 侧 `tensor.h`（`IsDirectAddressDevice` 认 hpcc）、`env_context.cc`（流 API `kDLCUDA`→`kDLHPCC` 重映射）；`extension.py`（移除 `-lcudart` 链接）

## 4. 构建指南

### 4.1 前置（SDK / 工具链）

- HPCC SDK 3.10.2.6（`/opt/hpcc`）+ Python 3.12 离线真卡机（2× Mars X201）。本包为 C++/Cython 扩展（abi3 wheel），**构建本身不需要 GPU**。
- 依赖：Python ≥ 3.9、C++17 编译器、CMake ≥ 3.18、Ninja、cython ≥ 3.0；子模块仅 `3rdparty/dlpack` 与 `3rdparty/libbacktrace`。

### 4.2 构建步骤

```bash
git submodule update --init --recursive --depth 1 3rdparty/dlpack 3rdparty/libbacktrace
export SETUPTOOLS_SCM_PRETEND_VERSION=0.1.11+mars3.10.2.6  # 无 git 元数据的源码树必须显式设置
pip wheel . --no-deps --no-build-isolation -w dist
# → dist/apache_tvm_ffi-0.1.11+mars3.10.2.6-*.whl（abi3）
```

> 版本标识口径：历史 wheel 本地版本段为 `0.1.11+mars3.10.2.6`（源文档实测值）；
> 按新 mars 版本命名规则（`<框架名称><框架版本>-hpcc<SDK版本>`），新产物标识为
> `tvm-ffi0.1.11-hpcc3.10.2.6`，旧标识只存量保留、不回填。

## 5. 已知问题与规避（实机编译总结）

1. **wheel 版本号退化为 dev** → 版本由 setuptools_scm 从 git tag 派生；离线导出树（无 git 元数据）构建必须显式设置 `SETUPTOOLS_SCM_PRETEND_VERSION`（源文档实测值 `0.1.11+mars3.10.2.6`，见 §4.2）。
2. **dlpack 子模块被误改** → hpcc 枚举经 `CMakeLists.txt` 的幂等 configure hook 注入，dlpack 子模块保持上游原样；fresh clone + submodule 即可复现，勿手工修改 `3rdparty/dlpack/dlpack.h`。

## 6. 验证状态（真卡已完成，HPCC SDK 3.10.2.6）

- ✅ `tvm_ffi.Device("hpcc", 0)` → `device(type='hpcc', index=0)`。
- ✅ `tvm_ffi.DLDeviceType.kDLHPCC` → `<DLDeviceType.kDLHPCC: 19>`。
- ✅ `Device('hpcc')` 正确映射 `kDLHPCC=19`，验证通过。

## 7. 已知限制 / 边界

- hpcc 设备类型为对上游 DLPack 的本地扩展（注入式，不改上游子模块），**与上游 apache/tvm-ffi 的官方设备枚举不互通**。
- 流 API 将 `kDLCUDA` 重映射为 `kDLHPCC`（hpcc 栈无 CUDA 运行时语义）。
- 本包为 FFI/DLPack 类型层，**不含任何计算 kernel，无量化路径**（不适用）；dtype/量化能力由使用方（tvm-ffi 消费者、tilelang 等）在其 kernel 层决定。

## 8. 相关技能

- `mars-hpcc-convert` / `mars-hpcc-offline-build` / `mars-hpcc-github`（仅名字，技能不随仓推送）