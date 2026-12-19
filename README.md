# tvm-ffi-mars

## 概述

**Apache TVM FFI** 是 TVM 生态的 Python/C++ FFI 与 DLPack 张量交换层：提供稳定 C ABI、C++17 API 与 Python/Rust 绑定，以及类型擦除值、引用计数对象与打包函数等核心抽象。本仓是 TVM FFI 的 **Mars HTHPCC（hpcc）源码移植版**：在上游基础上新增一等 `hpcc` 设备类型，使 FFI / DLPack 层能够表示与交换 Mars HTHPCC GPU 张量，并已在真实 Mars GPU 上完成验证。

> 上游源：[apache/tvm-ffi](https://github.com/apache/tvm-ffi)（Apache-2.0）。
> **Mars 版本**：`tvm-ffi0.1.11-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 一等 `hpcc` 设备类型：`Device('hpcc')` / `DLDeviceType.kDLHPCC` 正确接入设备枚举与 DLPack 交换；
- 注入式适配：hpcc 枚举经 CMake configure hook 注入上游 dlpack 子模块，子模块保持上游原样；
- abi3 wheel 分发；Python / C++ 两侧名字映射与流 API 适配（`kDLCUDA`→`kDLHPCC` 重映射）；
- 与 tilelang-mars 配对（ABI 配对版本约束见 AGENTS.md）。

**不支持 / 已知限制**：
- hpcc 设备类型为对上游 DLPack 的本地扩展，与上游官方设备枚举不互通；
- 本包为 FFI/DLPack 类型层，不含任何计算 kernel、无量化路径（dtype/量化能力由使用方在其 kernel 层决定）；
- 流 API 将 `kDLCUDA` 重映射为 `kDLHPCC`（hpcc 栈无 CUDA 运行时语义）。

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.1.11 | 唯一版本线：一等 hpcc 设备类型 + 注入式适配 |

## 编译

前置条件：C++17 编译器 + CMake ≥ 3.18 + Ninja + cython ≥ 3.0（构建本身不需要 GPU）；子模块仅 `3rdparty/dlpack` 与 `3rdparty/libbacktrace`。

```bash
git submodule update --init --recursive --depth 1 3rdparty/dlpack 3rdparty/libbacktrace
SETUPTOOLS_SCM_PRETEND_VERSION=<version> pip wheel . --no-deps --no-build-isolation -w dist
```

完整构建环境、依赖与实机注意事项（含版本号派生机制）见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python -c "import tvm_ffi; print(tvm_ffi.Device('hpcc', 0)); print(tvm_ffi.DLDeviceType.kDLHPCC)"
```

测试条件：Mars GPU 真卡（设备查询与枚举验证已在真卡完成）；`Device('hpcc')` 正确映射 DLPack 设备枚举，逐项验证结果见 [AGENTS.md](AGENTS.md)。

## 运行

- 使用形态：安装后以 `tvm_ffi` API 使用（`Device('hpcc')` 可用于设备表示与 DLPack 张量交换）；作为 tilelang 等消费方的 FFI 底座。
- 细节与配对关系见 [AGENTS.md](AGENTS.md)。

## Release 情况

各版本以 tag 发布（源码发布，不附预编译 wheel）；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）；若对您的研究有帮助，请引用原始工作（引用信息见上游仓库）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
