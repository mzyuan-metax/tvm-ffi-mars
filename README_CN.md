# tvm-ffi-mars

[English](README.md)

## 1. 概述

**Apache TVM FFI** 是 TVM 生态的 Python/C++ FFI 与 DLPack 张量交换层：提供稳定 C ABI、C++17 API 与 Python/Rust 绑定，以及类型擦除值、引用计数对象与打包函数等核心抽象。本仓是 TVM FFI 的 **Mars HTHPCC（hpcc）源码移植版**：

1. 在上游基础上新增一等 `hpcc` 设备类型，使 FFI / DLPack 层能够表示与交换 Mars HTHPCC GPU 张量。
2. 注入式适配：hpcc 枚举经 CMake configure hook 注入上游 dlpack 子模块（子模块保持上游原样）。
3. 已在真实 Mars GPU 上完成验证。

> 上游源：[apache/tvm-ffi](https://github.com/apache/tvm-ffi)（Apache-2.0）。
> 版本线与发布版本标识见 tags 与 [AGENTS.md](AGENTS.md)；上游 README 备份见
> [mars/README.orig.md](mars/README.orig.md)。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.1.11 | 唯一版本线：一等 hpcc 设备类型 + 注入式适配 |

## 2. 特性

**支持**：

1. 一等 `hpcc` 设备类型：`Device('hpcc')` / `DLDeviceType.kDLHPCC` 正确接入设备枚举与 DLPack 交换。
2. 注入式适配：hpcc 枚举经 CMake configure hook 注入上游 dlpack 子模块，子模块保持上游原样。
3. abi3 wheel 分发；Python / C++ 两侧名字映射与流 API 适配（`kDLCUDA`→`kDLHPCC` 重映射）。
4. 与 tilelang-mars 配对（ABI 配对版本约束见 AGENTS.md）。

**不支持 / 已知限制**：

1. hpcc 设备类型为对上游 DLPack 的本地扩展，与上游官方设备枚举不互通。
2. 本包为 FFI/DLPack 类型层，不含任何计算 kernel、无量化路径（dtype/量化能力由使用方在其 kernel 层决定）。
3. 流 API 将 `kDLCUDA` 重映射为 `kDLHPCC`（hpcc 栈无 CUDA 运行时语义）。

## 3. 功能

1. FFI 层表示 Mars GPU 张量（`Device('hpcc')`、`DLDeviceType.kDLHPCC`）。
2. DLPack 张量交换（torch ↔ FFI，CPU + GPU）。
3. 流 API 重映射（set `kDLCUDA` → get `kDLHPCC`，hpcc 栈口径）。
4. 作为 tilelang 等消费方的 FFI 底座。

**测试覆盖**（本项目仅涉及「函数 API」一类——FFI/DLPack 类型层，无算子/CLI/服务/Web）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 函数 API | 31/36 = 86.1% 支持 | [api-coverage.md](mars/reports/api-coverage.md) |

> 真机运行：5/5 测试文件 PASS（56 项断言全过）——设备与设备类型 9/9、DLPack
> 张量交换 6/6、流 API 重映射 7/7、FFI 调用链 5/5、与 tilelang-mars ABI 配对
> 4/4；不支持 5 项（有意裁剪/范围外/上游未实现，逐条含原因）见清单。测试代码：
> [mars/tests/](mars/tests/)（一键 `bash mars/tests/run_all.sh`）。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境构建并验证 tvm-ffi-mars：
git submodule update --init --recursive --depth 1 3rdparty/dlpack 3rdparty/libbacktrace
SETUPTOOLS_SCM_PRETEND_VERSION=<version> pip wheel . --no-deps --no-build-isolation -w dist
pip install --force-reinstall dist/apache_tvm_ffi-*.whl
flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh   # 预期 ALL_PASS
```

## 5. 编译

前置条件：C++17 编译器 + CMake ≥ 3.18 + Ninja + cython ≥ 3.0（构建本身不需要 GPU）；子模块仅 `3rdparty/dlpack` 与 `3rdparty/libbacktrace`。

```bash
git submodule update --init --recursive --depth 1 3rdparty/dlpack 3rdparty/libbacktrace
SETUPTOOLS_SCM_PRETEND_VERSION=<version> pip wheel . --no-deps --no-build-isolation -w dist
```

> 完整构建环境、依赖与实机注意事项（含版本号派生机制）见
> [AGENTS.md](AGENTS.md)。

## 6. 验证

冒烟（无需 GPU）：

```bash
python -c "import tvm_ffi; print(tvm_ffi.Device('hpcc', 0)); print(tvm_ffi.DLDeviceType.kDLHPCC)"
# 预期输出：hpcc:0 与 19
```

功能测试一键运行（Mars GPU 真卡，先经 GPU 锁排队）：

```bash
flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh
# 预期：TEST_01..TEST_05 各 PASS 行 + ALL_PASS
```

> 测试条件与逐项结果见 [AGENTS.md](AGENTS.md) 与
> [mars/reports/api-coverage.md](mars/reports/api-coverage.md)。

## 7. 运行（Demo）

1. 使用形态：安装后以 `tvm_ffi` API 使用（`Device('hpcc')` 可用于设备表示与
   DLPack 张量交换）。
2. 作为 tilelang 等消费方的 FFI 底座。
3. 细节与配对关系见 [AGENTS.md](AGENTS.md)。

## 8. Requirements

1. **硬件**：Mars GPU（设备枚举与 DLPack 交换验证为纯类型层，GPU 部分用于与
   tilelang 配对的 kernel 执行验证）。
2. **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（配对 tilelang-mars 时使用对应 SDK 构建）。
3. **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| [tilelang-mars](https://github.com/mzyuan-metax/tilelang-mars) | 0.1.13 | 下游配对（ABI 配对约束 `apache-tvm-ffi >= 0.1.11, < 0.1.13`） |
| typing-extensions | ≥ 4.5 | 唯一运行时依赖（上游声明） |

> 依赖文件：[mars/requirements.txt](mars/requirements.txt)；安装脚本：
> [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

1. 各版本以 tag 发布（源码发布，不附预编译 wheel）；见
   [Releases](../../releases) 页。
2. 许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）；若对您的研究有帮助，请引用
   原始工作（引用信息见上游仓库）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
