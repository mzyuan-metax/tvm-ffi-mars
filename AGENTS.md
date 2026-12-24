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

- HPCC SDK 3.10.2.6（`/opt/hpcc`）+ Python 3.12 离线真卡机（Mars GPU）。本包为 C++/Cython 扩展（abi3 wheel），**构建本身不需要 GPU**。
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

### 6.1 基础验证

- ✅ `tvm_ffi.Device("hpcc", 0)` → `device(type='hpcc', index=0)`。
- ✅ `tvm_ffi.DLDeviceType.kDLHPCC` → `<DLDeviceType.kDLHPCC: 19>`。
- ✅ `Device('hpcc')` 正确映射 `kDLHPCC=19`，验证通过。

### 6.2 功能测试闭环（2026-12-24 批次，真机 5/5 文件 PASS，56 项断言全过）

- 测试代码 `mars/tests/`（一键 `bash mars/tests/run_all.sh`；GPU 锁外层
  flock，测试用 GPU1；HPCC_PATH 进程启动前 export）：
  - test_01 设备类型 18/18：枚举值（kDLHPCC=19/kDLHPCCHost=20）、多形态构造、
    属性/str/repr/eq/hash、类型↔名字映射、非法名 ValueError；
  - test_02 流重映射 11/11：`TVMFFIEnvSetStream`/`TVMFFIEnvGetStream` 的
    kDLCUDA→kDLHPCC 重映射（set/get 双向）、kDLHPCC 直接存取、
    `use_raw_stream`/`StreamContext` 进入退出恢复、跨名字（cuda↔hpcc）可见、
    kDLCPU 不重映射守卫、device_id 槽隔离；
  - test_03 DLPack 交换 13/13（tileops-venv，torch）：CPU 张量交换往返、
    Mars GPU 张量交换（torch DLPack 导出口径 kDLCUDA=2，FFI 层识别）、
    `__dlpack__`/`_to_dlpack`/`__dlpack_device__` 往返、`use_torch_stream`
    torch 流→hpcc 设备可见；
  - test_04 调用链 7/7：`register_global_func`/`get_global_func`/packed 调用
    传 Device（hpcc/hpcc_host）与 Tensor（from_dlpack 路径）、错误传播、
    `remove_global_func`/metadata；
  - test_05 tilelang ABI 配对 7/7（tileops-venv）：`execution_backend="tvm_ffi"`
    hpcc kernel 真卡执行对拍——add/mul 精确（rtol 1e-5）、f32 matmul TF32 级
    （vs fp64 参考，rtol 1e-2/atol 1e-1，hpcc 后端无 SIMT f32 回退属已知口径）；
    tilelang kernel 直接接受 `tvm_ffi.Tensor`（from_dlpack）入参。
- 覆盖率清单：`mars/reports/api-coverage.md`（函数 API 31/36，支持率 86.1%；
  本项目仅涉及函数 API 一类——FFI/DLPack 类型层，无算子/CLI/服务/Web）。
- 安装物与 HEAD 对应性：wheel 从 HEAD 源码树真机构建
  （`SETUPTOOLS_SCM_PRETEND_VERSION=0.1.11+mars3.10.2.6`，abi3，sha256 见构建日志），
  注入的 kDLHPCC/kDLHPCCHost 见于安装物 `tvm_ffi/include/dlpack/dlpack.h`。
- 子模块红线核验：`3rdparty/dlpack` 工作树与上游 v1.3（84d107b）一致、零本地改动
  （构建期 CMake hook 注入属副作用，构建后 `git -C 3rdparty/dlpack checkout -- .` 复原）。

### 6.3 关键取证（流重映射）

- DLPack 枚举口径：`kDLCPU=1, kDLCUDA=2`（测试常量勿混淆——曾以 kDLCUDA=1 误测
  导致假失败，反汇编 `cmp $0x2 → mov $0x13` 证实重映射代码正确）；
- ABI 配对证据：tilelang `src/transform/tvm_ffi_binder.cc` 运行期断言显式接受
  `expected=kDLHPCC && actual=kDLCUDA`——tilelang hpcc codegen 产出 kDLHPCC 设备
  类型，torch 侧 kDLCUDA DLPack 张量经兼容断言进入 kernel。

## 7. 已知限制 / 边界

- hpcc 设备类型为对上游 DLPack 的本地扩展（注入式，不改上游子模块），**与上游 apache/tvm-ffi 的官方设备枚举不互通**。
- 流 API 将 `kDLCUDA` 重映射为 `kDLHPCC`（hpcc 栈无 CUDA 运行时语义）。
- 本包为 FFI/DLPack 类型层，**不含任何计算 kernel，无量化路径**（不适用）；dtype/量化能力由使用方（tvm-ffi 消费者、tilelang 等）在其 kernel 层决定。
- **Rust 绑定未扩展 hpcc 枚举**：`rust/tvm-ffi-sys/src/dlpack.rs` 枚举止于
  kDLTrn=18（移植面为 C++/Python 两侧）；Rust 侧可经整数 device_type 走 C ABI
  传递，仅名字映射缺失——如需 Rust 一等支持属后续增量。
- **torch DLPack 导出口径为 kDLCUDA=2**（非 kDLHPCC）：torch 张量经 from_dlpack
  进入 FFI 后设备类型为 cuda 族；kDLHPCC 用于显式设备表示与 tilelang hpcc 链路
  （binder 兼容断言承接，见 §6.3）。
- `Device('hpcc_host')` 名字构造不支持（与上游一致：name→type 表无 *_host 变体）；
  经 `Device(int(kDLHPCCHost), i)` 或类型→名字方向可达。

## 8. 相关技能

- `mars-hpcc-convert` / `mars-hpcc-offline-build` / `mars-hpcc-github`（仅名字，技能不随仓推送）
