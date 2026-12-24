# API Coverage — tvm-ffi-mars（函数 API）

> 覆盖率 = 支持数 /（支持 + 不支持）总数 = **31/36 ≈ 86.1%**。
> 覆盖类别判定：本项目为 FFI/DLPack 类型层——**仅涉及「函数 API」一类**；
> 无算子实现（不建 ops-coverage.md）、无 CLI / 服务 / Web 界面（不建对应清单）。
> 验证环境：Mars GPU 真机（HPCC SDK 3.10.2.6），测试代码 `mars/tests/`
> （一键 `bash mars/tests/run_all.sh`），2026-12-24 实测 **5/5 文件 PASS**
> （18+11+7+13+7 = 56 项断言全过）。
> 版本口径：apache-tvm-ffi `0.1.11+mars3.10.2.6`（abi3 wheel，从本仓 HEAD 构建）；
> 配对 tilelang `0.1.13+mars3.10.2.6`。

## 支持清单（31 项，全部真机验证）

### 设备与设备类型（9/9）

| # | API | 说明 | 验证 |
|---|---|---|---|
| 1 | `Device('hpcc')` | 一等 hpcc 设备构造，默认 index 0 | test_01 |
| 2 | `Device('hpcc', i)` / `Device('hpcc:i')` / `Device(19, i)` | 多形态构造（名字/整数/冒号语法） | test_01 |
| 3 | `DLDeviceType.kDLHPCC` | 注入枚举值 = 19（IntEnum 成员） | test_01 |
| 4 | `DLDeviceType.kDLHPCCHost` | 注入枚举值 = 20 | test_01 |
| 5 | `Device.type` / `.index` | 属性读取 | test_01 |
| 6 | `Device` str/repr/eq/ne/hash/dict-key | `str(Device('hpcc',0))=='hpcc:0'`；相等/哈希/容器键一致 | test_01 |
| 7 | `Device.dlpack_device_type()` | 返回 kDLHPCC=19 / kDLHPCCHost=20 | test_01 |
| 8 | 类型→名字映射 | `kDLHPCC→'hpcc'`、`kDLHPCCHost→'hpcc_host'` | test_01 |
| 9 | 非法设备名 | `Device('not_a_device')` 抛 ValueError | test_01 |

### DLPack 张量交换（6/6）

| # | API | 说明 | 验证 |
|---|---|---|---|
| 10 | `from_dlpack`（CPU） | torch CPU 张量 → tvm_ffi.Tensor（shape/dtype/device 正确） | test_03 |
| 11 | `from_dlpack`（Mars GPU） | torch GPU 张量交换；设备被 FFI 层识别（torch 侧 DLPack 导出口径 kDLCUDA=2，见不支持#2 说明） | test_03 |
| 12 | `Tensor.__dlpack__` | 导出胶囊往返，数据逐位一致 | test_03 |
| 13 | `Tensor._to_dlpack` | 导出胶囊往返，数据逐位一致 | test_03 |
| 14 | `Tensor.__dlpack_device__` | 返回 (device_type, device_id) 元组 | test_03 |
| 15 | `Tensor.shape/dtype/device` 属性 | 交换后属性读取正确 | test_03 |

### 流 API（kDLCUDA→kDLHPCC 重映射）（7/7）

| # | API | 说明 | 验证 |
|---|---|---|---|
| 16 | `TVMFFIEnvSetStream` 重映射 | 以 kDLCUDA 设置，经 kDLHPCC 槽位可读（`src/ffi/extra/env_context.cc`） | test_02 |
| 17 | `TVMFFIEnvGetStream` 重映射 | 以 kDLCUDA 读取同样落到重映射后槽位 | test_02 |
| 18 | kDLHPCC 直接 set/get | 不经重映射的直接存取 | test_02 |
| 19 | `use_raw_stream` / `StreamContext` | 进入设置、退出恢复（hpcc 设备上下文） | test_02 |
| 20 | `get_raw_stream` | 当前流查询 | test_02 |
| 21 | 跨名字可见性 | `Device('cuda',0)` 名字设置的流经 `Device('hpcc',0)` 可见 | test_02 |
| 22 | kDLCPU 不重映射 + device_id 隔离 | 守卫性验证：CPU 槽不被误重映射；多 device_id 槽独立 | test_02 |

### FFI 调用链（5/5）

| # | API | 说明 | 验证 |
|---|---|---|---|
| 23 | `register_global_func` / `get_global_func` | 全局注册表存取 Function | test_04 |
| 24 | packed 调用传 Device | 调用链往返 hpcc / hpcc_host Device 对象 | test_04 |
| 25 | packed 调用传 Tensor | `from_dlpack` 张量经类型转换进出 packed 调用（hpcc GPU 张量同路径） | test_04 |
| 26 | 错误传播 | C++/Python 异常经 packed 调用传播 | test_04 |
| 27 | `remove_global_func` / `get_global_func_metadata` | 注销与元数据查询 | test_04 |

### 与 tilelang-mars ABI 配对（4/4）

| # | API | 说明 | 验证 |
|---|---|---|---|
| 28 | tilelang `execution_backend="tvm_ffi"` kernel 真卡执行 | hpcc 目标编译 kernel 经 tvm_ffi 模块加载执行：add（精确）、mul（精确）、f32 matmul（TF32 级容差，rtol 1e-2/atol 1e-1，vs fp64 参考） | test_05 |
| 29 | tilelang kernel 接受 `tvm_ffi.Tensor` 入参 | `from_dlpack` 张量直接作 kernel 参数（跨包张量交换路径） | test_05 |
| 30 | `use_torch_stream` torch 流集成 | torch 流句柄经 hpcc 设备可见（重映射链路） | test_03 |
| 31 | kDLHPCC↔kDLCUDA 设备兼容（取证） | tilelang tvm_ffi binder 运行期断言显式接受 `expected=kDLHPCC && actual=kDLCUDA`（`tvm_ffi_binder.cc`）——两包枚举配对的 ABI 证据 | test_05 链路 + 源码取证 |

## 不支持清单（5 项，含原因）

| # | 项 | 原因 |
|---|---|---|
| 1 | 与上游 apache/tvm-ffi 官方设备枚举互通 | **有意裁剪**：hpcc 为对上游 DLPack 的本地扩展（注入式适配，`3rdparty/dlpack` 子模块保持上游原样红线），官方枚举不含 kDLHPCC/kDLHPCCHost，互通无意义且违反子模块红线 |
| 2 | CUDA 运行时语义（kDLCUDA 原生运行时） | **有意裁剪**：hpcc 栈无 CUDA 运行时，流 API 将 kDLCUDA 重映射为 kDLHPCC；torch 侧 DLPack 导出仍为 kDLCUDA 口径，由 tilelang binder 兼容断言与 `IsDirectAddressDevice`（C++ 侧同认 kDLHPCC/kDLCUDA 族）承接 |
| 3 | 计算 kernel / 量化路径 | **范围外**：本包为 FFI/DLPack 类型层，不含任何计算 kernel；dtype/量化能力由使用方（tilelang/flashinfer 等）在其 kernel 层决定 |
| 4 | Rust 绑定 hpcc 枚举 | **上游未实现（移植范围外）**：`rust/tvm-ffi-sys/src/dlpack.rs` 枚举止于 kDLTrn=18，未扩展 kDLHPCC/kDLHPCCHost；移植面为 C++/Python 两侧。Rust 侧仍可经整数 device_type 走 C ABI 传递（`DLDevice::new` 接受任意 i32），仅名字映射缺失 |
| 5 | `'hpcc_host'` 名字→类型映射（`Device('hpcc_host')`） | **与上游行为对齐（有意裁剪）**：上游 name→type 表同样不含 `'cuda_host'`/`'rocm_host'` 等 host 变体；类型→名字方向（#8）支持，整数构造（#2）可达 |

## 验证方法

```bash
# 一键（真机；先经 GPU 锁排队，测试用 GPU1）
flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh
# 预期：TEST_01..TEST_05 各 PASS 行 + ALL_PASS（56 项断言）
```

- 解释器：`TVMFFI_VENV`（默认 tvmffi-test-venv，装 apache-tvm-ffi mars 构建）跑
  test_01/02/04（无 GPU 依赖）；`TILELANG_VENV`（默认 tileops-venv，tilelang+torch）跑
  test_03/05（需 Mars GPU）。
- `HPCC_PATH` 由 run_all.sh 在进程启动前 export（mars torch `USE_HPCC` 门控），
  测试文件头部另有 setdefault 兜底。
- 安装物与 HEAD 对应性：wheel 从本仓 HEAD 源码树真机构建
  （`SETUPTOOLS_SCM_PRETEND_VERSION=0.1.11+mars3.10.2.6`，abi3），注入的
  kDLHPCC/kDLHPCCHost 见于安装物 `tvm_ffi/include/dlpack/dlpack.h`。