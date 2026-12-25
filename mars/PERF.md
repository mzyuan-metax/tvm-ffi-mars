# PERF — tvm-ffi-mars 性能台账（2026-12-26 优化轮 #9 续仓）

> 方法：`mars/benchmarks/mars_perf.py`（host 侧 FFI 开销面，CPU-only：import 一次性
> 成本 + 设备类型构造 / DLPack 往返 / packed call 中位单次开销 n=1000）。
> 真机：Mars 真机 omni030-venv（tvm_ffi = 0.27 源码树 mars fork core.so 覆写口径）。
> 本项目为 FFI/DLPack 类型层，无计算 kernel——roofline 不适用；时延面 = 类型交换开销。

## FFI 开销基线（2026-12-26 实测）

| 项 | 结果 |
|---|---|
| import tvm_ffi（一次性，冷） | **5.37 s**（首跑 6.24 s，二跑 5.37 s——含 libtvm_ffi 加载与 Cython 模块初始化） |
| Device(kDLHPCC, 0) 构造 | **0.33 µs**/次 |
| torch tensor → from_dlpack 往返 | **0.22 µs**/次 |
| packed call（device_api.*） | N/A——device_api 族由消费方运行时库注册（裸 ffi 包不注册），本包面不可 probe |

## 解读与优化结论

1. **冷 import 秒级**（~5.4 s）：tvm_ffi 导入链重（lib 加载 + Cython 初始化）——
   短生命周期进程（CLI 工具）应容忍或预热；长驻服务一次性成本可接受。
2. **类型交换亚微秒**：设备构造 0.33 µs / DLPack 往返 0.22 µs——FFI 层非消费瓶颈；
   消费者（tilelang/tvm 编译链）的开销大头在其 kernel/编译面，不在此层。
3. hpcc 设备类型构造与上游设备同路径（枚举注入式适配零额外开销）——适配层无性能税。
4. packed call 面需消费方运行时注册 device_api 后才可 probe——本包单独安装面
   不可测（诚实 N/A，非缺陷）。

## 复现命令

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:...  # torch 运行依赖
python mars/benchmarks/mars_perf.py
```
