# PROMPT — tvm-ffi-mars 完整提示词

> 结构化任务文档（非技能）：覆盖环境检测、源码获取、编译、安装、验证与
> 功能测试的完整可复制提示词与约束。README「提示词」节为精简入口，本文件为完整版。

## 任务提示词（可复制）

```text
你在 Mars HTHPCC 真机环境维护 tvm-ffi-mars（Apache TVM FFI 的 hpcc 移植版）。
遵守仓库 AGENTS.md 的构建与验证约定。完成：

1. 环境检测：确认 HPCC SDK（/opt/hpcc）、Python ≥3.9、CMake ≥3.18、Ninja、
   cython ≥3.0；构建不需要 GPU。
2. 获取源码：git clone https://github.com/mzyuan-metax/tvm-ffi-mars.git
   并初始化子模块：
   git submodule update --init --recursive --depth 1 3rdparty/dlpack 3rdparty/libbacktrace
3. 编译 abi3 wheel（无 git 元数据的源码树必须显式设置版本）：
   export SETUPTOOLS_SCM_PRETEND_VERSION=0.1.11+mars3.10.2.6
   pip wheel . --no-deps --no-build-isolation -w dist
4. 安装：pip install --force-reinstall dist/apache_tvm_ffi-*.whl
5. 验证（Mars GPU 真卡）：
   python -c "import tvm_ffi; print(tvm_ffi.Device('hpcc', 0)); print(tvm_ffi.DLDeviceType.kDLHPCC)"
   预期输出：hpcc:0 与 19。
6. 功能测试一键运行（先经 GPU 锁排队，测试用 GPU1）：
   flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh
   预期：TEST_01..TEST_05 各 PASS 行 + ALL_PASS。
7. 测试结束释放 GPU：ht-smi Process 段无本任务进程。
```

## 约束

- **子模块红线**：`3rdparty/dlpack` 保持上游原样——`kDLHPCC=19`/`kDLHPCCHost=20`
  由 `CMakeLists.txt` 的幂等 configure hook 在构建时注入其 `dlpack.h`；
  构建后子模块工作树出现改动属注入副作用，**不得提交**，可用
  `git -C 3rdparty/dlpack checkout -- .` 还原。
- **HPCC_PATH 时序**：使用 Mars 版 torch 的测试（test_03/05）必须先
  `export HPCC_PATH=/opt/hpcc` 再 import torch（mars torch 以
  `USE_HPCC = bool(os.getenv("HPCC_PATH"))` 门控）；`run_all.sh` 已在
  进程启动前 export，测试文件头部另有 setdefault 兜底。
- **ABI 配对**：与 tilelang 配对约束 `apache-tvm-ffi >= 0.1.11, < 0.1.13`；
  tilelang 侧 `LD_LIBRARY_PATH` 须含 `$HPCC_PATH/ompi/lib`（libmpi.so.40）。
- **GPU 纪律**：测试用 GPU1（`CUDA_VISIBLE_DEVICES=1`），经
  `flock -w 7200 /home/test/.gpu-test.lock` 排队；测试前 `ht-smi | tail -14`
  查空闲，测试后复核 Process 段无残留；禁止 `pkill -f`。
- **提交规范**：Conventional Commits、无版本号/厂商标识/GPU 型号；
  构建产物不入库（.gitignore）。