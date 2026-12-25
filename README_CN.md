[English](README.md)

# ggml-mars

## 1. 概述

ggml 是一个用于机器学习的张量库：纯 C/C++ 实现、无第三方依赖、零运行时内存
分配，提供 2–8 bit 整数量化与多种微缩放格式，并支持 CPU、GPU、NPU 与浏览器等
广泛后端。本仓库将 ggml 的 CUDA 后端经供应商 shim 适配到 Mars HTHPCC 软件栈，
在 Mars GPU 上运行。

> 上游源：[ggml-org/ggml](https://github.com/ggml-org/ggml)（MIT）。ggml 上游
> 开发位于 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 的
> `ggml/` 子树，本仓基线与其同步。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.3.0 | CUDA 后端经双宏 vendor shim；tbo 逐后端门禁；CUDA graphs 启用；动态后端加载 |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记
> 上游版本。

## 2. 特性

**支持**：
- CUDA 后端经 `GGML_USE_HIP` + `GGML_USE_HPCC` 双宏供应商 shim 运行于 Mars GPU
  （9 文件 / 309 行；不新写后端、不改 kernel）
- test-backend-ops 后端算子全量门禁逐后端通过：CPU 28017/0、HPCC0 23742/0、
  HPCC1 23742/0（各 0 失败）
- CUDA graphs 启用（构建默认 `GGML_CUDA_GRAPHS=ON`）；经同源 llama.cpp 消费方
  验证（贪心输出逐字节一致；tg128 +3.6% / +7.1% 两模型）
- 动态后端加载（`GGML_BACKEND_DL=ON` 导出 `ggml_backend_init`）
- 与 llama.cpp-mars 树内 `ggml/` 子树（v1.2.0）逐字节一致基线（全树 diff 核验）

**不支持 / 已知限制**（见 [AGENTS.md](AGENTS.md) §7）：
- FlashAttention 仅 f16×f16 KV
- 未启用 VMM；多卡 peer copy 未专项验证
- `cudaGraphExecUpdate` 在 Mars 运行时回退 destroy+re-instantiate（功能无损；优化点）
- 除 `ggml-cuda`（经 shim）与 `ggml-cpu` 外的后端未构建未验证

## 3. 功能

核心能力：张量图构建 + 后端无关执行（CPU / Mars GPU）、量化张量格式、动态后端
加载——llama.cpp-mars 等消费方的基础层。

**测试覆盖**（项目有什么测什么；逐项清单见 `mars/reports/`）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子（test-backend-ops） | **100%** 逐后端（CPU 28017/0、HPCC0 23742/0、HPCC1 23742/0） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API（ggml 导出符号面） | **1192/1192** 在位；与 llama.cpp-mars 唯一 parity 差异 = `ggml_backend_init`（CMake 配置非源码） | [api-coverage.md](mars/reports/api-coverage.md) |

> GPU 后端测试数（23742）< CPU（28017）为上游 tbo 按后端能力跳过的正常行为，
> 非缺陷。

## 4. 提示词

```text
将 ggml 移植到 Mars HTHPCC。
构建：mars/build_cmake.sh（虚拟 CUDA 工具包 + cu-bridge nvcc shim）。
验证：bash mars/tests/run_all.sh  （tbo 逐后端门禁：CPU + HPCC0 + HPCC1）
```

完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md) 与
[mars/QUICK_START.md](mars/QUICK_START.md)。

## 5. 编译

```bash
bash mars/build_cmake.sh              # configure + build（默认 16 jobs）
JOBS=8 bash mars/build_cmake.sh       # 限定并发
```

详细（虚拟工具包、shim include、configure 项）：[mars/QUICK_START.md](mars/QUICK_START.md) §1 + [AGENTS.md](AGENTS.md) §4。

## 6. 验证

```bash
# 逐后端单独跑（-b 单值参数，连用为假门禁）
test-backend-ops -b CPU
test-backend-ops -b HPCC0
test-backend-ops -b HPCC1

# 一键 runner（tbo 门禁，flock 串行）
bash mars/tests/run_all.sh
```

详细：[mars/QUICK_START.md](mars/QUICK_START.md) §2。

## 7. 运行（Demo）

ggml 为库；消费方含 llama.cpp-mars。最小冒烟：构建上游 `examples/` 目标，或经
tbo 门禁（第 6 节）验证。动态后端加载冒烟：
`load_backend: loaded HPCC backend from .../libggml-cuda.so`（已验证，AGENTS §6）。

## 8. Requirements

- 硬件：Mars GPU（双卡机验证 HPCC0/HPCC1 腿）
- 软件门槛：HTHPCC SDK ≥ 3.10.2.6（htcc + cu-bridge）；cmake ≥ 3.14、ninja、g++
- 关键依赖：仅 SDK 工具链（ggml 自身零依赖）

依赖文件：[mars/DEPS.md](mars/DEPS.md)；不适用独立依赖安装脚本（无外部依赖；
构建环境搭建见 AGENTS.md §4）。

## 9. Release 情况

- 源码发布按 tag（发布标识含栈后缀——见 Releases 页与 AGENTS.md；预编译产物
  随消费方 llama.cpp-mars 等交付）；Releases 页：
  https://github.com/mzyuan-metax/ggml-mars/releases
- 许可：MIT（上游 ggml）。

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
