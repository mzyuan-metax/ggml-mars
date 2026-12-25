# DEPS — 依赖清单 — ggml-mars

> C++ 项目依赖单一事实源（上游零第三方依赖；本清单为移植口径）。

## 运行依赖

| 依赖 | 版本 | 说明 |
|---|---|---|
| HTHPCC SDK | ≥ 3.10.2.6 | `/opt/hpcc`：htcc/cu-bridge + hc* 运行库（libhcruntime/libruntime_cu/libhcblas 等） |
| ggml（本仓） | v1.3.0 基线 | 纯 C/C++，零第三方依赖、零运行时内存分配 |

## 构建依赖

| 依赖 | 版本 | 说明 |
|---|---|---|
| cmake | ≥ 3.14 | pip venv 提供即可 |
| ninja | 任意 | PATH 可得（pip venv） |
| g++ | 任意近期 | 主机编译器 |
| python3 | 任意 | cu-bridge mock 脚本 |

安装：ggml 无外部依赖包；构建环境搭建见 `mars/build_cmake.sh`（自动物化虚拟
CUDA 工具包）与根目录 AGENTS.md §4。
