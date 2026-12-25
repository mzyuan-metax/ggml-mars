# mars/ 目录说明 — ggml-mars

移植新增文件总目录（上游源码树结构不动，只增不改）。维护本目录所依赖的技能：
`mars-hpcc-github`（目录/测试/发布规范）、`mars-hpcc-llamacpp`（同源 shim 补丁
的权威记录）、`mars-hpcc-offline-build`（离线真机构建运行方法论）。（技能仅
名字，不随仓推送。）

| 路径 | 用途 |
|---|---|
| `README.md` | 本文件（目录总说明） |
| `QUICK_START.md` | 详细构建/验证/运行步骤（根 README 三节只留代码块） |
| `ENV.md` | 真机环境快照（无 IP/凭据） |
| `DEPS.md` | 依赖单一事实源（C++ 项目口径） |
| `ggml-hpcc-shim.patch` | 双宏 vendor shim 补丁原件（9 文件/309 行；单一事实源在 llama.cpp-mars，本件为去 `ggml/` 前缀副本） |
| `build_cmake.sh` | CMake 构建脚本（虚拟 CUDA 工具包 + nvcc shim） |
| `reports/` | 五类覆盖清单（ops-coverage / api-coverage，四态口径） |
| `tests/` | 功能测试代码（runner：`run_all.sh`） |

与仓库根目录的分工：根 `README.md` / `README_CN.md` = 对外门面（十节）；
根 `AGENTS.md` = 约束/踩坑/验证数据全载体（§4 构建、§5 坑、§6 验证状态）；
本目录 = 可复现测试 + 覆盖率清单 + 构建脚本。
