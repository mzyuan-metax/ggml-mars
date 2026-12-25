# AGENTS.md — ggml-mars

> 面向 AI agent 与开发者:本仓库是什么、如何编译与测试、迁移概要,以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**:ggml(张量库),上游版本 **v1.3.0**(见 `CMakeLists.txt` 的 `GGML_VERSION_*`)。
  ggml 上游开发位于 llama.cpp monorepo 的 `ggml/` 子树,独立仓库为同步镜像;
  本仓基线 v1.3.0 与 llama.cpp v1.2.0 树内 `ggml/` 子树逐字节一致(已全树 diff 核验)。
- **Mars 版本**:`ggml1.3.0-hpcc3.10.2.6`。
- **目标栈**:Mars HTHPCC(hpcc),GPU 架构 `htcore1000` / `htcore1500`。
- **迁移概要**:不新写后端、不改 kernel;以 `GGML_USE_HIP` + `GGML_USE_HPCC` 双宏供应商
  shim 让 ggml 的 CUDA 后端在 ROCm/CDNA3 兼容路径上运行于 Mars GPU。补丁 9 文件 / 309 行
  (只动 `src/ggml-cuda/` 与 `include/ggml-cuda.h`),原件 `mars/ggml-hpcc-shim.patch`。
  该补丁与 llama.cpp-mars 的 `mars/llama.cpp-hpcc-shim.patch` 同源(仅路径前缀 `ggml/` 之差),
  **单一事实源在 llama.cpp-mars 仓库**,本仓补丁为其去前缀副本。
- **分支**:`main`(基线)。

## 2. 迁移规则与工具(固化在技能,本文件不赘列)

- 本仓**不做**命名替换迁移(上游为纯 CUDA 代码,无厂商专有栈符号),移植靠 shim 补丁;
  通用符号替换方法见 `mars-hpcc-convert` 技能(本仓用不到)。
- shim 方案细节、已知坑、验证门禁体系见 `mars-hpcc-llamacpp` 技能(同源补丁的权威记录)。
- 离线真卡机构建运行方法论见 `mars-hpcc-offline-build` 技能。

## 3. 目录结构

- `include/` — 公共头文件(`ggml.h`、`ggml-backend.h`、`ggml-cuda.h` 等)
- `src/` — ggml 核心与全部后端(`ggml-cpu/`、`ggml-cuda/`、`ggml-hip/`、`ggml-vulkan/` 等;
  本移植仅构建/验证 `ggml-cuda`(经 shim)与 `ggml-cpu`)
- `src/ggml-cuda/vendors/` — 供应商 shim 层:`hpcc.h`(内建映射 mfma→`__builtin_htc_mma_*`、
  sdot4→软件 `__dp4a` 等)与 `hpcc_include/hip/hip_cooperative_groups.h`(转发 cu-bridge)
- `tests/` — 测试套件(`test-backend-ops` 为后端算子全量门禁)
- `examples/` — 上游示例
- `mars/` — 本移植:`ggml-hpcc-shim.patch`、`build_cmake.sh`
- `scripts/` — 上游同步/发布脚本(镜像机制遗留,保留)

## 4. 构建指南

### 4.1 前置(SDK / 工具链)

- `/opt/hpcc` SDK(含 `tools/cu-bridge`:`cucc`、`mock/`、`include/`)
- cmake ≥ 3.14、ninja(PATH 可得即可,可来自 pip venv)
- g++(主机编译器);python3(cu-bridge mock 脚本)

### 4.2 环境变量(由 `mars/build_cmake.sh` 自动设置)

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_PATH=$REPO/cuda-toolkit      # 脚本内物化的虚拟 CUDA 工具包
export CUCC_PATH=/opt/hpcc/tools/cu-bridge
export CPATH=$CUDA_PATH/include
export PATH=$CUDA_PATH/bin:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/ompi/lib:/opt/hpcc/htgpu_llvm/lib
```

### 4.3 编译器包装目录(虚拟 CUDA 工具包 `$TKIT`)

`mars/build_cmake.sh` 第 1–2 节自动搭建:
- `libcudart.so*` → `libruntime_cu.so`(**不是** `libhcruntime.so`;cucc 产物把 CUDA API 重命名
  为 `wcuda*`,由 `libruntime_cu.so` 提供——可执行文件链接期必需)
- `libcublas(Lt)`/`libcurand`/… → 对应 `libhc*` 库;`libcuda.so*` → `libsymbol_cu.so`
- `bin/nvcc` shim:CMake 探测协议走 `mock_nvcc.py`,真实编译走 `cucc`,
  `-Xcompiler` 主机编译器探测直接委托 `/usr/bin/g++`

### 4.4 构建步骤(命令 + 产物)

```bash
bash mars/build_cmake.sh              # configure + build(默认 16 jobs)
JOBS=8 bash mars/build_cmake.sh       # 限定并发
```

关键 configure 项(脚本内已固化):`-DGGML_CUDA=ON -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON
-DGGML_BACKEND_DL=ON -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_FA=ON
-DGGML_CUDA_FA_QUANTS=f16-f16 -DGGML_BUILD_TESTS=ON`,CUDA flags 携带
`-DGGML_USE_HIP -DGGML_USE_HPCC -DGGML_HIP_NO_VMM` 与 shim include(`src/ggml-cuda/vendors/hpcc_include`
+ `/opt/hpcc/include` + `/opt/hpcc/include/hcblas`)。

产物:`build-cmake/` 下 `libggml-base.so*`、`libggml.so*`、`libggml-cuda.so*`(动态后端)、
`libggml-cpu.so*`、`bin/test-backend-ops`。

### 4.5 内存/资源提示

- CUDA 后端全量编译(含 FA f16×f16 实例化)内存占用高,实机建议 `JOBS≤16`;
  低内存机器可降 `GGML_CUDA_FA_QUANTS` 或关 FA(性能下降,仅调试用)。

## 5. 已知问题与规避(实机踩坑,继承自同源补丁的 llama.cpp-mars 实践)

1. **`wcuda*` 未定义符号(链接期)**:cucc 编译产物把 CUDA API 重命名为 `wcuda*`
   (`wcudaMalloc` 等),由 `libruntime_cu.so` 提供。`libcudart.so*` 必须指向
   `libruntime_cu.so`(**不是** `libhcruntime.so`);共享库可带未定义符号链接成功,
   可执行文件(如 `test-backend-ops`)链接必炸——别被"库编出来了"迷惑。
2. **ninja 不跟踪软链目标变化**:改 `libcudart.so` 软链后删除旧 `.so` 产物强制重链,
   用 `readelf -d` 核对 NEEDED。
3. **`GGML_ALL_WARNINGS`(默认 ON)触发主机编译器探测**:`ggml_get_flags` 调
   `nvcc -Xcompiler --version`/`dumpversion`,cucc 无输出会炸。规避:构建脚本已带
   `-DGGML_ALL_WARNINGS=OFF` + nvcc shim 拦截 `-Xcompiler` 探测双保险。
4. **`CMAKE_CUDA_HOST_COMPILER` 不设时 CUDA_CCVER 为空**,同样炸 `ggml_get_flags`;
   脚本已显式设 `/usr/bin/g++`。
5. **禁止 `CUCC_CMAKE_ENTRY=2`**(mock 模式 .cu 不真编,ninja 显示 Building 但无产物)。
6. **Windows 侧签出的树是 CRLF**:与 LF 补丁做 `git apply` 校验前必须全树 CRLF→LF 规范化。
7. **cu-bridge 驱动依赖自身目录定位 `conf.json`**:不要把 `cucc`/`nvcc` 软链进中转目录;
   `CUDA_PATH` 指虚拟工具包本尊(其 `bin/conf.json` 软链回 cu-bridge)。
8. **`test-backend-ops -b` 为单值参数(后传覆盖先传)**:多 `-b` 连用时仅最后一个生效,
   且名字不匹配的设备被 "Skipping" 并**计入通过数**——`-b HPCC0 -b HPCC1 -b CPU` 实际
   只测 CPU,是假门禁。正确做法:每后端单独跑(`-b HPCC0`、`-b HPCC1`、`-b CPU`),
   或不带 `-b` 跑(测全部 GPU 设备、自动跳过 CPU)。

## 6. 验证状态(真机实测,2026-12-20,2× Mars GPU)

- [x] `test-backend-ops -b CPU`:**28017 OK / 0 FAIL**(TBO_EXIT=0)
- [x] `test-backend-ops -b HPCC0`:**23742 OK / 0 FAIL**(TBO_EXIT=0,0 驱动报错)
- [x] `test-backend-ops -b HPCC1`:**23742 OK / 0 FAIL**(TBO_EXIT=0;8 次
      `htkwCreateQueueBlock` 队列超时,均自动重试恢复——当时另一卡上有外部负载)
- [x] 设备日志:`HPCC (CDNA3-compat 0x942), VMM: no, Wave Size: 64` ×2(GPU 型号标识按规范略)
      显存 65120 MiB/卡
- [x] 动态后端加载:`load_backend: loaded HPCC backend from .../libggml-cuda.so`
      (独立构建导出 `ggml_backend_init`,GGML_BACKEND_DL 生效)
- [x] 与 llama.cpp-mars v1.2.0 产物一致性抽查:FA(fattn)内核符号 **215:215** 完全一致;
      导出 ggml 符号 1192:1191,唯一差异 `ggml_backend_init`(llama.cpp 侧构建为静态链接
      配置不导出该入口——CMake 配置差异,非源码差异)
- [x] **CUDA graphs 实测(2026-12-20,经同源 llama.cpp 消费方验证)**:
      - 运行时特性位 `USE_GRAPHS = 1`(system_info);warmup→capture→instantiate→launch→reuse
        全链路工作(48 token 运行:95 次 reused、4 次 warmup complete、0 错误)
      - 正确性:Qwen3.5-2B Q4_K_M 贪心 48/256 token 输出与 graphs OFF **逐字节一致**
      - 性能(llama-bench,-p 512 -n 128):Qwen3.5-2B tg128 87.69→90.81 t/s(**+3.6%**,
        方差 ±0.08→±0.01);Qwen4-35B-A3B tg128 31.16→33.38 t/s(**+7.1%**);pp512 持平
      - 已知降级:`cudaGraphExecUpdate` 在 Mars 运行时返回 update failure(4 次/48 token),
        ggml 按设计回退 destroy+re-instantiate(功能无损;稳态解码不受影响,属后续优化点)
      - 运行时基础:`libruntime_cu.so` 完整映射 capture/instantiate/launch/ExecUpdate →
        `hcGraph*`(libhcruntime.so 导出 144 个 hcGraph* 符号)
- 备注:GPU 后端测试数(23742)少于 CPU(28017)为上游 tbo 按后端能力跳过不支持算子
      组合的正常行为;首次 HPCC0 运行曾因该卡外部负载出现队列创建超时挂起,卡空闲后
      复跑干净通过(环境因素,非构建问题)。

## 6A. 功能测试闭环与 runner 记录（§5A 规范，AGENTS 承载不写入 README）

| 日期 | 场景 | 结论 | 说明与处理 |
|---|---|---|---|
| 2026-12-25 | 一键 runner 入库 + 真机终验 | 见下 | `bash mars/tests/run_all.sh`（GPU1 + flock + 逐后端 tbo CPU/HPCC0/HPCC1 + 结构自检 + 测毕 ht-smi 复核；`GGML_SKIP_CPU=1` 仅 GPU 腿）；tbo 二进制增量构建（fa-venv cmake，target test-backend-ops） |
| 2026-12-25 | 四态清单新增 | 在位 | `mars/reports/ops-coverage.md`（逐后端 0 失败=100%）+ `api-coverage.md`（导出符号面 1192/1192，分母口径头部声明）；README 中英双版十节 |

- **Runner 真机复现记录（2026-12-25）**：tbo 门禁基线 CPU 28017/0、HPCC0
  23742/0、HPCC1 23742/0（2026-12-20 发布门禁）；本轮 runner 复跑结果见
  提交记录与 `mars/reports/`。

## 7. 已知限制/边界

- FlashAttention 仅 f16×f16 KV 组合;其它组合需追加 `GGML_CUDA_FA_QUANTS` 实例并重编。
- 未启用 VMM;多卡 peer copy 行为未专项验证。
- CUDA graphs 已启用,但 `cudaGraphExecUpdate` 走回退路径(re-instantiate)——
  图属性变化的步进付重实例化代价;MoE `mul_mat_id` 回退路径会同步流、该图不走 graphs
  (上游行为,非 Mars 特有)。调试:`GGML_CUDA_GRAPH_DEBUG=1` + llama 侧 `-v`
  (ggml DEBUG 级日志需 verbosity ≥ DEBUG 才透出);`GGML_CUDA_DISABLE_GRAPHS=1` 可关。
- 除 `ggml-cuda`(经 shim)与 `ggml-cpu` 外的后端未构建未验证。
- 本仓为**源码发布**,无预编译附件;预编译产物随消费方(llama.cpp-mars 等)交付。
- shim 补丁单一事实源在 llama.cpp-mars;升级时先在 llama.cpp-mars 验证,再同步本仓
  (去 `ggml/` 前缀重放)。

## 8. 相关技能

- `mars-hpcc-llamacpp`(同源 shim 补丁的权威记录:方案、构建、门禁、坑)
- `mars-hpcc-offline-build`(离线真卡机构建运行方法论)
- `mars-hpcc-github`(发布规范:commit/README/Release/审计)