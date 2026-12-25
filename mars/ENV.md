# ENV — 真机环境快照 — ggml-mars

> 真卡机环境事实口径（无 IP/凭据）。复现对照此文件；约束与过程见根目录
> AGENTS.md §4–§5。

| 项 | 值 |
|---|---|
| GPU | Mars GPU ×2（HPCC0/HPCC1 双后端门禁；本活动统一 GPU1 起 GPU 腿，GPU0 外部负载时排队） |
| SDK | HTHPCC SDK 3.10.2.6（`/opt/hpcc`：htcc + cu-bridge + hc* 运行库） |
| 编译器 | cu-bridge 链（nvcc/gnu → cucc → htcc）+ g++（主机） |
| cmake / ninja | pip venv 提供（如 fa-venv/bin） |
| 虚拟工具包 | `mars/build_cmake.sh` 自动物化（libcudart→libruntime_cu 等） |
| GPU 锁 | `flock -w 14400 ~/.gpu-test.lock`（runner 内置） |
| 资源纪律 | 编译 JOBS≤16 与 GPU 作业错峰；测毕 ht-smi 复核 Process 段无遗留 |

## 关键环境变量（build_cmake.sh 自动设置）

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_PATH=$REPO/cuda-toolkit      # 脚本内物化的虚拟 CUDA 工具包
export CUCC_PATH=/opt/hpcc/tools/cu-bridge
export PATH=$CUDA_PATH/bin:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/ompi/lib:/opt/hpcc/htgpu_llvm/lib
```
