# QUICK_START — ggml-mars

> 根目录 README「编译/验证/运行」三节只留可复制代码块；详细步骤与注意事项
> 统一在此。环境口径见 [ENV.md](ENV.md)；约束与踩坑见根目录 AGENTS.md §4–§5。

## 1. 构建（CMake + 虚拟 CUDA 工具包）

```bash
bash mars/build_cmake.sh              # configure + build（默认 16 jobs）
JOBS=8 bash mars/build_cmake.sh       # 限定并发（低内存机）
```

脚本自动搭建虚拟 CUDA 工具包（`libcudart.so*`→`libruntime_cu.so` 等符号链接 +
nvcc shim）并固化 configure 项（`-DGGML_CUDA=ON -DGGML_BACKEND_DL=ON
-DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_FA=ON
-DGGML_CUDA_FA_QUANTS=f16-f16 -DGGML_BUILD_TESTS=ON` + shim 双宏 flags）。
产物：`build-cmake/` 下 libggml*.so* + `bin/test-backend-ops`。

## 2. 验证（功能测试闭环）

一键 runner（GPU1 + flock + 逐后端 tbo + 测毕 ht-smi 复核）：

```bash
bash mars/tests/run_all.sh                 # tbo CPU + HPCC0 + HPCC1
GGML_SKIP_CPU=1 bash mars/tests/run_all.sh # 仅 GPU 后端
GGML_TBO=/path/to/test-backend-ops bash mars/tests/run_all.sh
```

- 退出码 0 = ALL PASS；报告落盘 /tmp/ggml-mars-functional-*.log。
- **门禁口径（重要）**：`test-backend-ops -b` 为单值参数（后传覆盖先传），且
  被跳过设备计入通过数——`-b HPCC0 -b HPCC1 -b CPU` 连用是假门禁；runner 已
  逐后端单独跑。
- GPU 腿跑前 `ht-smi` 确认目标卡空闲（卡上有外部负载时队列创建可能无限超时）。

## 3. 运行（消费方）

ggml 为库；消费方示例（llama.cpp-mars）或上游 `examples/` 目标。动态后端加载
冒烟：

```bash
# 消费方进程内 ggml_backend_load("./libggml-cuda.so") 后枚举设备
# 验证标志：load_backend: loaded HPCC backend from .../libggml-cuda.so
```
