# PERF — ggml-mars 性能台账（2026-12-26 优化轮 #11）

> 方法：`test-backend-ops perf -b CPU -o "MUL_MAT,"`（ggml 自带 op 级 perf 模式，
> 4096–16416 行 × 多 dtype/形状矩阵乘基线）。真机：Mars 真机 CPU 后端
> （build-cmake 产物）。**HPCC（GPU）后端基线阻塞于主机驱动态劣化**
> （htkwCreateQueueBlock timeout，见 backlog 2026-12-26 注记）——恢复后补 GPU 面。
> 复现：`./test-backend-ops perf -b CPU -o "MUL_MAT,"`（bin 目录）。

## CPU 后端 MUL_MAT 基线（2026-12-26 实测）

| 形状/类型 | us/run | GFLOPS |
|---|---|---|
| 2048×512×k16 f16 | 225.24 | 148.97 |
| 2048×512×k32 f16 | 221.02 | 303.64 |
| 2048×512×k48 f16 | 222.05 | 453.33 |
| 2048×512×k64 f16 | 220.01 | 610.04 |
| 16416×1×k128 f16（bs8/nr4） | 130.56 | 1.03 T |
| 4096×1×k14336 f32 | 454.35 | 258.48 |
| 4096×1×k14336 f16 | 126.36 | 929.40 |
| 4096×1×k14336 bf16 | 148.64 | 790.12 |
| 4096×1×k14336 q4_0 | 87.44 | 1.34 T |

## 解读与优化结论

1. **CPU 后端 matmul 健康**：k 维扫描 GFLOPS 随算术强度线性爬升（149→610 @ k16→64），
   n=1 向量形状（LLM  decode 态）达 0.9–1.3 TFLOPS——CPU 路径非瓶颈面。
2. **q4_0 量化路径 1.34 TFLOPS**（反融合量化权重读取主导）——量化 matmul 在 CPU 上
   访存 bound 特征明显，与 llama.cpp 口径一致。
3. **GPU（HPCC）面待驱动态恢复**：htkw queue 创建劣化阻塞 GPU op 基线；恢复后以同
   命令 `-b HPCC0` 补录（对照 CPU 面得加速比）。
4. op 名口径入档：ggml v1.3 无 MATMUL——matmul 即 `MUL_MAT`（`-o MATMUL` 假阴性根因）。

## GPU（HPCC0）面基线（2026-12-26 实测，驱动态恢复后补录）

| 形状/类型 | us/run | TFLOPS |
|---|---|---|
| 2048×512×k16 f16 | 12.14 | 2.76 |
| 2048×512×k32 f16 | 12.24 | 5.48 |
| 2048×512×k48 f16 | 12.34 | 8.16 |
| 2048×512×k64 f16 | 12.57 | **10.68** |
| 16416×1×k128 f16（bs8/nr4） | 961.87 | 0.1398 T |
| 128×1×k16416 f16 | 130.91 | 1.03 |
| 4096×7×14336 q4_K | ~110 | 7.47–8.45（多形状） |

**GPU/CPU 加速比**：k64 形状 10.68 / 0.610 ≈ **17.5×**；q4_K 8.45 / 1.34 ≈ **6.3×**
（量化面加速比低 = 反量化/访存占比高，与 CPU 面访存 bound 结论互证）。

环境注记：本轮 GPU0 队列在驱动态恢复后曾间歇超时（03:23 UTC tbo HPCC0 超时、
~03:55 UTC 复跑通过）——数字取复跑通过口径； contention 注记：运行期 GPU1 有外部
VLLM 负载（未触及 GPU0）。

## 复现命令

```bash
cd <build-cmake>/bin
./test-backend-ops perf -b CPU -o "MUL_MAT,"      # CPU 面
./test-backend-ops perf -b HPCC0 -o "MUL_MAT,"    # GPU 面
```
