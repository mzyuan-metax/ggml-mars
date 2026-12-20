# ggml-mars

## 概述

ggml 是一个用于机器学习的张量库:纯 C/C++ 实现、无第三方依赖、零运行时内存分配,
提供 2–8 bit 整数量化与多种微缩放格式,并支持 CPU、GPU、NPU 与浏览器等广泛后端。
本仓库将 ggml 的 CUDA 后端经供应商 shim 适配到 Mars HTHPCC 软件栈,在 Mars GPU 上运行。

> 上游源:[ggml-org/ggml](https://github.com/ggml-org/ggml)(MIT)。ggml 上游开发位于
> [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 的 `ggml/` 子树,本仓基线与其同步。
> **Mars 版本**:`ggml1.3.0-hpcc3.10.2.6`——本仓发布版本标识;其余版本线信息见 tags 与
> [AGENTS.md](AGENTS.md)。

## 特性

**支持**:
- CPU 后端(x86_64/ARM 等, SIMD 内核与上游一致)
- CUDA 后端经 `GGML_USE_HIP` + `GGML_USE_HPCC` 双宏供应商 shim 运行于 Mars GPU
  (设备以 CDNA3 兼容形态呈现,wave64 执行模型)
- FlashAttention CUDA 内核(f16×f16 KV 组合)
- 共享库构建(`BUILD_SHARED_LIBS`)+ 后端动态加载(`GGML_BACKEND_DL`,产出 `libggml-cuda.so`)
- GGUF 读写(`gguf.cpp`)、ggml 后端注册表/调度器等全部上游核心能力
- `test-backend-ops` 全算子后端测试

**不支持 / 已知限制**:
- 其余 GPU/加速后端(Vulkan、Metal、SYCL、HIP 原生、CANN、MUSA、WebGPU 等)不构建不验证
- VMM 关闭;FlashAttention 仅 f16×f16 KV 组合;CUDA graphs 的 ExecUpdate 走回退路径
  (re-instantiate,功能无损;细节见 AGENTS.md)
- 非 CUDA 路径的 Mars 专属优化(如专用内存分配器调优)未做

**分支与版本特性**:

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | ggml v1.3.0 | 当前基线;与 llama.cpp v1.2.0 树内 ggml 子树一致 |

## 编译

前置条件:Mars HTHPCC SDK(`/opt/hpcc`,含 cu-bridge 工具链)+ cmake/ninja;完整环境与包装目录见 [AGENTS.md](AGENTS.md)。

```bash
bash mars/build_cmake.sh
```

产物:`build-cmake/` 下的 `libggml*.so*`(含动态 `libggml-cuda.so`)与 `test-backend-ops`。

## 验证

```bash
./build-cmake/bin/test-backend-ops -b HPCC0   # GPU 后端(多卡依次 HPCC1、HPCC2…)
./build-cmake/bin/test-backend-ops -b CPU     # CPU 后端
```

测试条件:Mars GPU 真机;`HPCC0` 为 shim 注册的设备名。注意 `-b` 只接受**单个**后端名
(多次传入仅最后一个生效,被跳过的设备计为通过——勿以多 `-b` 连用作为门禁)。
逐项测试数据见 [AGENTS.md](AGENTS.md)。

## 运行

```bash
cmake --install build-cmake --prefix <prefix>   # 安装 libggml* + 头文件 + pkg-config
```

- Demo 案例:`examples/simple`(矩阵乘最小示例)、`examples/ggml-net` 等上游示例
- 模型:ggml 为张量库,不直接跑模型;典型消费方为 llama.cpp(其 Mars 移植版 llama.cpp-mars
  已在 Mars GPU 端到端验证)
- 算子性能:继承 llama.cpp-mars 真机基线(见其 AGENTS.md)

## Release 情况

各版本以 tag 发布(源码 release,无预编译附件);见 [Releases](../../releases) 页。
许可与引用:见 [LICENSE](LICENSE)(MIT);ggml 为 MIT 许可开源项目。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改,仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险,均由使用者自行承担,仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱:labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.