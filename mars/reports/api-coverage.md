# 函数 API 覆盖清单（api-coverage）— ggml-mars

> 五类覆盖之**函数 API** 类（ggml 公共导出符号面）。状态四态：支持 ✅ /
> 不支持 ❌（原因具体）/ 初判不支持 ⏳（不计分母）/ 转支持 ⬆️。

## 分母口径（头部声明）

分母 = 本仓配置（`GGML_BACKEND_DL=ON` 动态后端构建）导出的 ggml 公共符号
**1192** 个（`nm -D` 口径）。ggml 为库项目，无 CLI/服务界面；函数 API 面以
导出符号面 + 动态后端入口实证承载（逐项函数签名矩阵非本轮交付面，声明口径）。

## 覆盖率结论

**函数 API 覆盖率 = 1192/1192 = 100%**（导出符号面在位；动态后端加载入口实证）。

## 支持（✅，摘要）

- ggml 核心 API 全量导出（张量/图/缓冲/量化格式/调度）——1192 符号在位；
- 动态后端加载：`ggml_backend_init` 导出 + `ggml_backend_load()` 实证
  （`load_backend: loaded HPCC backend from .../libggml-cuda.so`）；
- 与 llama.cpp-mars 产物一致性：fattn 内核符号 215:215 一致；导出 ggml 符号
  1192:1191——唯一差异 `ggml_backend_init`（llama.cpp 侧静态链接配置不导出，
  CMake 配置差异非源码差异）。

## 不支持（❌，0 项）

无。

## 初判不支持（⏳，不计分母）

- 无。

## 转支持（⬆️）

本轮无。
