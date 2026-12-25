[中文版](README_CN.md)

# ggml-mars

## 1. Overview

ggml is a tensor library for machine learning: pure C/C++, no third-party
dependencies, zero runtime memory allocation, with 2–8 bit integer quantization
and multiple micro-scaling formats, and broad backend support (CPU, GPU, NPU,
browser). This repository adapts ggml's CUDA backend to the Mars HTHPCC stack
via a vendor shim, running on Mars GPU.

> Upstream source: [ggml-org/ggml](https://github.com/ggml-org/ggml) (MIT).
> ggml upstream development lives in the `ggml/` subtree of
> [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp); this repo's
> baseline is synced with it.

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 1.3.0 | CUDA backend via dual-macro vendor shim; tbo gate per backend; CUDA graphs on; dynamic backend loading |

> Version line and release identifiers (incl. SDK version) live in
> [AGENTS.md](AGENTS.md) and tags; this section records upstream versions only.

## 2. Features

**Supported**:
- CUDA backend on Mars GPU via `GGML_USE_HIP` + `GGML_USE_HPCC` dual-macro
  vendor shim (9 files / 309 lines; no new backend, no kernel rewrites)
- test-backend-ops full operator gate per backend: CPU 28017/0, HPCC0 23742/0,
  HPCC1 23742/0 (0 failures each)
- CUDA graphs enabled (build default `GGML_CUDA_GRAPHS=ON`); verified through
  the same-source llama.cpp consumer (byte-identical greedy output; tg128
  +3.6% / +7.1% on two models)
- Dynamic backend loading (`GGML_BACKEND_DL=ON` exports `ggml_backend_init`)
- Byte-identical baseline with the llama.cpp-mars in-tree `ggml/` subtree
  (v1.2.0), full-tree diff verified

**Not supported / known limitations** (see [AGENTS.md](AGENTS.md) §7):
- FlashAttention f16×f16 KV only
- VMM not enabled; multi-GPU peer copy not specifically verified
- `cudaGraphExecUpdate` falls back to destroy+re-instantiate on the Mars
  runtime (functionally lossless; optimization point)
- Backends other than `ggml-cuda` (via shim) and `ggml-cpu` not built/verified

## 3. Functionality

Core capabilities: tensor graph construction + backend-agnostic execution
(CPU / Mars GPU), quantized tensor formats, dynamic backend loading — the
foundation layer for llama.cpp-mars and other consumers.

**Test coverage** (what exists is tested; itemized lists in `mars/reports/`):

| Category | Coverage | List |
|---|---|---|
| Operators (test-backend-ops) | **100%** per backend (CPU 28017/0, HPCC0 23742/0, HPCC1 23742/0) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API (exported ggml symbols) | **1192/1192** present; sole parity diff vs llama.cpp-mars = `ggml_backend_init` (CMake config, not source) | [api-coverage.md](mars/reports/api-coverage.md) |

> GPU backend test count (23742) < CPU (28017) is upstream tbo's normal
> per-backend capability skipping, not a defect.

## 4. Prompt

```text
Port ggml to Mars HTHPCC.
Build: mars/build_cmake.sh (virtual CUDA toolkit + nvcc shim via cu-bridge).
Verify: bash mars/tests/run_all.sh  (tbo gate per backend: CPU + HPCC0 + HPCC1)
```

Full prompt and constraints: [mars/PROMPT.md](mars/PROMPT.md) and
[mars/QUICK_START.md](mars/QUICK_START.md).

## 5. Build

```bash
bash mars/build_cmake.sh              # configure + build (default 16 jobs)
JOBS=8 bash mars/build_cmake.sh       # limit concurrency
```

Details (virtual toolkit, shim include paths, configure flags):
[mars/QUICK_START.md](mars/QUICK_START.md) §1 + [AGENTS.md](AGENTS.md) §4.

## 6. Verify

```bash
# per-backend separately (-b is single-valued; chaining is a fake gate)
test-backend-ops -b CPU
test-backend-ops -b HPCC0
test-backend-ops -b HPCC1

# one-click runner (tbo gate, flock-serialized)
bash mars/tests/run_all.sh
```

Details: [mars/QUICK_START.md](mars/QUICK_START.md) §2.

## 7. Run (Demo)

ggml is a library; consumers include llama.cpp-mars. Minimal smoke: build the
upstream `examples/` targets, or exercise via the tbo gate (step 6). Dynamic
backend loading smoke: `load_backend: loaded HPCC backend from .../libggml-cuda.so`
(verified, AGENTS §6).

## 8. Requirements

- Hardware: Mars GPU (two-card machine verified for HPCC0/HPCC1 legs)
- Software floor: HTHPCC SDK ≥ 3.10.2.6 (htcc + cu-bridge); cmake ≥ 3.14, ninja, g++
- Key dependencies: SDK toolchain only (ggml itself is dependency-free)

Dependency file: [mars/DEPS.md](mars/DEPS.md); installer:
`mars/scripts/install_deps.sh` is not applicable (no external deps; build env
setup in AGENTS.md §4).

## 9. Release

- Source release per tag (release identifier carries the stack suffix — see
  the Releases page and AGENTS.md; prebuilt artifacts ship with consumers,
  e.g. llama.cpp-mars); Releases page:
  https://github.com/mzyuan-metax/ggml-mars/releases
- License: MIT (upstream ggml).

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
