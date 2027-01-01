<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/solokv-lockup-dark.svg">
  <img alt="SoloKV" src="docs/media/solokv-lockup-light.svg" width="340">
</picture>

<p><strong>Official cross-layer shared KV caching library &amp; runtime for pretrained language models</strong></p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#news">News</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#official-model-releases">Models</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#community-ecosystem--hardware-reports">Ecosystem</a> ·
  <a href="#supported-architectures--contributing">Architectures</a> ·
  <a href="#citation">Citation</a>
</p>

<p>
  <a href="https://doi.org/10.5281/zenodo.25782297"><img src="https://img.shields.io/badge/Paper-DELOS-1f2937?style=flat-square" alt="Paper"></a>
  <a href="https://huggingface.co/solokv"><img src="https://img.shields.io/badge/Hugging%20Face-solokv-f59e0b?style=flat-square" alt="Hugging Face"></a>
  <a href="https://modelscope.cn/profile/MyagentGPT"><img src="https://img.shields.io/badge/ModelScope-MyagentGPT-4f46e5?style=flat-square" alt="ModelScope"></a>
  <a href="https://github.com/vllm-project/vllm"><img src="https://img.shields.io/badge/vLLM-%E2%89%A5%200.36-2563eb?style=flat-square" alt="vLLM"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square" alt="License"></a>
  <a href="https://ifdian.net/a/1024M"><img src="https://img.shields.io/badge/Afdian%20%2F%20%E7%88%B1%E5%8F%91%E7%94%B5-1024M-946ce6?style=flat-square" alt="Afdian / 爱发电"></a>
</p>

<p><strong>English</strong> · <a href="README_ZH.md">简体中文</a></p>

</div>

---

## Overview

**SoloKV** is the official open-source library and inference runtime for ***DELOS: Depth-Independent KV Caching for Pretrained Language Models*** ([DOI: 10.5281/zenodo.25782297](https://doi.org/10.5281/zenodo.25782297)). **With zero post-training weight updates, zero sliding-window truncation, and zero multi-layer chunk buffers**, SoloKV decouples layer-specific RoPE positional phase from matrix-absorbed content subspace projections on frozen pretrained checkpoints, merging multi-layer attention KV caches from token one into a single global shared KV cache while preserving 100% of historical tokens.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/solokv-overview-dark.svg">
  <img alt="SoloKV Capacity and Fidelity Overview" src="docs/media/solokv-overview-light.svg" width="100%">
</picture>
</div>

SoloKV provides a modular cross-architecture library and serving runtime:

- **Offline Shared-KV Extraction (`solokv fit`)**: Extracts and calibrates four shared-KV `.safetensors` tiers — 5× BF16, 10× FP8, 20× INT4, and 40× Extreme — from frozen pretrained checkpoints in ~1–2 minutes in closed form (~2–5 minutes with `--calibrate`) without altering backbone parameters.
- **Zero-Risk Reversible Loading**: Apply calibrated shared-KV projections onto existing local weights on demand, or stop the server anytime to restore the unmodified per-layer baseline with zero duplicate model storage on disk.
- **Zero-Patch vLLM Backend with Dual-Path Prefill & Native MTP**: Integrates with vLLM 0.36+ through the standard `vllm.general_plugins` entrypoint with zero vLLM source-file edits or C++ compilation, combining Online-Softmax Flash-QSA prefill, matrix-absorbed decode, automatic prefix caching, and Multi-Token Prediction across NVIDIA Ampere, Ada, Hopper, and Blackwell GPUs.
- **PyTorch & Triton Reference Runtime**: Standalone `mount_solokv` and `SoloKVEngine` APIs for offline calibration and custom model families.

---

## News

- **[2027-01] SoloKV v0.3 · `Qwen3.8-Flash-Next` (125B-A5B) & Native `llama.cpp / GGUF` Support**: Added native `ggml` / `llama.cpp` single-slot KV integration ([`integrations/llama.cpp/`](integrations/llama.cpp/README.md)), `solokv export-gguf` / `solokv embed-gguf` CLI tools, and calibrated four-tier `Qwen3.8-Flash-Next` (`125B-A5B`, 12 full-attention layers merged into 1 shared slot: `100%` 8K–256K NIAH, `93.3%` GSM8K, `96.9%` HumanEval, `256K` attention KV compressed from `6,168 MiB` to `313.2 MiB`). On `Qwen4-35B-A3B` embedded GGUF, full `256K` context runs inside **`7.63 GiB` (`< 8 GB`) GPU VRAM** with `-ncmoe 40`.
- **[2026-12] Flagship Native Release · Qwen4-35B-A3B**: Released standalone shared-KV weights alongside Official SoloKV Native Models for vLLM 0.36+ Dual-Path and MTP serving. Shrinks 1M-token KV cache from 20.00 GB down to **1.15 GB (20×) and 0.56 GB (40×)** across RTX 30 / 40 / 50, A100, L4, H100, and Blackwell GPUs, unlocking 256K+ context on a single 24 GB GPU and 16 × 256K concurrent streams on 32 GB.
- **[2026-12] Paper & General Library · DELOS & SoloKV v0.2**: Released the DELOS preprint alongside the general `solokv fit` frozen-backbone extraction pipeline and zero-config `vllm.general_plugins` runtime.

---

## Quick Start

### 1. Install · Linux & Windows

```bash
# Linux or Windows WSL2 (recommended inside a Python >= 3.10 venv / conda environment):
pip install "solokv[vllm]"
# Add ModelScope support for fast downloads in China:
# pip install "solokv[vllm,modelscope]"

# Windows One-Line Setup (run in PowerShell — installs WSL2 venv + `solokv` Windows shim):
irm https://raw.githubusercontent.com/Alexios-M/SoloKV/main/install.ps1 | iex

# Official Docker (binds 0.0.0.0:8000 automatically inside container):
git clone https://github.com/Alexios-M/SoloKV.git && cd SoloKV
docker build -t solokv .
docker run --gpus all --ipc=host -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface solokv solokv/Qwen4-35B-A3B-SoloKV-INT4
```

### 2. Serve in One Command (Plain `vllm serve` or `solokv serve`)

Once installed, **plain `vllm serve` automatically activates SoloKV via `vllm.general_plugins`** with zero source-file patching. Using `solokv serve` additionally probes your free VRAM and host RAM, dynamically selects the best fit profile and tier, and prints the exact equivalent `vllm serve` command:

```bash
# Option A — Official SoloKV Native Models (fresh download, built-in four-tier shared KV cache):
solokv serve solokv/Qwen4-35B-A3B-SoloKV-INT4              # 24–32 GB single GPU (add --mtp on 32 GB+; add --offload on 24 GB desktop w/ monitor)
solokv serve solokv/Qwen4-35B-A3B-SoloKV-FP8 --mtp         # 48 GB+ workstation GPU · 10x + Native MTP

# Or run standard native vLLM directly (auto-discovers solokv_caches/ with zero env vars):
vllm serve solokv/Qwen4-35B-A3B-SoloKV-INT4 --language-model-only --gpu-memory-utilization 0.95

# Option B1 — Drop-In ~65 MB Retrofit onto Existing Local Qwen4-35B-A3B (zero weight edits, delete anytime to restore):
# 1) Download a single ~65 MB projection into <your_model>/solokv_caches/ (use solokv_fp8.safetensors on 36 GB+, solokv_extreme.safetensors for tight 24 GB):
hf download solokv/Qwen4-35B-A3B-SoloKV-Caches solokv_int4.safetensors \
  --local-dir /path/to/your/Qwen4-35B-A3B/solokv_caches
# 2) Serve with solokv serve OR your existing vllm serve command (add --mtp on 32 GB+):
solokv serve /path/to/your/Qwen4-35B-A3B                   # or plain: vllm serve /path/to/your/Qwen4-35B-A3B --language-model-only --gpu-memory-utilization 0.95
# 12 GB – 16 GB GPU (+ >=48 GB System RAM; PCIe MoE offload at reduced decode speed):
solokv serve /path/to/your/Qwen4-35B-A3B-4bit --offload --max-len 65536
# 3) Restore 100% unmodified original model anytime — just delete the folder (or run with SOLOKV_DISABLE=1):
rm -rf /path/to/your/Qwen4-35B-A3B/solokv_caches

# Option B2 — Zero-Touch On-the-Fly Overlay (also works on HF repos already cached in ~/.cache/huggingface):
solokv serve /path/to/your/Qwen4-35B-A3B --caches solokv/Qwen4-35B-A3B-SoloKV-Caches
solokv serve Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16 --caches solokv/Qwen4-35B-A3B-SoloKV-Caches

# Tip: override tiers via --tier fp8 | int4 | extreme | bf16, or pass --dry-run to inspect the memory plan
```

On Linux DGX Spark (GB10), set `SOLOKV_SHARED_LIMIT_GIB` to budget against a host-wide memory ceiling. For example, `SOLOKV_SHARED_LIMIT_GIB=95 solokv serve Qwen4-35B-A3B-SoloKV-INT4 --dry-run` subtracts current system use (`MemTotal - MemAvailable`) from 95 GiB, caps the result by CUDA free memory, and reserves room for CPU weights and system overhead. Dry runs leave local sidecars in place. The limit applies during planning only. It cannot enforce runtime peaks or account for future allocations by other processes. Avoid `--no-plan` and manual memory overrides when relying on this estimate.

- **Checkpoint Compatibility & Native `llama.cpp / GGUF`**: `solokv serve` works directly on Hugging Face / vLLM `.safetensors` checkpoints (`BF16`, `FP8`, `INT8`, `AWQ`, `GPTQ`, `compressed-tensors`) with automatic VRAM + system-RAM hybrid offload (`--offload`). For **`GGUF` / `llama.cpp`** (including Windows native CUDA and `< 8 GB` GPU + RAM hybrid offload), use [`integrations/llama.cpp/`](integrations/llama.cpp/README.md) with either zero-flag embedded `.gguf` checkpoints or `--solokv-caches solokv_int4.gguf` sidecars (`solokv export-gguf` / `solokv embed-gguf`). For heavily fine-tuned derivatives whose attention weights drifted, regenerate matched projections in ~1–2 min closed-form (~2–5 min with `--calibrate`) via `solokv fit --calibrate`. On Windows WSL2, raise the default 50% RAM cap in `%UserProfile%\.wslconfig` (`[wsl2]` → `memory=48GB`, then `wsl --shutdown`) before running `Qwen4-35B-A3B`, especially with `--offload`.
- **Automatic Prefix Caching**: Enabled by default across all tiers with native-equivalent hit rates, reaching 99.3% revisit hit rate across 8 × 48K concurrent coding sessions on a single 32 GB GPU and cutting response latency from 5.62 s to 0.22 s.
- **Native `--mtp` Guidance**: Accelerates interactive 1–8 stream chat and coding-agent decode by 40%–85% on 32 GB+ GPUs (+~2.1 GiB draft-layer VRAM; `solokv serve` automatically disables `--mtp` on tight 24 GB or PCIe `--offload` setups to prevent OOM).

### 3. Adapt Custom Fine-Tunes & Other Architectures

```bash
pip install "solokv[fit]"

# Extract & calibrate 5x / 10x / 20x / 40x shared-KV .safetensors weights from a frozen model
# Pass --corpus-jsonl your_texts.jsonl with diverse samples for optimal calibration alignment
solokv fit /path/to/your-model -o ./solokv_caches --calibrate --export-extreme
```

### 4. Local Agent & Client Integration

The server exposes a standard OpenAI-compatible API at `http://127.0.0.1:8000/v1`:

- **Desktop Clients (Cherry Studio, Open WebUI, Chatbox)**: Provider `OpenAI Compatible`, Base URL `http://127.0.0.1:8000/v1`, API Key `solokv`.
- **Coding Agents (OpenCode, Cline, Roo Code, Cursor)**: Select `OpenAI Compatible`, point Base URL to `http://127.0.0.1:8000/v1`, and set the served model ID.

---

## Official Model Releases

SoloKV merges all 10 full-attention KV caches on `Qwen4-35B-A3B` and all 12 full-attention KV caches on `Qwen3.8-Flash-Next` (`125B-A5B`) into a single shared KV cache. Both standalone `SoloKV-Caches` weights and Official SoloKV Native Models are hosted on Hugging Face and ModelScope.

| Repository | Base Weights | Size | Recommended Setup | Default Tier | Links |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **`Qwen4-35B-A3B-SoloKV-Caches`** | Any same-lineage Qwen4-35B-A3B | ~65 MB/tier (.safetensors + .gguf) | Zero-redownload mount onto local BF16, FP8, INT8, 4-bit, FP8-KV, or GGUF weights | 10× / 20× | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-Caches) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches) |
| **`Qwen4-35B-A3B-SoloKV-INT4`** | Qwen4-35B-A3B 4-bit AWQ | 35.3 GiB | 24–32 GB single consumer GPU (or 12–16 GB GPU + >=48 GB RAM offload) | 20× INT4 | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-INT4) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4) |
| **`Qwen4-35B-A3B-SoloKV-FP8`** | `Qwen/Qwen4-35B-A3B-FP8` | 56.3 GiB | 36–48 GB+ with host-RAM PLE, or 80 GB+ full VRAM | 10× FP8 | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-FP8) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8) |
| **`Qwen4-35B-A3B-SoloKV-BF16`** | `Qwen/Qwen4-35B-A3B` | 106.1 GiB | 80 GB+ workstation or server GPU | 10× FP8 | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-BF16) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-BF16) |
| **`Qwen4-35B-A3B-SoloKV-GGUF`** | `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M` | 32.8 GiB | `llama.cpp` CUDA · runs `256K` inside **`< 8 GB` GPU VRAM** (`-ncmoe 40`) or 24 GB+ GPU | 20× INT4 (embedded) | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-GGUF) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-GGUF) |
| **`Qwen3.8-Flash-Next-SoloKV-Caches`** | Any same-lineage `Qwen3.8-Flash-Next` (125B-A5B) | ~81 MB/tier (.safetensors + .gguf) | Zero-redownload mount onto local FP8 / BF16 / GGUF (12 layers -> 1 shared slot) | 12× / 24× | [HF](https://huggingface.co/solokv/Qwen3.8-Flash-Next-SoloKV-Caches) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen3.8-Flash-Next-SoloKV-Caches) |
| **`Qwen3.8-Flash-Next-SoloKV-GGUF`** | `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-IQ4_XS` | 87.3 GiB | `llama.cpp` CUDA · `256K` KV `6,168 MiB → 313.2 MiB` (`19.7×`), zero extra flags | 24× INT4 (embedded) | [HF](https://huggingface.co/solokv/Qwen3.8-Flash-Next-SoloKV-GGUF) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen3.8-Flash-Next-SoloKV-GGUF) |
| **`Qwen3.8-Flash-Next-SoloKV-FP8`** | `Qwen/Qwen3.8-Flash-Next-FP8` | 172.8 GiB | `vLLM 0.36+` · High-VRAM with host-RAM PLE, or GPU + system RAM hybrid offload (`--offload`) | 12× FP8 | [HF](https://huggingface.co/solokv/Qwen3.8-Flash-Next-SoloKV-FP8) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen3.8-Flash-Next-SoloKV-FP8) |

- **In-Place Shared-KV Weights (`SoloKV-Caches`)**: Checkpoints quantized from the same pretrained base share the attention activation subspace. SoloKV intercepts pre-cache attention activations right after `qkv_proj` and replaces per-layer KV storage directly, working out of the box on existing local BF16, FP8, INT8, AWQ / GPTQ 4-bit, and pre-quantized FP8-KV checkpoints without modifying files on disk.
- **Official SoloKV Native Models (`SoloKV-INT4`, `FP8`, `BF16`, `GGUF`)**: Recommended for fresh downloads — ready-to-run models with built-in shared-KV projections tuned directly on the corresponding base weights for out-of-the-box accuracy and throughput (upstream model notices in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).

---

## Benchmarks

Evaluated on Qwen4-35B-A3B with frozen base weights under vLLM 0.36.0. Complete measurement protocols and per-batch breakdowns across `B=1..64` are documented in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### 1. Consumer GPU Capacity & Cross-Generation Footprint

Unlike Blackwell-only NVFP4 KV caching (~8.0 GB at 1M tokens), SoloKV compresses 1M-token KV storage down to **1.15 GB (20×) and 0.56 GB (40×)** across NVIDIA Ampere (RTX 30 / A100), Ada (RTX 40 / L4), Hopper (H100), and Blackwell (RTX 50 / B200) GPUs:

| Hardware / Scale | Standard 10-Layer KV | SoloKV Shared KV | Practical Impact |
| :--- | :---: | :---: | :--- |
| **1M-Token KV Footprint** | 20.00 GB (~8.0 GB NVFP4) | **1.15 GB (20×) · 0.56 GB (40×)** | **7×–14× smaller than NVFP4 across RTX 30 / 40 / 50+** |
| **24 GiB GPU** · RTX 3090 / 4090 | 40K max (OOM at 64K+) | **167K – 398K token pool** | **Unlocks 166K – 256K+ context on a single 24 GB GPU** |
| **32 GiB GPU** · RTX 5090 | 0.42M (1 × 256K stream) | **3.81M – 5.71M token pool** | **14–16 × 256K concurrent streams · 8 × 48K agent sessions cached** |

### 2. Retrieval, Distribution Fidelity & Serving Throughput · `Qwen/Qwen4-35B-A3B-FP8`

| Metric | Official 10-Layer KV | SoloKV-FP8 (10×) | SoloKV-INT4 (20×) |
| :--- | :---: | :---: | :---: |
| **8K–256K Multi-Distractor NIAH (25 Cells)** | 100% (25/25) | **100% (25/25)** | **100% (25/25)** |
| **Autoregressive Perplexity** | 3.08 | **3.02** | **3.05** |
| **Top-5 Token Overlap / Stepwise KL Drift** | — | **99.2% / 0.027** | **99.5% / 0.029** |
| **Long-Context Prefill (64K)** | 27.4K tok/s | **27.8K tok/s** | **28.2K tok/s** |
| **Paged Batch Decode Throughput (`B=32`)** | 1,427 tok/s | **1,475 tok/s** | **1,474 tok/s** |

Interactive single-stream generation with native MTP reaches 213–224 tok/s, and automatic prefix caching maintains native-level hit rates out of the box.

<details>
<summary><strong>Storage layout &amp; four-tier fidelity breakdown</strong></summary>

<br>

Nominal 5×, 10×, 20×, and 40× tiers correspond to 16-bit, 8-bit, 4-bit, and half-width 4-bit shared KV representations across Qwen4's 10 full/sparse attention layers (`20,480 B → 1,180 B / 576 B` per token, including group-64 scales and higher-precision rotary channels). Qwen4's lightweight `QSAIndexer` keys and 30 `GatedDeltaNet` recurrent state buffers remain unmodified, expanding the end-to-end vLLM hybrid token pool on 32 GiB from `0.42M` to `3.81M–5.71M` tokens (`9.1×–13.6×`). `Top-5 Overlap` denotes teacher Top-1 token containment within the student's Top-5 predictions (`P(arg max p_teacher ∈ Top-5(p_student))`):

| Tier | Tier Class | Raw Row Size | Resident KV at 128K | Resident KV at 1M | Autoregressive PPL | Top-1 Agreement | Top-5 Overlap | Stepwise KLD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard 10-Layer KV | 1× | 20,480 B | 2.50 GB | 20.00 GB | 3.0807 | — | — | — |
| `SoloKV-BF16` | 5× | 4,096 B | 512 MB | 4.00 GB | 3.0573 | 93.6% | 99.3% | 0.0247 |
| `SoloKV-FP8` | 10× | 2,242 B | 280 MB | 2.19 GB | 3.0202 | 93.2% | 99.2% | 0.0273 |
| `SoloKV-INT4` | 20× | 1,180 B | 148 MB | 1.15 GB | 3.0548 | 93.0% | 99.5% | 0.0292 |
| `SoloKV-Extreme` | 40× | 576 B | 72 MB | 0.56 GB | 3.0845 | 91.9% | 98.9% | 0.0369 |

</details>

---

## Community Ecosystem & Hardware Reports

SoloKV separates portable `.safetensors` shared-KV subspace weights from engine-specific attention kernels, allowing third-party C++/CUDA runtimes to mount the same calibrated projections alongside official backends:

### Official Runtimes
- **vLLM 0.36+ (`vllm.general_plugins`)**: Zero-patch paged dual-path prefill, matrix-absorbed decode, automatic prefix caching, hybrid VRAM/RAM offload planning, and native MTP (`RTX 30 / 40 / 50`, `A100`, `L4`, `H100`, Blackwell).
- **`llama.cpp` / GGUF ([`integrations/llama.cpp/`](integrations/llama.cpp/README.md))**: Native C++/CUDA single-slot KV caching supporting zero-flag embedded `.gguf` checkpoints, `--solokv-caches` sidecars (`solokv export-gguf` / `solokv embed-gguf`), `< 8 GB` GPU + RAM hybrid `-ncmoe` offload at `256K`, and `SOLOKV_DISABLE=1` baseline toggle.
- **PyTorch & Triton (`SoloKVEngine` / `solokv fit`)**: Reference cross-layer shared-KV runtime and offline subspace extraction / calibration pipeline.

### Community Engine Ports & Hardware Benchmarks

| Runtime / Engine | Hardware & OS | Model & Tier | Verified Context & Measured Impact | Contributor & Report |
| :--- | :--- | :--- | :--- | :--- |
| **Basalt** (`qwen4exp` Blackwell CUDA, experimental) | Windows 11 · RTX 5080 16 GB + 64 GB RAM | `Qwen4-35B-A3B` NVFP4 + `SoloKV-FP8` | **509K (512K) context verified** · 2-turn passkey recall passed · host working-set RAM reduced **`28.58 GiB → 18.00 GiB` (`-10.59 GiB`)** | [@CarlosLiu-1](https://github.com/CarlosLiu-1) · [Issue #1](https://github.com/Alexios-M/SoloKV/issues/1) |
| **Radiance / Brilliance** (`qwen4exp` AMD ROCm/HIP, experimental) | Windows 11 · AMD RX 7900 XT 20 GB (`gfx1100`, ROCm 10.2) | `Qwen4-35B-A3B` + `SoloKV-INT4` (all 4 tiers supported) | **500K context decode `114.8 tok/s`** (vs `122.4 tok/s` native 4-bit KV) · 30K/500K A/B & 5/5 `ctest` passed | [@a935027590](https://github.com/a935027590) · [Issue #3](https://github.com/Alexios-M/SoloKV/issues/3) · [PR #76](https://github.com/adamczhang/Brilliance/pull/76) |

Community engine ports and hardware measurement reports (including `llama.cpp`, `SGLang`, `Basalt`, AMD ROCm/HIP, and Apple Silicon MLX/Metal) are welcome via GitHub Issues.

---

## Supported Architectures & Contributing

Single-slot cross-layer shared KV caching is naturally suited to modern hybrid architectures that interleave linear, recurrent, or sparse layers with global attention across dense and MoE backbones, while `solokv fit` also supports subspace extraction on standard full-attention transformers:

| Architecture Family | Representative Models | Offline Extraction (`solokv fit`) | Inference Runtime |
| :--- | :--- | :---: | :---: |
| **Hybrid Interleaved · Official Releases** | Qwen4-35B-A3B, Qwen3.8-Flash-Next (125B-A5B) | Official calibrated weights released | vLLM 0.36+ Paged Dual-Path + MTP · Native `llama.cpp / GGUF` |
| **Hybrid Linear & GQA Attention** | Qwen4 series, Qwen3-Next, Kimi Linear, MiniMax, Nemotron-H, Jamba | Supported (`--calibrate`) | PyTorch / Triton `SoloKVEngine` · vLLM PRs welcome |
| **Sparse & Latent Hybrid Attention** | GLM-5 series, DeepSeek series | Open for latent-adapter PRs | Community runtime PRs welcome |
| **Standard Full-Attention** | Llama, Mistral, Gemma, Qwen3 dense | Supported (multi-slot extensible) | PyTorch / Triton `SoloKVEngine` |

Pull requests and Issues are welcome for new calibrated `.safetensors` model adaptations, latent and grouped multi-slot extensions, and runtime integrations across vLLM, SGLang, llama.cpp, Strata, and MLX. For developers and AI coding agents (Claude Code, Cursor, Codex), the universal cross-model / cross-engine porting specification and golden reference verifier are provided in [`docs/PORTING_GUIDE.md`](docs/PORTING_GUIDE.md), [`AGENTS.md`](AGENTS.md), and [`scripts/verify_reference.py`](scripts/verify_reference.py). More Official SoloKV Native Models are in active preparation.

For research collaboration, custom model adaptation, or production deployment inquiries, feel free to open a GitHub Issue or reach out at [solokv.ai@outlook.com](mailto:solokv.ai@outlook.com). If you would like to support ongoing multi-architecture calibration and open-source compute costs, you can also sponsor the project on [Afdian (爱发电)](https://ifdian.net/a/1024M).

---

## Citation

If SoloKV is helpful in your research or engineering workflows, please consider citing our paper:

```bibtex
@misc{ma2026delos,
  title     = {DELOS: Depth-Independent KV Caching for Pretrained Language Models},
  author    = {Ma, Alexios},
  month     = dec,
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25782297},
  url       = {https://doi.org/10.5281/zenodo.25782297}
}
```

## License

SoloKV is licensed under the [Apache License 2.0](LICENSE). Please retain the attribution notice in [`NOTICE`](NOTICE) when redistributing source code, kernels, or calibrated shared-KV subspace weights. Upstream model notices are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
