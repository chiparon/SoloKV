"""SoloKV memory planner: tier picking and the `solokv serve` preflight.

Pure functions on top of the Python stdlib. Importing this module never imports torch, vLLM or
transformers, so the preflight answers in well under a second, even on a machine that cannot
serve the model. Hardware is measured with `nvidia-smi` and `/proc/meminfo` (or
`GlobalMemoryStatusEx` on Windows). Two test overrides cap the measured values:

  - `SOLOKV_VRAM_CAP_GIB`: pretend the GPU has at most N GiB (free and total).
  - `SOLOKV_RAM_CAP_GIB` : pretend at most N GiB of host RAM is available.

Calibration constants (`ACTIVATION_GIB`, `GRAPH_GIB`, `KV_FACTOR`) are empirically profiled
under vLLM 0.36.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

GiB = float(1024 ** 3)

# Aligned SoloKV row bytes per token on Qwen4-35B-A3B (matches `SoloKVPagedLayout.row_bytes`).
DEFAULT_TIER_ROWS: dict[str, int] = {"bf16": 4096, "fp8": 2256, "int4": 1200, "extreme": 592}
AUTO_TIER_ORDER: tuple[str, ...] = ("fp8", "int4", "extreme")
TIER_ALIASES: dict[str, str] = {
    "bf16": "bf16", "5x": "bf16",
    "fp8": "fp8", "10x": "fp8",
    "int4": "int4", "20x": "int4",
    "extreme": "extreme", "40x": "extreme",
}

# Measured: indexer + mamba groups share the KV pool, so total cost is about 2.6-2.9x row bytes.
KV_FACTOR = 3.0
FIT_MARGIN = 1.05
# Measured `solokv_config` of the official Qwen4-35B-A3B SoloKV checkpoints (INT4 AWQ backbone).
OFFICIAL_SOLOKV_CONFIG: dict[str, float] = {"gpu_weight_gib": 22.33, "cpu_weight_gib": 12.98}
QWEN4_35B_WEIGHTS: dict[str, tuple[float, float]] = {
    "int4": (22.33, 12.98),  # 4-bit AWQ / GPTQ / compressed-tensors (~35.3 GiB on disk)
    "fp8": (33.20, 21.30),   # FP8 (~56.0 GiB on disk)
    "bf16": (68.50, 36.00),  # BF16 (~106.1 GiB on disk)
}
QWEN3_8_FLASH_NEXT_WEIGHTS: dict[str, tuple[float, float]] = {
    "int4": (62.00, 29.00),
    "fp8": (98.50, 47.00),
    "bf16": (196.00, 56.00),
}
OFFICIAL_NAME_RE = re.compile(r"qwen4-35b-a3b", re.IGNORECASE)
FLASH_NEXT_NAME_RE = re.compile(r"qwen3\.8-flash-next", re.IGNORECASE)

ACTIVATION_GIB: dict[str, float] = {"full": 1.3, "lean": 1.1, "eager": 1.1, "offload": 1.1}
GRAPH_GIB: dict[str, float] = {"full": 1.58, "lean": 0.22, "eager": 0.0, "offload": 0.22}
LEAN_FLAGS: tuple[str, ...] = ("--max-num-seqs", "4", "--max-num-batched-tokens", "2048")
UTIL_MARGIN_GIB = 0.3
UTIL_CAP = 0.97
HEADLESS_UTIL_CAP = 0.99
HEADLESS_FREE_RATIO = 0.98
RAM_MARGIN_GIB = 2.0
OFFLOAD_RAM_MARGIN_GIB = 4.0
MTP_WEIGHT_GIB = 2.1  # Empirically profiled MTP draft-layer VRAM overhead under vLLM 0.36
MIN_AUTO_LEN = 32768
DEFAULT_MAX_LEN = 262144


class InsufficientMemoryError(RuntimeError):
    """Raised by `plan_serve` when no profile fits. `solokv serve` prints it and exits 2."""

    exit_code = 2

    def __init__(self, message: str, measured: Mapping[str, Any] | None = None, required: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.measured = dict(measured or {})
        self.required = dict(required or {})


@dataclass
class Hardware:
    gpu_free_gib: float | None
    gpu_total_gib: float | None
    ram_avail_gib: float | None
    is_wsl: bool = False
    is_windows: bool = False
    gpu_name: str = ""
    gpu_real_total_gib: float | None = None
    vram_cap_gib: float | None = None
    unified_memory: bool = False
    shared_headroom_gib: float | None = None

    def __post_init__(self) -> None:
        if self.gpu_real_total_gib is None:
            self.gpu_real_total_gib = self.gpu_total_gib


@dataclass
class ModelInfo:
    model: str
    gpu_weight_gib: float | None
    cpu_weight_gib: float
    max_position: int | None
    multimodal: bool
    source: str
    is_gguf: bool = False
    is_bnb: bool = False


@dataclass
class ServePlan:
    profile: str
    util: float
    max_len: int
    tier: str
    vllm_args: list[str]
    cpu_offload_gib: float = 0.0
    warnings: list[str] = field(default_factory=list)
    measured: dict[str, Any] = field(default_factory=dict)
    mtp_enabled: bool = False


# ------------------------------------------------------------------------------
# Tier picking (shared with the vLLM plugin at spec time)
# ------------------------------------------------------------------------------

def normalize_tier(raw: str | None) -> str | None:
    if raw is None:
        return None
    t = str(raw).strip().lower().replace("\u00d7", "x")
    if t in ("", "auto"):
        return None
    if t not in TIER_ALIASES:
        raise ValueError(f"Unknown SoloKV tier {raw!r}; choose auto, fp8 (10x), int4 (20x), extreme (40x) or bf16 (5x).")
    return TIER_ALIASES[t]


def kv_tokens(avail_bytes: float, row_bytes: int) -> float:
    """KV capacity in tokens for `avail_bytes` of KV pool at `row_bytes` per token."""
    if row_bytes <= 0:
        return 0.0
    return max(0.0, float(avail_bytes)) / (KV_FACTOR * float(row_bytes))


def pick_tier(avail_bytes: float, max_len: int, tier_rows: Mapping[str, int], allow_bf16: bool = False) -> str:
    """Highest-precision tier whose capacity covers `1.05 * max_len`, else the smallest-row tier.

    Walks fp8 -> int4 -> extreme. bf16 is only considered when `allow_bf16` is set.
    """
    if not tier_rows:
        raise ValueError("pick_tier needs at least one tier")
    order = (("bf16",) if allow_bf16 else ()) + AUTO_TIER_ORDER
    need = FIT_MARGIN * float(max_len)
    for t in order:
        if t in tier_rows and kv_tokens(avail_bytes, int(tier_rows[t])) >= need:
            return t
    cands = {t: int(r) for t, r in tier_rows.items() if allow_bf16 or t != "bf16"} or {t: int(r) for t, r in tier_rows.items()}
    return min(cands, key=lambda t: cands[t])


# ------------------------------------------------------------------------------
# Hardware probe (no torch)
# ------------------------------------------------------------------------------

def _env_float(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _is_wsl() -> bool:
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False


# Keep the launcher free of CUDA contexts and avoid importing torch during
# preflight. The driver releases the primary context on child process exit.
_CUDA_MEMORY_PROBE = """
import ctypes as c
cuda = c.CDLL("libcuda.so.1")
ctx = c.c_void_p()
free, total = c.c_size_t(), c.c_size_t()
def check(status):
    if status:
        raise SystemExit(1)
check(cuda.cuInit(0))
check(cuda.cuDevicePrimaryCtxRetain(c.byref(ctx), 0))
check(cuda.cuCtxSetCurrent(ctx))
check(cuda.cuMemGetInfo_v2(c.byref(free), c.byref(total)))
print(free.value, total.value)
"""


def _query_nvidia_smi() -> tuple[float | None, float | None, str]:
    exe = shutil.which("nvidia-smi")
    if exe is None and Path("/usr/lib/wsl/lib/nvidia-smi").exists():
        exe = "/usr/lib/wsl/lib/nvidia-smi"
    if exe is None:
        return None, None, ""
    try:
        r = subprocess.run(
            [exe, "--query-gpu=memory.free,memory.total,name", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None, ""
    if r.returncode != 0 or not r.stdout.strip():
        return None, None, ""
    first = r.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) == 3 and parts[2] == "NVIDIA GB10" and parts[0] in ("[N/A]", "N/A"):
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-c", _CUDA_MEMORY_PROBE],
                capture_output=True, text=True, timeout=3, check=True,
            )
            free, total = map(int, result.stdout.split())
            if 0 <= free <= total and total > 0:
                return free / GiB, total / GiB, parts[2]
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        return None, None, parts[2]
    try:
        free_mib, total_mib = float(parts[0]), float(parts[1])
    except (IndexError, ValueError):
        return None, None, ""
    return free_mib / 1024.0, total_mib / 1024.0, (parts[2] if len(parts) > 2 else "")


def _query_ram_avail_gib() -> float | None:
    if sys.platform == "win32":
        try:
            import ctypes

            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MemStatusEx()
            st.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return st.ullAvailPhys / GiB
        except Exception:
            return None
        return None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) * 1024.0 / GiB
    except (OSError, ValueError, IndexError):
        return None
    return None


def _shared_headroom_gib(limit: str) -> float:
    """Remaining space below a host-wide MemTotal - MemAvailable limit."""
    try:
        cap = float(limit)
        if not math.isfinite(cap) or cap <= 0:
            raise ValueError
        fields = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:")):
                key, value, unit = line.split()
                if unit != "kB":
                    raise ValueError
                fields[key] = int(value)
        total, avail = fields["MemTotal:"], fields["MemAvailable:"]
        if not 0 <= avail <= total or total == 0:
            raise ValueError
    except (ValueError, KeyError, OSError) as exc:
        raise InsufficientMemoryError(
            "SOLOKV_SHARED_LIMIT_GIB requires a positive GiB limit and valid Linux /proc/meminfo."
        ) from exc
    return max(0.0, cap - (total - avail) * 1024 / GiB)


def probe_hardware() -> Hardware:
    """Measures free/total VRAM and available host RAM without importing torch."""
    free, real_total, name = _query_nvidia_smi()
    vcap = _env_float("SOLOKV_VRAM_CAP_GIB")
    total = real_total
    if vcap is not None and (real_total is not None or name != "NVIDIA GB10"):
        total = vcap if real_total is None else min(real_total, vcap)
        free = vcap if free is None else min(free, vcap)
    ram = _query_ram_avail_gib()
    rcap = _env_float("SOLOKV_RAM_CAP_GIB")
    if rcap is not None:
        ram = rcap if ram is None else min(ram, rcap)
    unified = name == "NVIDIA GB10"
    if unified and ram is not None and free is not None:
        free = min(free, ram)
    limit = os.environ.get("SOLOKV_SHARED_LIMIT_GIB")
    headroom = None
    if unified and limit is not None and free is not None:
        headroom = _shared_headroom_gib(limit)
        free = min(free, headroom)
    return Hardware(
        gpu_free_gib=free, gpu_total_gib=total, ram_avail_gib=ram,
        is_wsl=_is_wsl(), is_windows=(sys.platform == "win32"), gpu_name=name,
        gpu_real_total_gib=real_total, vram_cap_gib=vcap,
        unified_memory=unified,
        shared_headroom_gib=headroom,
    )


# ------------------------------------------------------------------------------
# Model memory info (config.json:solokv_config, safetensors index, official defaults)
# ------------------------------------------------------------------------------

def _cached_hub_file(repo: str, filename: str) -> Path | None:
    """Returns a hub file only if it is already in the local HF cache (never touches the network)."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:
        return None
    try:
        hit = try_to_load_from_cache(repo_id=repo, filename=filename)
    except Exception:
        return None
    return Path(hit) if isinstance(hit, str) and Path(hit).is_file() else None


def _read_json(fp: Path | None) -> dict[str, Any] | None:
    if fp is None or not fp.is_file():
        return None
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _weights_size_gib(root: Path) -> float | None:
    idx = _read_json(root / "model.safetensors.index.json")
    if idx is not None:
        total = (idx.get("metadata") or {}).get("total_size")
        if isinstance(total, (int, float)) and total > 0:
            return float(total) / GiB
    files = [p for p in root.glob("*.safetensors")]
    if files:
        return sum(p.stat().st_size for p in files) / GiB
    return None


def _detect_qwen4_35b_variant(model: str, cfg: Mapping[str, Any] | None, disk_gib: float | None) -> str | None:
    """Identifies Qwen4-35B-A3B variant (`int4`, `fp8`, or `bf16`) for accurate GPU/CPU PLE split."""
    name_match = bool(OFFICIAL_NAME_RE.search(model)) or bool(OFFICIAL_NAME_RE.search(str((cfg or {}).get("_name_or_path", ""))))
    arch_match = False
    if cfg:
        archs = [str(a) for a in (cfg.get("architectures") or [])]
        tc = cfg.get("text_config") or cfg
        arch_match = (
            "Qwen4MoeForConditionalGeneration" in archs
            and tc.get("num_hidden_layers") == 40
            and tc.get("hidden_size") == 2048
        )
    if not (name_match or arch_match):
        return None
    if disk_gib is not None:
        if disk_gib < 44.0:
            return "int4"
        if disk_gib < 75.0:
            return "fp8"
        return "bf16"
    if cfg is not None:
        qcfg = cfg.get("quantization_config") or {}
        if qcfg:
            qs = str(qcfg).lower()
            if "fp8" in qs and not any(tok in qs for tok in ("pack-quantized", "awq", "gptq", "'num_bits': 4", '"num_bits": 4')):
                return "fp8"
            return "int4"
        return "bf16"
    ml = model.lower()
    if any(tok in ml for tok in ("int4", "awq", "gptq", "w4a16", "4bit", "4-bit")):
        return "int4"
    if "fp8" in ml:
        return "fp8"
    if "bf16" in ml or ml.rstrip("/").endswith("qwen4-35b-a3b"):
        return "bf16"
    return "int4"


def _detect_qwen3_8_flash_next_variant(model: str, cfg: Mapping[str, Any] | None, disk_gib: float | None) -> str | None:
    """Identifies Qwen3.8-Flash-Next (125B-A5B, 48L, 12 QSA layers) variant (`int4`, `fp8`, or `bf16`)."""
    name_match = bool(FLASH_NEXT_NAME_RE.search(model)) or bool(FLASH_NEXT_NAME_RE.search(str((cfg or {}).get("_name_or_path", ""))))
    arch_match = False
    if cfg:
        archs = [str(a) for a in (cfg.get("architectures") or [])]
        tc = cfg.get("text_config") or cfg
        arch_match = (
            "Qwen4ExpForConditionalGeneration" in archs
            and tc.get("num_hidden_layers") == 48
            and tc.get("hidden_size") == 2560
        )
    if not (name_match or arch_match):
        return None
    if disk_gib is not None:
        if disk_gib < 110.0:
            return "int4"
        if disk_gib < 200.0:
            return "fp8"
        return "bf16"
    if cfg is not None:
        qcfg = cfg.get("quantization_config") or {}
        if qcfg:
            qs = str(qcfg).lower()
            if "fp8" in qs and not any(tok in qs for tok in ("pack-quantized", "awq", "gptq", "'num_bits': 4", '"num_bits": 4')):
                return "fp8"
            return "int4"
        return "bf16"
    ml = model.lower()
    if any(tok in ml for tok in ("int4", "awq", "gptq", "w4a16", "4bit", "4-bit")):
        return "int4"
    if "bf16" in ml:
        return "bf16"
    return "fp8"


def load_model_info(model: str, solokv_config: Mapping[str, Any] | None = None) -> ModelInfo:
    root = Path(model).expanduser()
    cfg = _read_json(root / "config.json") if root.is_dir() else _read_json(_cached_hub_file(model, "config.json"))
    sc = dict(solokv_config or (cfg or {}).get("solokv_config") or {})
    text_cfg = (cfg or {}).get("text_config") or {}
    max_pos = (cfg or {}).get("max_position_embeddings") or text_cfg.get("max_position_embeddings")
    archs = [str(a) for a in ((cfg or {}).get("architectures") or [])]
    multimodal = bool((cfg or {}).get("vision_config")) or any(a.endswith("ForConditionalGeneration") for a in archs)
    is_gguf = model.lower().endswith(".gguf") or (
        root.is_dir() and any(root.glob("*.gguf")) and not any(root.glob("*.safetensors"))
    )
    is_bnb = (
        "bitsandbytes" in str((cfg or {}).get("quantization_config", "")).lower()
        or any(tok in model.lower() for tok in ("bnb-4bit", "bnb_4bit"))
    )

    if "gpu_weight_gib" in sc:
        return ModelInfo(model, float(sc["gpu_weight_gib"]), float(sc.get("cpu_weight_gib", 0.0)),
                         int(max_pos) if max_pos else None, multimodal, "solokv_config", is_gguf=is_gguf, is_bnb=is_bnb)
    disk_size = _weights_size_gib(root) if root.is_dir() else None
    q4_var = _detect_qwen4_35b_variant(model, cfg, disk_size)
    if q4_var is not None:
        gpu_w, cpu_w = QWEN4_35B_WEIGHTS[q4_var]
        return ModelInfo(model, gpu_w, cpu_w, int(max_pos) if max_pos else DEFAULT_MAX_LEN,
                         True if cfg is None else multimodal, f"qwen4-35b-a3b ({q4_var})", is_gguf=is_gguf, is_bnb=is_bnb)
    fn_var = _detect_qwen3_8_flash_next_variant(model, cfg, disk_size)
    if fn_var is not None:
        gpu_w, cpu_w = QWEN3_8_FLASH_NEXT_WEIGHTS[fn_var]
        return ModelInfo(model, gpu_w, cpu_w, int(max_pos) if max_pos else DEFAULT_MAX_LEN,
                         True if cfg is None else multimodal, f"qwen3.8-flash-next ({fn_var})", is_gguf=is_gguf, is_bnb=is_bnb)
    if disk_size is not None:
        return ModelInfo(model, disk_size, 0.0, int(max_pos) if max_pos else None, multimodal, "checkpoint size", is_gguf=is_gguf, is_bnb=is_bnb)
    return ModelInfo(model, None, 0.0, int(max_pos) if max_pos else None, multimodal, "unknown", is_gguf=is_gguf, is_bnb=is_bnb)


def read_solokv_header_stdlib(path: Path) -> dict[str, str] | None:
    """Pure-stdlib safetensors header reader (zero torch/safetensors import). Returns metadata if `solokv_v2`."""
    try:
        with open(path, "rb") as fp:
            hdr_len = struct.unpack("<Q", fp.read(8))[0]
            if hdr_len > 100 * 1024 * 1024:
                return None
            meta = (json.loads(fp.read(hdr_len)) or {}).get("__metadata__")
            if isinstance(meta, dict) and meta.get("format") == "solokv_v2":
                return {str(k): str(v) for k, v in meta.items()}
    except Exception:
        return None
    return None


def discover_local_tier_rows(model: str, caches: str | None = None) -> dict[str, int] | None:
    """Reads local `solokv_v2` safetensors headers so `plan_serve` knows the exact tiers present on disk."""
    files: list[Path] = []
    if caches:
        cp = Path(caches).expanduser()
        if cp.is_file():
            files.append(cp)
        elif cp.is_dir():
            files.extend(sorted(cp.glob("*.safetensors")))
            if (cp / "solokv_caches").is_dir():
                files.extend(sorted((cp / "solokv_caches").glob("*.safetensors")))
        else:
            return None  # remote Hub repo id -> assume full 4-tier DEFAULT_TIER_ROWS
    else:
        mp = Path(model).expanduser()
        if mp.is_dir():
            if (mp / "solokv_caches").is_dir():
                files.extend(sorted((mp / "solokv_caches").glob("*.safetensors")))
            files.extend(sorted(mp.glob("solokv_*.safetensors")))
    rows: dict[str, int] = {}
    for fp in files:
        meta = read_solokv_header_stdlib(fp)
        if not meta:
            continue
        tier = meta.get("tier", "").lower() or fp.stem.replace("solokv_", "").lower()
        if tier in DEFAULT_TIER_ROWS:
            rows[tier] = DEFAULT_TIER_ROWS[tier]
    return rows or None


# ------------------------------------------------------------------------------
# Serve planner
# ------------------------------------------------------------------------------

def compute_util(
    free_gib: float,
    total_gib: float,
    real_total_gib: float | None = None,
    vram_cap_gib: float | None = None,
) -> float:
    """Computes vLLM `--gpu-memory-utilization` against `real_total_gib` (real card size).

    When `vram_cap_gib` is set (simulation on a larger GPU), `budget = min(free - 0.3, cap)` and
    `util = floor(budget / real_total, 2)` so vLLM allocates at most `cap` GiB on the real card.
    On a headless GPU (`free / real_total >= 0.98`, uncapped), allows up to `0.99`; otherwise `0.97`.
    """
    denom = float(real_total_gib if real_total_gib is not None else total_gib)
    if denom <= 0:
        return 0.0
    budget = free_gib - UTIL_MARGIN_GIB
    if vram_cap_gib is not None:
        budget = min(budget, float(vram_cap_gib))
        cap = HEADLESS_UTIL_CAP
    else:
        cap = HEADLESS_UTIL_CAP if (free_gib / denom) >= HEADLESS_FREE_RATIO else UTIL_CAP
    return max(0.0, min(cap, math.floor((budget / denom) * 100.0 + 1e-9) / 100.0))


def _kv_pool_gib(budget_gib: float, gpu_weight_gib: float, profile: str) -> float:
    return budget_gib - gpu_weight_gib - ACTIVATION_GIB[profile] - GRAPH_GIB[profile]


def _fits(kv_gib: float, row: int, max_len: int) -> bool:
    return kv_tokens(kv_gib * GiB, row) >= FIT_MARGIN * max_len


def _max_fit_len(kv_gib: float, row: int) -> int:
    return int(kv_tokens(kv_gib * GiB, row) / FIT_MARGIN) // 1024 * 1024


def _refusal(hw: Hardware, info: ModelInfo, need_vram: float, need_ram: float, reason: str, offload_hint: bool) -> InsufficientMemoryError:
    measured = {"gpu_free_gib": hw.gpu_free_gib, "gpu_total_gib": hw.gpu_total_gib, "ram_avail_gib": hw.ram_avail_gib}
    required = {"vram_gib": round(need_vram, 2), "ram_gib": round(need_ram, 2)}
    fmt = lambda v: "n/a" if v is None else f"{v:.2f} GiB"  # noqa: E731
    if hw.unified_memory:
        fix_line = "  Fixes: free shared system memory or use a smaller model. CPU offload uses the same pool."
    elif hw.gpu_total_gib is not None and 23.0 <= hw.gpu_total_gib <= 25.0:
        fix_line = (
            "  Fixes: on a 24 GB GPU with display/driver overhead, pass `--offload` to spill ~1.5-2.5 GiB of weights "
            "to host RAM, free background GPU processes, or use a 32 GB+ GPU for full-VRAM 256K."
        )
    else:
        fix_line = "  Fixes: use a GPU with more free VRAM (32 GB+ or headless 24 GB Linux), a smaller model, or a cloud GPU."
    lines = [
        f"[SoloKV] Cannot serve `{info.model}` on this machine: {reason}",
        f"  VRAM : measured free {fmt(hw.gpu_free_gib)} of {fmt(hw.gpu_total_gib)}, required ~{need_vram:.2f} GiB",
        f"  RAM  : measured available {fmt(hw.ram_avail_gib)}, required ~{need_ram:.2f} GiB",
        f"  Weights ({info.source}): GPU {fmt(info.gpu_weight_gib)}, host RAM {info.cpu_weight_gib:.2f} GiB",
        fix_line,
    ]
    if offload_hint:
        lines.append("  Opt in to slower CPU weight offload with `--offload` (needs enough host RAM).")
    if hw.is_wsl or hw.is_windows:
        lines.append(
            "  WSL2: raise the VM memory in %UserProfile%\\.wslconfig ([wsl2] memory=48GB), then run `wsl --shutdown`."
        )
    return InsufficientMemoryError("\n".join(lines), measured=measured, required=required)


def plan_serve(
    model: str,
    max_len: int | str | None = "auto",
    tier: str | None = None,
    hw: Hardware | None = None,
    solokv_config: Mapping[str, Any] | None = None,
    tier_rows: Mapping[str, int] | None = None,
    allow_offload: bool = False,
    cpu_offload_gib: float | None = None,
    mtp: bool = False,
    tp_size: int = 1,
) -> ServePlan:
    """Chooses `full` -> `lean` -> `eager` -> `offload`, or raises `InsufficientMemoryError`.

    - `max_len="auto"` uses the model maximum (262,144 by default) and shrinks it in `lean` when needed.
    - An explicit `max_len` that does not fit `lean` falls back to `eager` (~25 tok/s).
    - `offload` is only considered when `allow_offload`, an explicit `cpu_offload_gib`, or
      `SOLOKV_AUTO_OFFLOAD=1` is given, and always requires
      `MemAvailable >= cpu_weight + offload + 4 GiB`.
    - When `mtp=True`, accounts for ~2.1 GiB MTP draft weights and automatically disables MTP on
      tight VRAM or PCIe CPU-offload setups rather than crashing with CUDA OOM.
    - When `tp_size > 1`, divides per-rank GPU weight footprint across `tp_size` GPUs.
    """
    hw = hw or probe_hardware()
    info = load_model_info(model, solokv_config)
    if info.is_gguf:
        raise InsufficientMemoryError(
            f"[SoloKV] Detected a GGUF checkpoint (`{model}`).\n"
            "  `solokv serve` launches vLLM >= 0.36 for Hugging Face `.safetensors` checkpoints (BF16, FP8, AWQ, GPTQ, compressed-tensors).\n"
            "  To run GGUF natively with SoloKV single-slot KV caching, use SoloKV's `llama.cpp` runtime (see `integrations/llama.cpp/README.md`):\n"
            f"    llama-server -m {model} [--solokv-caches solokv_int4.gguf] -c 262144 -ngl 99"
        )
    if info.is_bnb:
        raise InsufficientMemoryError(
            f"[SoloKV] Detected a `bitsandbytes` NF4 checkpoint (`{model}`).\n"
            "  vLLM 0.36's Qwen4 FusedMoE backend requires `compressed-tensors`, `AWQ`, `GPTQ`, `FP8`, or `BF16` `.safetensors` checkpoints rather than `bitsandbytes`.\n"
            "  Use an AWQ / compressed-tensors 4-bit checkpoint or `solokv/Qwen4-35B-A3B-SoloKV-INT4` (for offline PyTorch research, `solokv fit` supports bitsandbytes)."
        )
    rows = dict(tier_rows or DEFAULT_TIER_ROWS)
    want_tier = normalize_tier(tier)
    if want_tier is not None and want_tier not in rows:
        raise ValueError(f"Tier {want_tier!r} is not available (have: {sorted(rows)})")
    row = rows[want_tier] if want_tier else min(int(r) for t, r in rows.items() if t != "bf16" or len(rows) == 1)
    forced_len = None if (max_len is None or str(max_len).lower() == "auto") else int(max_len)
    target_len = forced_len or int(min(info.max_position or DEFAULT_MAX_LEN, DEFAULT_MAX_LEN))
    lm_only = ["--language-model-only"] if info.multimodal else []
    tp = max(1, int(tp_size or 1))
    per_gpu_w = (info.gpu_weight_gib / float(tp)) if (info.gpu_weight_gib is not None and tp > 1) else info.gpu_weight_gib
    measured = {
        "gpu_free_gib": hw.gpu_free_gib, "gpu_total_gib": hw.gpu_total_gib, "ram_avail_gib": hw.ram_avail_gib,
        "gpu_weight_gib": per_gpu_w, "cpu_weight_gib": info.cpu_weight_gib, "weights_source": info.source, "tp_size": tp,
    }

    if hw.gpu_free_gib is None or hw.gpu_total_gib is None:
        if hw.unified_memory:
            raise _refusal(hw, info, per_gpu_w or 0.0, info.cpu_weight_gib,
                           "GB10 detected but the CUDA driver memory query failed.", False)
        raise _refusal(hw, info, per_gpu_w or 0.0, info.cpu_weight_gib, "no NVIDIA GPU detected (`nvidia-smi` failed).", False)

    real_total = hw.gpu_real_total_gib or hw.gpu_total_gib
    free = hw.gpu_free_gib
    if hw.unified_memory:
        free = max(0.0, free - info.cpu_weight_gib - RAM_MARGIN_GIB)
    util = compute_util(free, hw.gpu_total_gib, real_total_gib=real_total, vram_cap_gib=hw.vram_cap_gib)
    budget = util * real_total
    if hw.vram_cap_gib is not None:
        budget = min(budget, hw.vram_cap_gib)
    measured.update({"util": util, "budget_gib": round(budget, 2)})

    def _plan(
        profile: str,
        length: int,
        extra: list[str],
        offload: float = 0.0,
        warn: list[str] | None = None,
        mtp_on: bool = False,
    ) -> ServePlan:
        eff_w = (per_gpu_w or 0.0) + (MTP_WEIGHT_GIB if mtp_on else 0.0)
        kv = _kv_pool_gib(budget + offload, eff_w, profile)
        chosen = want_tier or pick_tier(kv * GiB, length, rows)
        args = ["--max-model-len", str(length), "--gpu-memory-utilization", f"{util:.2f}", *extra, *lm_only]
        if offload > 0:
            args += ["--cpu-offload-gb", f"{offload:g}"]
        m = dict(measured, kv_pool_gib=round(kv, 3))
        return ServePlan(profile, util, length, chosen, args, offload, list(warn or []), m, mtp_enabled=mtp_on)

    if hw.unified_memory and util <= 0:
        raise _refusal(hw, info, per_gpu_w or 0.0, info.cpu_weight_gib,
                       "no shared memory budget remains after reservations.", False)
    if hw.shared_headroom_gib is not None and per_gpu_w is None:
        raise _refusal(hw, info, 0.0, info.cpu_weight_gib,
                       "unknown model size under SOLOKV_SHARED_LIMIT_GIB.", False)
    if per_gpu_w is None:
        return _plan("full", target_len, [], warn=[
            f"Unknown weight size for `{model}`: skipping the fit check and letting vLLM profile memory."
        ], mtp_on=bool(mtp))

    ram = hw.ram_avail_gib
    need_ram = info.cpu_weight_gib + RAM_MARGIN_GIB
    if info.cpu_weight_gib > 0 and ram is not None and ram < need_ram:
        need_vram = per_gpu_w + ACTIVATION_GIB["lean"] + GRAPH_GIB["lean"]
        raise _refusal(hw, info, need_vram, need_ram,
                       f"host RAM is too small for the {info.cpu_weight_gib:.2f} GiB of CPU-resident weights.", False)

    def _try_pure_vram(gpu_w: float, mtp_on: bool, extra_warn: list[str] | None = None) -> ServePlan | None:
        w_base = list(extra_warn or [])
        kv_full = _kv_pool_gib(budget, gpu_w, "full")
        if _fits(kv_full, row, target_len):
            return _plan("full", target_len, [], warn=w_base, mtp_on=mtp_on)
        kv_lean = _kv_pool_gib(budget, gpu_w, "lean")
        if _fits(kv_lean, row, target_len):
            return _plan("lean", target_len, list(LEAN_FLAGS), warn=w_base, mtp_on=mtp_on)
        if forced_len is None:
            fit_len = min(target_len, _max_fit_len(kv_lean, row))
            min_len = 65536 if mtp_on else MIN_AUTO_LEN
            if fit_len >= min_len:
                return _plan(
                    "lean", fit_len, list(LEAN_FLAGS),
                    warn=[*w_base, f"max_model_len reduced to {fit_len:,} tokens to keep CUDA graphs on this GPU."],
                    mtp_on=mtp_on,
                )
            if not mtp_on:
                kv_eager = _kv_pool_gib(budget, gpu_w, "eager")
                fit_eager = min(target_len, _max_fit_len(kv_eager, row))
                if fit_eager >= MIN_AUTO_LEN:
                    return _plan(
                        "eager", fit_eager, [*LEAN_FLAGS, "--enforce-eager"],
                        warn=[
                            *w_base,
                            f"max_model_len reduced to {fit_eager:,} tokens without CUDA graphs to fit pure VRAM (~25 tok/s decode at B=1).",
                        ],
                        mtp_on=False,
                    )
        elif not mtp_on:
            kv_eager = _kv_pool_gib(budget, gpu_w, "eager")
            if _fits(kv_eager, row, forced_len):
                return _plan(
                    "eager", forced_len, [*LEAN_FLAGS, "--enforce-eager"],
                    warn=[*w_base, f"{forced_len:,} tokens only fit without CUDA graphs: expect ~25 tok/s decode (B=1)."],
                    mtp_on=False,
                )
        return None

    if mtp:
        sp_mtp = _try_pure_vram(per_gpu_w + MTP_WEIGHT_GIB, mtp_on=True)
        if sp_mtp is not None:
            return sp_mtp
        sp_nomtp = _try_pure_vram(
            per_gpu_w,
            mtp_on=False,
            extra_warn=["Disabled --mtp on this GPU so main weights + KV cache fit in VRAM (~2.1 GiB saved)."],
        )
        if sp_nomtp is not None:
            return sp_nomtp
    else:
        sp_pure = _try_pure_vram(per_gpu_w, mtp_on=False)
        if sp_pure is not None:
            return sp_pure

    offload_len = forced_len or MIN_AUTO_LEN
    kv_min = KV_FACTOR * row * FIT_MARGIN * offload_len / GiB
    if hw.unified_memory:
        raise _refusal(hw, info, per_gpu_w + kv_min, need_ram,
                       "weights and KV cache exceed the unified memory budget.", False)
    offload_ok = allow_offload or cpu_offload_gib is not None or os.environ.get("SOLOKV_AUTO_OFFLOAD") == "1"
    if cpu_offload_gib is not None:
        offload = float(cpu_offload_gib)
    else:
        offload = per_gpu_w - (hw.gpu_free_gib - 1.5 - kv_min) + 0.5
        offload = math.ceil(max(0.5, offload) * 2.0) / 2.0
    need_ram_off = info.cpu_weight_gib + offload + OFFLOAD_RAM_MARGIN_GIB
    need_vram = per_gpu_w + ACTIVATION_GIB["lean"] + GRAPH_GIB["lean"] + kv_min
    if offload_ok:
        if ram is not None and ram < need_ram_off:
            raise _refusal(hw, info, need_vram - offload, need_ram_off,
                           f"CPU offload of {offload:g} GiB needs more host RAM than is available.", False)
        kv_off = _kv_pool_gib(budget + offload, per_gpu_w, "offload")
        if _fits(kv_off, row, offload_len):
            length = offload_len if forced_len else min(target_len, max(MIN_AUTO_LEN, _max_fit_len(kv_off, row)))
            off_warns = [
                f"Offloading {offload:g} GiB of weights to host RAM over PCIe: decode is much slower (pinned memory is off on WSL2)."
            ]
            if mtp:
                off_warns.append(
                    "Disabled --mtp under CPU weight offload (PCIe streaming negates MTP speedup and saves ~2.1 GiB VRAM)."
                )
            return _plan("offload", length, list(LEAN_FLAGS), offload=offload, warn=off_warns, mtp_on=False)
        raise _refusal(hw, info, need_vram - offload, need_ram_off,
                       f"even with {offload:g} GiB CPU offload the KV cache does not fit.", False)

    raise _refusal(hw, info, need_vram, need_ram, "the GPU weights and a minimal KV cache do not fit in free VRAM.",
                   ram is None or ram >= need_ram_off)


def format_vllm_command(model: str, plan_args: list[str], extra: list[str] | None = None) -> list[str]:
    return ["vllm", "serve", model, *plan_args, *(extra or [])]
