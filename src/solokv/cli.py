"""`solokv` command line: `serve` (transparent vLLM launcher) and `fit` (offline cache extraction).

  solokv serve <model> [--max-len auto|N] [--tier auto|fp8|int4|extreme|bf16] [--caches PATH]
                       [--hub auto|hf|ms] [--mtp] [--offload] [--dry-run] [-- <extra vllm args>]
  solokv fit <model> -o ./solokv_caches [--calibrate] [--export-extreme]

`serve` plans memory (`solokv.plan`), prints the equivalent `vllm serve` command and execs it. SoloKV
itself is activated inside vLLM by the `vllm.general_plugins` entrypoint, so the printed command
works on its own. On Windows, `serve` forwards to `~/.solokv-venv/bin/solokv` inside WSL2.
There is no native fallback: if vLLM is missing, `serve` exits 1 with install guidance.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import shutil
import sys
from pathlib import Path

ORG_MIRRORS = {"solokv": "MyagentGPT"}  # Hugging Face org -> ModelScope org
SHORT_ALIASES = {
    "fp8": "Qwen4-35B-A3B-SoloKV-FP8",
    "int4": "Qwen4-35B-A3B-SoloKV-INT4",
    "bf16": "Qwen4-35B-A3B-SoloKV-BF16",
    "caches": "Qwen4-35B-A3B-SoloKV-Caches",
    "gguf": "Qwen4-35B-A3B-SoloKV-GGUF",
    "flash-next": "Qwen3.8-Flash-Next-SoloKV-FP8",
    "flash-next-fp8": "Qwen3.8-Flash-Next-SoloKV-FP8",
    "flash-next-gguf": "Qwen3.8-Flash-Next-SoloKV-GGUF",
    "flash-next-caches": "Qwen3.8-Flash-Next-SoloKV-Caches",
}
WSL_SOLOKV = ".solokv-venv/bin/solokv"  # relative to the WSL home (`wsl --cd ~`)
WSL_ENV_PASSTHROUGH = (
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT", "MODELSCOPE_API_TOKEN", "SOLOKV_HUB", "SOLOKV_TIER",
    "SOLOKV_CACHES", "SOLOKV_DISABLE", "SOLOKV_VRAM_CAP_GIB", "SOLOKV_RAM_CAP_GIB", "SOLOKV_AUTO_OFFLOAD",
    "VLLM_USE_MODELSCOPE",
)
INSTALL_HINT = (
    "[SoloKV] vLLM is not installed in this environment, and SoloKV has no slow native fallback.\n"
    "  Linux / WSL2 : pip install \"solokv[vllm]\"   (or uv pip install \"solokv[vllm]\")\n"
    "  Windows      : irm https://raw.githubusercontent.com/Alexios-M/SoloKV/main/install.ps1 | iex"
)


# ------------------------------------------------------------------------------
# Model reference resolution
# ------------------------------------------------------------------------------

def windows_to_wsl_path(raw_arg: str) -> str:
    """`E:\\models\\Qwen4` -> `/mnt/e/models/Qwen4`; hub repo ids and POSIX paths pass through."""
    s = raw_arg.strip()
    if len(s) >= 3 and s[1] == ":" and s[2] in ("\\", "/") and s[0].isalpha():
        rest = s[3:].replace("\\", "/")
        return f"/mnt/{s[0].lower()}/{rest}" if rest else f"/mnt/{s[0].lower()}"
    return s


def _maybe_wsl_translate(raw: str) -> str:
    """If running inside WSL2 and passed a Windows drive path (`E:\\...`), translate to `/mnt/e/...`."""
    s = raw.strip()
    if os.name != "nt" and len(s) >= 3 and s[1] == ":" and s[2] in ("\\", "/") and s[0].isalpha():
        if Path(f"/mnt/{s[0].lower()}").is_dir():
            return windows_to_wsl_path(s)
    return s


def _looks_like_path(s: str) -> bool:
    return s.startswith(("/", ".", "~", "\\")) or (len(s) > 1 and s[1] == ":" and s[0].isalpha())


def resolve_hub(raw: str | None = None) -> str:
    h = (raw or os.environ.get("SOLOKV_HUB") or "auto").strip().lower()
    return {"huggingface": "hf", "hf": "hf", "modelscope": "ms", "ms": "ms"}.get(h, "auto")


def resolve_model_ref(raw: str, hub: str | None = "auto") -> tuple[str, str]:
    """Returns `(model, hub)` with hub in {"local", "hf", "ms"}.

    Bare names get the `solokv/` org (`Qwen4-35B-A3B-SoloKV-INT4` -> `solokv/Qwen4-35B-A3B-SoloKV-INT4`),
    short aliases (`int4`, `fp8`, ...) expand to official repos, and orgs are swapped between
    Hugging Face and ModelScope with `ORG_MIRRORS` (`solokv` <-> `MyagentGPT`).
    """
    s = _maybe_wsl_translate(raw)
    p = Path(s).expanduser()
    if p.exists():
        return str(p.resolve()), "local"
    if _looks_like_path(s):
        return s, "local"
    h = resolve_hub(hub)
    if "/" in s:
        org, name = s.split("/", 1)
    else:
        org, name = "solokv", SHORT_ALIASES.get(s.lower(), s)
    ms_orgs = {v.lower(): v for v in ORG_MIRRORS.values()}
    if h == "auto":
        h = "ms" if org.lower() in ms_orgs else "hf"
    if h == "ms":
        org = ORG_MIRRORS.get(org.lower(), org)
    else:
        rev = {v.lower(): k for k, v in ORG_MIRRORS.items()}
        org = rev.get(org.lower(), org)
    return f"{org}/{name}", h


# ------------------------------------------------------------------------------
# Windows -> WSL2 forwarding (no probe: exec straight into the WSL venv)
# ------------------------------------------------------------------------------

def _to_wsl_arg(a: str) -> str:
    if a.startswith("--") and "=" in a:
        k, v = a.split("=", 1)
        return f"{k}={_to_wsl_arg(v)}"
    if a.startswith("-"):
        return a
    if not (len(a) > 1 and a[1] == ":") and (a.startswith((".", "\\")) or "\\" in a) and Path(a).exists():
        a = str(Path(a).resolve())
    return windows_to_wsl_path(a)


def build_wsl_argv(argv: list[str]) -> list[str]:
    """Builds `wsl.exe --cd ~ -e .solokv-venv/bin/solokv <argv>` with Windows paths translated."""
    exe = os.environ.get("SOLOKV_WSL_SOLOKV", WSL_SOLOKV)
    out: list[str] = []
    passthrough = False
    for a in argv:
        if a == "--":
            passthrough = True
            out.append(a)
            continue
        out.append(windows_to_wsl_path(a) if passthrough else _to_wsl_arg(a))
    return ["wsl.exe", "--cd", "~", "-e", exe, *out]


def _wsl_env() -> dict[str, str]:
    env = dict(os.environ)
    share = [f"{k}/u" for k in WSL_ENV_PASSTHROUGH if os.environ.get(k)]
    if share:
        env["WSLENV"] = ":".join([x for x in (os.environ.get("WSLENV"), *share) if x])
    return env


def _forward_to_wsl(argv: list[str]) -> int:
    import subprocess

    if shutil.which("wsl.exe") is None and shutil.which("wsl") is None:
        print("[SoloKV] WSL2 is not installed. Run install.ps1 (it sets up WSL2 + vLLM), then retry.", file=sys.stderr)
        return 1
    cmd = build_wsl_argv(argv)
    print(f"[SoloKV] Windows -> WSL2: {subprocess.list2cmdline(cmd)}", flush=True)
    try:
        rc = subprocess.call(cmd, env=_wsl_env())
    except KeyboardInterrupt:
        return 130
    if rc == 1:
        print("[SoloKV] If WSL reported `execvpe(.solokv-venv/bin/solokv) failed`, run install.ps1 first.", file=sys.stderr)
    return rc


# ------------------------------------------------------------------------------
# serve
# ------------------------------------------------------------------------------

def _vllm_executable() -> str | None:
    if importlib.util.find_spec("vllm") is None:
        return None
    local = Path(sys.executable).with_name("vllm")
    return str(local) if local.exists() else shutil.which("vllm")


def _relocate_root_solokv_files(model_path: str) -> None:
    """Moves any `solokv_v2` safetensors dropped into `<model>/` root into `<model>/solokv_caches/`."""
    from .plan import read_solokv_header_stdlib

    mdir = Path(model_path).expanduser()
    if not mdir.is_dir():
        return
    for fp in sorted(mdir.glob("solokv_*.safetensors")):
        if read_solokv_header_stdlib(fp) is None:
            continue
        dst_dir = mdir / "solokv_caches"
        try:
            dst_dir.mkdir(exist_ok=True)
            shutil.move(str(fp), str(dst_dir / fp.name))
            print(
                f"[SoloKV] note: moved {fp.name} into {dst_dir}/ so vLLM does not treat it as a backbone weight shard "
                "(delete solokv_caches/ anytime to restore vanilla vLLM).",
                flush=True,
            )
        except OSError as exc:
            print(
                f"[SoloKV] warning: found SoloKV file `{fp}` in model root ({exc}); move it into `{dst_dir}/` "
                "or pass `--caches /path/to/file.safetensors` so vLLM does not try to load it as backbone weights.",
                file=sys.stderr,
                flush=True,
            )


def _extract_tp_size(extra: list[str]) -> int:
    for i, a in enumerate(extra):
        if a in ("--tensor-parallel-size", "-tp") and i + 1 < len(extra):
            try:
                return max(1, int(extra[i + 1]))
            except ValueError:
                return 1
        if a.startswith("--tensor-parallel-size=") or a.startswith("-tp="):
            try:
                return max(1, int(a.split("=", 1)[1]))
            except ValueError:
                return 1
    return 1


def _cmd_serve(args: argparse.Namespace, extra: list[str]) -> int:
    from .plan import InsufficientMemoryError, discover_local_tier_rows, format_vllm_command, normalize_tier, plan_serve

    model, hub = resolve_model_ref(args.model, args.hub)
    try:
        tier = normalize_tier(args.tier)
    except ValueError as exc:
        print(f"[SoloKV] {exc}", file=sys.stderr)
        return 2
    env_set: dict[str, str] = {}
    if hub == "ms":
        env_set["VLLM_USE_MODELSCOPE"] = "True"
    if tier:
        env_set["SOLOKV_TIER"] = tier
    if args.caches:
        caches_arg = _maybe_wsl_translate(args.caches)
        cpath = Path(caches_arg).expanduser()
        if cpath.exists():
            env_set["SOLOKV_CACHES"] = str(cpath.resolve())
        elif _looks_like_path(caches_arg):
            env_set["SOLOKV_CACHES"] = caches_arg
        else:
            caches_ref, _ = resolve_model_ref(caches_arg, args.hub)
            env_set["SOLOKV_CACHES"] = caches_ref

    if any(a.startswith("--kv-cache-dtype") for a in extra):
        print(
            "[SoloKV] note: SoloKV manages its own quantized single-slot KV layout; omitting vLLM's --kv-cache-dtype is recommended.",
            flush=True,
        )

    use_mtp = bool(args.mtp)
    if args.no_plan:
        plan_args = [] if args.max_len == "auto" else ["--max-model-len", str(args.max_len)]
    else:
        local_rows = discover_local_tier_rows(model, env_set.get("SOLOKV_CACHES"))
        try:
            sp = plan_serve(
                model,
                max_len=args.max_len,
                tier=tier,
                tier_rows=local_rows,
                allow_offload=args.offload,
                cpu_offload_gib=args.cpu_offload_gb,
                mtp=bool(args.mtp),
                tp_size=_extract_tp_size(extra),
            )
        except InsufficientMemoryError as exc:
            print(str(exc), file=sys.stderr, flush=True)
            return exc.exit_code
        plan_args = sp.vllm_args
        use_mtp = sp.mtp_enabled
        if "SOLOKV_TIER" not in env_set and sp.tier:
            env_set["SOLOKV_TIER"] = sp.tier
        m = sp.measured
        print(
            f"[SoloKV] plan: profile={sp.profile} util={sp.util:.2f} max_len={sp.max_len:,} tier={tier or 'auto'} "
            f"(predicted {sp.tier}) | free VRAM {m.get('gpu_free_gib') or 0:.2f}/{m.get('gpu_total_gib') or 0:.2f} GiB, "
            f"RAM {m.get('ram_avail_gib') or 0:.2f} GiB, weights {m.get('weights_source')}",
            flush=True,
        )
        for w in sp.warnings:
            print(f"[SoloKV] note: {w}", flush=True)

    tail = ["--host", args.host, "--port", str(args.port)]
    if use_mtp:
        tail += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": int(args.mtp_tokens)})]
    cmd = format_vllm_command(model, plan_args + tail, extra)
    prefix = "".join(f"{k}={shlex.quote(v)} " for k, v in env_set.items())
    print(f"[SoloKV] equivalent command:\n  {prefix}{shlex.join(cmd)}", flush=True)
    if args.dry_run:
        return 0
    exe = _vllm_executable()
    if exe is None:
        print(INSTALL_HINT, file=sys.stderr)
        return 1
    _relocate_root_solokv_files(model)
    env = dict(os.environ, **env_set)
    os.execvpe(exe, [exe, *cmd[1:]], env)
    return 0  # unreachable


# ------------------------------------------------------------------------------
# fit
# ------------------------------------------------------------------------------

_FIT_CORPUS = [
    "Modern operating systems coordinate virtual memory paging, copy-on-write fork semantics, and non-blocking epoll "
    "event loops to sustain predictable tail latency under concurrent network workloads.\n",
    "def async_batch_pipeline(items, concurrency=32):\n    results = [process_record(x) for x in items]\n"
    "    return {'count': len(results), 'ok': True}\n",
    "在现代编译器后端设计中，静态单赋值形式通过显式维护变量定义与使用链，使常量传播、死代码消除和寄存器分配能够在统一控制流图上高效完成。\n",
    "Let A be a real symmetric positive-definite matrix. Its Cholesky factorization A = L L^T exists uniquely, "
    "reducing linear system solves to two triangular sweeps.\n",
    "SELECT department, COUNT(*) AS active_users, AVG(latency_ms) FROM service_events "
    "WHERE created_at >= CURRENT_DATE - INTERVAL '7 days' GROUP BY department;\n",
    "在分布式一致性协议中，Raft 通过领导者选举与日志复制保证线性一致性，节点在网络分区恢复后会自动截断未提交的冲突日志。\n",
]


def _cmd_fit(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoTokenizer

    from .backbone import SoloKVBackbone
    from .calibrate import calibrate_solokv_codec
    from .codec import fit_solokv_codec, sanitize_model_id

    model_arg = _maybe_wsl_translate(args.model)
    out_arg = _maybe_wsl_translate(args.output)
    corpus_arg = _maybe_wsl_translate(args.corpus_jsonl) if args.corpus_jsonl else None

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SoloKV fit] Loading frozen backbone {model_arg} on {dev} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_arg, trust_remote_code=True)
    bb = SoloKVBackbone.from_pretrained(model_arg, device=dev, trust_remote_code=True, drop_vision_tower=True)
    bb.model_id = sanitize_model_id(model_arg)

    n_seqs, seq_len = int(args.num_seqs), int(args.seq_len)
    if corpus_arg and Path(corpus_arg).exists():
        rows = [json.loads(ln)["text"] for ln in Path(corpus_arg).read_text(encoding="utf-8").splitlines() if ln.strip()]
        texts = [rows[i % len(rows)] for i in range(n_seqs)]
    else:
        n_c = len(_FIT_CORPUS)
        texts = [
            (f"[Document #{i + 1}]\n" + "".join(_FIT_CORPUS[(i + k) % n_c] for k in range(n_c))) * max(2, seq_len // 256 + 2)
            for i in range(n_seqs)
        ]
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    ids = tok(texts, return_tensors="pt", truncation=True, max_length=seq_len, padding="max_length")["input_ids"][:, :seq_len]
    n_val = max(1, min(4, n_seqs // 5)) if n_seqs >= 4 else 0
    train, val = (ids[:-n_val], ids[-n_val:]) if n_val else (ids, None)

    d_slot = int(args.slot_dim) if args.slot_dim > 0 else bb.default_slot_dim(wide=not args.narrow)
    print(f"[SoloKV fit] {bb.L_fa} layers -> d_slot={d_slot} on {n_seqs}x{seq_len} tokens", flush=True)
    codec = fit_solokv_codec(bb, train, d_slot=d_slot, tier="bf16")
    if args.calibrate:
        codec, info = calibrate_solokv_codec(bb, codec, train_seqs=train, val_seqs=val, total_tokens=args.cal_tokens, mode=args.cal_mode)
        print(f"[SoloKV fit] calibration: {info}", flush=True)
    narrow = None
    if args.export_extreme and d_slot > bb.default_slot_dim(wide=False):
        narrow = fit_solokv_codec(bb, train, d_slot=bb.default_slot_dim(wide=False), tier="bf16")
        if args.calibrate:
            narrow, _ = calibrate_solokv_codec(bb, narrow, train_seqs=train, val_seqs=val, total_tokens=args.cal_tokens, mode=args.cal_mode)
    manifest = codec.export_three_tiers(out_arg, bb, train, narrow_codec=narrow)
    snippet = {"solokv_config": {"default_tier": manifest.get("default_tier", "fp8")}}
    print(f"\n[SoloKV fit] Exported tiers to {out_arg}:\n{json.dumps(manifest['tiers'], indent=2, ensure_ascii=False)}")
    print(
        f"[SoloKV fit] Copy {out_arg} to <model>/solokv_caches/ and add to the model's config.json "
        f"(measure gpu_weight_gib / cpu_weight_gib once for the planner):\n{json.dumps(snippet, indent=2)}"
    )
    return 0


# ------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------

def _max_len(v: str) -> str | int:
    if v.strip().lower() == "auto":
        return "auto"
    try:
        return int(v.replace("_", "").replace(",", "").lower().replace("k", "")) * (1024 if v.lower().endswith("k") else 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--max-len must be 'auto' or an integer, got {v!r}") from exc


def _default_host() -> str:
    return "0.0.0.0" if (os.environ.get("SOLOKV_IN_DOCKER") == "1" or Path("/.dockerenv").exists()) else "127.0.0.1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="solokv", description="SoloKV: cross-layer shared KV caching library and inference runtime.")
    sub = parser.add_subparsers(dest="cmd")

    s = sub.add_parser("serve", help="Plan memory, print the equivalent `vllm serve` command and run it")
    s.add_argument("model", help="Hub repo id, bare SoloKV name (adds `solokv/`) or local path")
    s.add_argument("--max-len", type=_max_len, default="auto", help="auto (default) or a token count, e.g. 131072 or 128k")
    s.add_argument("--tier", default="auto", help="auto (default), fp8/10x, int4/20x, extreme/40x, bf16/5x")
    s.add_argument("--caches", default=None, help="Directory, file or repo id of solokv_*.safetensors (non-native models)")
    s.add_argument("--hub", default="auto", choices=["auto", "hf", "ms", "huggingface", "modelscope"])
    s.add_argument("--mtp", action="store_true", help="Enable native MTP speculative decoding")
    s.add_argument("--mtp-tokens", type=int, default=2)
    s.add_argument("--offload", action="store_true", help="Allow CPU weight offload when VRAM is short (slow; RAM-guarded)")
    s.add_argument("--cpu-offload-gb", type=float, default=None, help="Explicit CPU offload size in GiB (RAM-guarded)")
    s.add_argument("--host", default=_default_host(), help="Bind address (127.0.0.1; 0.0.0.0 inside Docker)")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--dry-run", action="store_true", help="Only print the plan and the vllm command (doctor mode)")
    s.add_argument("--no-plan", action="store_true", help="Skip the memory preflight")

    f = sub.add_parser("fit", help="Extract SoloKV cache tiers (.safetensors + manifest) for a model")
    f.add_argument("model")
    f.add_argument("-o", "--output", default="./solokv_caches")
    f.add_argument("--slot-dim", type=int, default=0)
    f.add_argument("--narrow", action="store_true")
    f.add_argument("--export-extreme", action="store_true")
    f.add_argument("--calibrate", action="store_true")
    f.add_argument("--cal-tokens", type=int, default=262_144)
    f.add_argument("--cal-mode", default="auto", choices=["auto", "e2e_kl", "layerwise"])
    f.add_argument("--corpus-jsonl", default=None)
    f.add_argument("--num-seqs", type=int, default=32)
    f.add_argument("--seq-len", type=int, default=2048)

    g = sub.add_parser("export-gguf", help="Convert solokv_*.safetensors projection files into .gguf sidecars")
    g.add_argument("src", help="Path to a solokv_*.safetensors file or directory containing tier files")
    g.add_argument("-o", "--output", default=None, help="Output file or directory (defaults beside src)")
    g.add_argument("--dtype", default="f16", choices=["f16", "f32"], help="Projection tensor dtype (default: f16)")

    eg = sub.add_parser("embed-gguf", help="Streaming-embed SoloKV projections directly into an official native .gguf model")
    eg.add_argument("base_gguf", help="Base model .gguf file")
    eg.add_argument("solokv_tier", help="SoloKV .safetensors or .gguf projection tier file")
    eg.add_argument("-o", "--output", required=True, help="Output all-in-one .gguf path")
    eg.add_argument("--dtype", default="f16", choices=["f16", "f32"], help="Projection tensor dtype (default: f16)")
    return parser


def _cmd_export_gguf(args: argparse.Namespace) -> int:
    from .gguf_export import export_caches_to_gguf

    outs = export_caches_to_gguf(args.src, args.output, dtype=args.dtype)
    for out_p in outs:
        mb = out_p.stat().st_size / (1024 * 1024)
        print(f"[SoloKV export-gguf] Wrote {out_p} ({mb:.2f} MB)", flush=True)
    return 0


def _cmd_embed_gguf(args: argparse.Namespace) -> int:
    from .gguf_export import embed_solokv_into_gguf

    out_p = embed_solokv_into_gguf(args.base_gguf, args.solokv_tier, args.output, dtype=args.dtype)
    mb = out_p.stat().st_size / (1024 * 1024)
    print(f"[SoloKV embed-gguf] Wrote {out_p} ({mb:.2f} MB)", flush=True)
    return 0


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["serve"], ["fit"]) and os.name == "nt" and os.environ.get("SOLOKV_NO_WSL") != "1" and not ({"-h", "--help"} & set(argv)):
        raise SystemExit(_forward_to_wsl(argv))
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "serve":
        raise SystemExit(_cmd_serve(args, extra))
    if args.cmd == "fit":
        raise SystemExit(_cmd_fit(args))
    if args.cmd == "export-gguf":
        raise SystemExit(_cmd_export_gguf(args))
    if args.cmd == "embed-gguf":
        raise SystemExit(_cmd_embed_gguf(args))
    parser.print_help()


if __name__ == "__main__":
    main()
