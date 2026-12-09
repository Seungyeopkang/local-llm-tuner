"""llama.cpp (`llama-server`) backend for `tune`.

llama-server differs from Ollama in what can go wrong:

* With default settings (`--fit on`, `-ngl auto`, `-c 0`) it sizes the
  context and GPU layers itself to fit free VRAM. It does not cut prompts at
  4096 tokens, but on a small GPU it may quietly move layers to the CPU or
  shrink the context.
* With an explicit `-c` and every layer forced onto the GPU (`--fit off`),
  the NVIDIA driver on Windows can overflow into shared system memory
  instead of failing: the server runs, several times slower, while
  nvidia-smi still shows free VRAM.

So "fits fully on the GPU" is not measured from VRAM readings here. It comes
from llama.cpp's own memory projection, `llama-fit-params`: given a context
size, KV type and a VRAM margin, it prints `-ngl -1` when every layer fits,
or the number of layers that do. It loads no weights, so the whole context
search takes seconds. The model is then loaded once per KV type, at the
largest fitting context, to measure speed and run the quality guard.

The model can be a .gguf file or the name of an installed Ollama model,
whose weights are a GGUF file in Ollama's blob store.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from . import bench, tune

DEFAULT_PORT = 11600
CALIBRATION_TEXT = bench.build_system_prompt(1500, "calibration")


class LlamaCppError(Exception):
    pass


# ---------------------------------------------------------------- Binaries


def find_binaries(bin_dir: Optional[str] = None) -> Tuple[str, str]:
    """Paths of llama-server and llama-fit-params (same directory)."""
    exe = ".exe" if sys.platform == "win32" else ""
    bin_dir = bin_dir or os.environ.get("LLAMA_CPP_BIN")
    if bin_dir:
        server = os.path.join(bin_dir, "llama-server" + exe)
    else:
        server = shutil.which("llama-server") or ""
    if not server or not os.path.isfile(server):
        raise LlamaCppError(
            "llama-server not found. Put llama.cpp's binaries on PATH, set "
            "LLAMA_CPP_BIN, or pass --llama-bin <folder>."
        )
    fit = os.path.join(os.path.dirname(server), "llama-fit-params" + exe)
    if not os.path.isfile(fit):
        raise LlamaCppError(
            "llama-fit-params not found next to %s; it ships with llama.cpp "
            "releases from late 2025 on. Update llama.cpp." % server
        )
    return server, fit


# ------------------------------------------------------------------ Models


def ollama_models_dir() -> str:
    return os.environ.get("OLLAMA_MODELS") or os.path.join(os.path.expanduser("~"), ".ollama", "models")


def ollama_manifest_path(name: str, models_dir: Optional[str] = None) -> str:
    """Manifest file of an Ollama model name such as qwen2.5-coder:7b."""
    base, _, tag = name.partition(":")
    parts = base.split("/")
    if len(parts) == 1:
        parts = ["registry.ollama.ai", "library"] + parts
    elif len(parts) == 2:
        parts = ["registry.ollama.ai"] + parts
    return os.path.join(models_dir or ollama_models_dir(), "manifests", *parts, tag or "latest")


def resolve_model(model: str, models_dir: Optional[str] = None) -> str:
    """A .gguf path as given, or the GGUF blob of an installed Ollama model."""
    if os.path.isfile(model):
        return os.path.abspath(model)
    manifest = ollama_manifest_path(model, models_dir)
    try:
        with open(manifest, encoding="utf-8") as f:
            layers = json.load(f)["layers"]
    except (OSError, ValueError, KeyError):
        raise LlamaCppError(
            "%r is neither a file nor an installed Ollama model (no %s)" % (model, manifest)
        )
    for layer in layers:
        if layer.get("mediaType") == "application/vnd.ollama.image.model":
            blob = os.path.join(models_dir or ollama_models_dir(), "blobs",
                                layer["digest"].replace(":", "-"))
            if os.path.isfile(blob):
                return blob
            raise LlamaCppError("weights of %r missing: %s" % (model, blob))
    raise LlamaCppError("%r has no model weights layer" % model)


_GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_gguf_metadata(path: str, wanted_suffixes=(".context_length", ".block_count")) -> Dict[str, Any]:
    """general.architecture plus keys ending in `wanted_suffixes`.

    Reads only the header; arrays (the tokenizer's vocabulary) are skipped.
    """
    out: Dict[str, Any] = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise LlamaCppError("%s is not a GGUF file" % path)
        (version,) = struct.unpack("<I", f.read(4))
        if version < 2:
            raise LlamaCppError("GGUF version %d is too old" % version)
        _tensors, n_kv = struct.unpack("<QQ", f.read(16))

        def read_str() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def read_value(vtype: int, keep: bool):
            if vtype in _GGUF_SCALARS:
                fmt = "<" + _GGUF_SCALARS[vtype]
                (v,) = struct.unpack(fmt, f.read(struct.calcsize(fmt)))
                return v
            if vtype == 8:
                if keep:
                    return read_str()
                (n,) = struct.unpack("<Q", f.read(8))
                f.seek(n, 1)
                return None
            if vtype == 9:
                (itype,) = struct.unpack("<I", f.read(4))
                (count,) = struct.unpack("<Q", f.read(8))
                if itype in _GGUF_SCALARS:
                    f.seek(count * struct.calcsize("<" + _GGUF_SCALARS[itype]), 1)
                else:
                    for _ in range(count):
                        read_value(itype, False)
                return None
            raise LlamaCppError("unknown GGUF value type %d" % vtype)

        for _ in range(n_kv):
            key = read_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            keep = key == "general.architecture" or key.endswith(tuple(wanted_suffixes))
            value = read_value(vtype, keep)
            if keep:
                out[key] = value
    return out


def model_info(gguf: str) -> Dict[str, Optional[int]]:
    meta = read_gguf_metadata(gguf)
    arch = meta.get("general.architecture", "")
    return {
        "arch": arch,
        "max_ctx": meta.get(arch + ".context_length"),
        "layers": meta.get(arch + ".block_count"),
    }


# ------------------------------------------------------------- Fit search


def kv_args(kv: str) -> List[str]:
    # Quantized KV cache needs flash attention in llama.cpp.
    return ["-fa", "on" if kv != "f16" else "auto", "-ctk", kv, "-ctv", kv]


def parse_fit_output(text: str) -> Optional[int]:
    """Layers on the GPU from llama-fit-params' stdout: -1 means all."""
    m = re.search(r"-ngl\s+(-?\d+)", text)
    return int(m.group(1)) if m else None


def fit_layers(fit_bin: str, gguf: str, ctx: int, kv: str, margin_mib: int) -> Optional[int]:
    proc = subprocess.run(
        [fit_bin, "-m", gguf, "-c", str(ctx), "-fitt", str(margin_mib), "-np", "1"] + kv_args(kv),
        capture_output=True, text=True, timeout=300,
    )
    return parse_fit_output(proc.stdout)


# ------------------------------------------------------------------ Server


class LlamaServer:
    """llama-server on its own port, every layer on the GPU, fixed context."""

    def __init__(self, server_bin: str, gguf: str, ctx: int, kv: str, port: int, log_path: str):
        self.url = "http://127.0.0.1:%d" % port
        self.port = port
        self.log_path = log_path
        self.args = [
            server_bin, "-m", gguf, "-c", str(ctx), "-ngl", "all", "--fit", "off",
            "-np", "1", "--host", "127.0.0.1", "--port", str(port),
        ] + kv_args(kv)
        self._proc: Optional[subprocess.Popen] = None
        self._log = None

    def start(self, timeout: float = 180.0) -> None:
        if tune.port_in_use(self.port):
            raise LlamaCppError("Port %d is already in use; pass --port." % self.port)
        self._log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        kwargs: Dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        self._proc = subprocess.Popen(self.args, stdout=self._log, stderr=subprocess.STDOUT, **kwargs)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise LlamaCppError("llama-server exited; see %s" % self.log_path)
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if json.load(r).get("status") == "ok":
                        return
            except (OSError, ValueError):
                pass
            time.sleep(0.5)
        self.stop()
        raise LlamaCppError("llama-server did not become ready; see %s" % self.log_path)

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/PID", str(self._proc.pid), "/T", "/F"], capture_output=True)
            else:
                self._proc.terminate()
            try:
                self._proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._log:
            self._log.close()
            self._log = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


def complete(url: str, system: str, question: str, max_tokens: int, cache: bool = True) -> Dict[str, Any]:
    body = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}],
        "max_tokens": max_tokens, "temperature": 0, "seed": 42, "cache_prompt": cache,
    }
    return bench._post_json(url + "/v1/chat/completions", body, timeout=1800)


def ask(url: str, model: str, system: str, question: str, ctx: int, num_predict: int) -> str:
    """quality's ask() for llama-server (model and ctx are fixed by the server)."""
    try:
        r = complete(url, system, question, num_predict)
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read().decode("utf-8", "replace")).get("error", "")
        except (ValueError, OSError):
            detail = ""
        return "[server error %d: %s]" % (e.code, detail or e.reason)
    return ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


def calibrate_chars_per_token(url: str) -> float:
    r = bench._post_json(url + "/tokenize", {"content": CALIBRATION_TEXT})
    n = len(r.get("tokens") or [])
    return len(CALIBRATION_TEXT) / n if n else bench.CHARS_PER_TOKEN


def measure_speed(url: str, ctx: int, prefix_tokens: int, warm_runs: int, num_predict: int,
                  cpt: float) -> Dict[str, Any]:
    """Decode speed, and cold/warm time to first token for an agent-like prefix.

    Uses the server's own timings: prompt_ms is the time before the first
    token, cache_n the tokens reused from the prompt cache.
    """
    short = [complete(url, "You are a helpful assistant.", bench.SHORT_PROMPT, num_predict, cache=False)
             for _ in range(2)]
    target = min(prefix_tokens, int(ctx * 0.6))
    system = bench.build_system_prompt(target, "speed-%d" % time.time(), cpt)
    cold = complete(url, system, bench.WARM_QUESTIONS[0], num_predict)
    warm = [complete(url, system, q, num_predict) for q in bench.WARM_QUESTIONS[1:warm_runs + 1]]
    ct = cold.get("timings") or {}
    return {
        "decode_tps": bench._median([(r.get("timings") or {}).get("predicted_per_second") for r in short]),
        "prefix_tokens": (ct.get("prompt_n") or 0) + (ct.get("cache_n") or 0),
        "prefix_truncated": False,
        "cold_ttft_ms": ct.get("prompt_ms"),
        "warm_ttft_ms": bench._median([(r.get("timings") or {}).get("prompt_ms") for r in warm]),
        "warm_cached_tokens": bench._median([(r.get("timings") or {}).get("cache_n") for r in warm]),
    }


# -------------------------------------------------------------------- Tune


def tune_kv(kv: str, server_bin: str, fit_bin: str, gguf: str, layers: Optional[int],
            candidates: List[int], prefix_tokens: int, warm_runs: int, num_predict: int,
            gpu_index: int, margin_mib: int, port: int, log,
            quality_ctx: Optional[int] = None) -> Dict[str, Any]:
    log("== KV cache %s" % kv)
    probes: Dict[int, Dict[str, Any]] = {}

    def fits(ctx: int) -> bool:
        ngl = fit_layers(fit_bin, gguf, ctx, kv, margin_mib)
        full = ngl == -1 or (layers is not None and ngl is not None and ngl >= layers + 1)
        frac = 1.0 if full else (ngl / (layers + 1) if ngl is not None and layers else None)
        probes[ctx] = {"ctx": ctx, "fits": full, "gpu_fraction": frac, "gpu_layers": ngl}
        log("  ctx %6d: %s -> %s" % (
            ctx, "all layers on GPU" if full else "%s layers on GPU" % ngl, "fits" if full else "no"))
        return full

    max_ctx, _ = tune.find_max_fit(candidates, fits)
    fine = tune.refine_candidates(max_ctx, candidates)
    if fine:
        better, _ = tune.find_max_fit(fine, fits)
        if better:
            max_ctx = better
    result: Dict[str, Any] = {
        "kv": kv, "max_ctx": max_ctx, "probes": [probes[c] for c in sorted(probes)],
        "speed": None, "quality": None,
    }
    if quality_ctx is None:
        quality_ctx = min(max_ctx or candidates[0], tune.QUALITY_CTX_CAP)
    if max_ctx is None:
        log("  nothing fits fully on the GPU")
        return result

    log_path = os.path.join(tempfile.gettempdir(), "llm-tuner-llama-%s.log" % kv)
    log("  loading at ctx %d (server log: %s)" % (max_ctx, log_path))
    sampler = bench.VramSampler(gpu_index) if bench.VramSampler.available() else None
    with LlamaServer(server_bin, gguf, max_ctx, kv, port, log_path) as srv:
        cpt = calibrate_chars_per_token(srv.url)
        if sampler:
            sampler.start()
        try:
            mark = sampler.mark() if sampler else 0
            speed = measure_speed(srv.url, max_ctx, prefix_tokens, warm_runs, num_predict, cpt)
            speed["peak_vram_mib"] = sampler.peak_since(mark) if sampler else None
        finally:
            if sampler:
                sampler.stop()
        log("  decode %.1f tok/s, cold TTFT %s ms, warm TTFT %s ms" % (
            speed["decode_tps"] or 0, bench._fmt(speed["cold_ttft_ms"]), bench._fmt(speed["warm_ttft_ms"])))
        result["speed"] = speed
        result["chars_per_token"] = cpt
        result["quality"] = tune._recall_guard(srv.url, "", quality_ctx, cpt, log, ask=ask)
    return result


def command_line(gguf: str, rec: Dict[str, Any]) -> str:
    parts = ["llama-server", "-m", '"%s"' % gguf, "-c", str(rec["num_ctx"]), "-ngl", "all", "-np", "1"]
    parts += kv_args(rec["kv"])
    return " ".join(parts)


def run_tune(model: str, kv_types: List[str], target_ctx: Optional[int] = None,
             prefix_tokens: int = 8192, warm_runs: int = 2, num_predict: int = 64,
             gpu_index: int = 0, margin_mib: int = tune.DEFAULT_MARGIN_MIB,
             port: int = DEFAULT_PORT, try_all: bool = False, bin_dir: Optional[str] = None,
             log=lambda m: None) -> Dict[str, Any]:
    server_bin, fit_bin = find_binaries(bin_dir)
    gguf = resolve_model(model)
    info = model_info(gguf)
    log("Model %s -> %s (%s, %s layers, max context %s)"
        % (model, gguf, info["arch"], info["layers"], info["max_ctx"]))

    # Free VRAM held by Ollama: the fit projection counts what is free now.
    main_url = tune.probe.ollama_base_url()
    if tune.probe._get_json(main_url + "/api/version", timeout=1.0) is not None:
        tune.unload_all(main_url, log)
    idle_used = bench.read_vram_used(gpu_index) if bench.VramSampler.available() else None
    if idle_used is not None:
        log("VRAM already used by other apps: %d MiB" % idle_used)

    model_max = info["max_ctx"]
    candidates = tune.ctx_candidates(model_max)
    target = target_ctx or min(tune.DEFAULT_TARGET_CTX, model_max or tune.DEFAULT_TARGET_CTX)
    ordered = ["f16"] + [kv for kv in tune.KV_TYPES if kv in kv_types and kv != "f16"]
    results: Dict[str, Dict[str, Any]] = {}
    skipped: List[str] = []
    quality_ctx = None
    for kv in ordered:
        if not try_all and any((r.get("max_ctx") or 0) >= target for r in results.values()):
            skipped.append(kv)
            continue
        r = tune_kv(kv, server_bin, fit_bin, gguf, info["layers"], candidates, prefix_tokens,
                    warm_runs, num_predict, gpu_index, margin_mib, port, log, quality_ctx)
        if quality_ctx is None and r.get("quality"):
            quality_ctx = r["quality"].get("ctx")
        results[kv] = r
        time.sleep(2.0)
    tune.judge_quality(results)
    rec = tune.recommend(results, target)
    return {
        "backend": "llama.cpp",
        "model": model,
        "gguf": gguf,
        "model_max_ctx": model_max,
        "target_ctx": target,
        "margin_mib": margin_mib,
        "idle_vram_used_mib": idle_used,
        "skipped_kv": skipped,
        "results": results,
        "recommendation": rec,
        "config": {"command": command_line(gguf, rec)} if rec else None,
    }
