"""Find the largest context that stays fully on the GPU, per KV cache type.

For each KV cache type (f16, q8_0, q4_0) the tuner starts its own
`ollama serve` on a spare port with that setting, so the user's running
server and its configuration are left alone. It then:

  1. binary-searches a ladder of context sizes for the largest one where the
     model loads 100% into VRAM (Ollama's /api/ps) with a VRAM safety margin;
  2. at that size, measures decode speed and cold/warm prefix TTFT;
  3. recommends the highest-precision KV type that reaches the target
     context, or the one that gets closest, with ready-to-paste settings.

Residency comes from Ollama itself, so the search works on any GPU vendor.
Peak/free VRAM numbers need nvidia-smi and are omitted elsewhere.
"""

from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import bench, probe

KV_TYPES = ["f16", "q8_0", "q4_0"]
CTX_LADDER = [4096, 8192, 16384, 24576, 32768, 49152, 65536, 98304, 131072]
DEFAULT_TARGET_CTX = 65536  # Ollama's own advice for coding agents
DEFAULT_PORT = 11500
DEFAULT_MARGIN_MIB = 300
REFINE_STEP = 4096
FULL_GPU = 0.999
# Desktop compositors use ~0.5-1.5 GiB; much more means another app is busy.
IDLE_WARN_MIB = 2048

# Recall guard: qwen2.5-coder:7b with q4_0 KV returned garbage (0/10 planted
# facts, f16 10/10) at both 8K and 32K, so a KV type is never recommended
# without this check.
QUALITY_NEEDLES = 5
QUALITY_CTX_CAP = 16384
QUALITY_MAX_DROP = 0.2
QUALITY_MIN_REF = 0.6
# Basic questions: qwen2.5-coder:7b with q4_0 answered "2+2" with "Two
# thousand two two." One extra miss is allowed as noise.
BASICS_MAX_DROP = 1
BASICS_MIN_REF = 4
AGREEMENT_OK = 0.9
# Coding tasks run against test cases, written with the long context loaded.
CODE_MAX_DROP = 1
CODE_MIN_REF = 2


class TuneError(RuntimeError):
    pass


# ---------------------------------------------------------- Pure helpers


def parse_model_max_context(show: Dict[str, Any]) -> Optional[int]:
    """Read `<arch>.context_length` from an /api/show response."""
    info = show.get("model_info") or {}
    for key, value in info.items():
        if key.endswith(".context_length") and isinstance(value, int):
            return value
    return None


def ctx_candidates(model_max: Optional[int], ladder: List[int] = CTX_LADDER) -> List[int]:
    """Ladder sizes up to the model's trained context, plus that context
    itself when it falls between rungs. Capped at the top of the ladder."""
    if not model_max:
        return list(ladder)
    out = [c for c in ladder if c <= model_max]
    if model_max <= ladder[-1] and model_max not in out:
        out.append(model_max)
    return out


def refine_candidates(best: Optional[int], candidates: List[int], step: int = REFINE_STEP) -> List[int]:
    """Sizes between the best ladder rung that fit and the next one that did
    not, every `step` tokens (24K fits, 32K not -> try 28K)."""
    if best is None or best not in candidates:
        return []
    i = candidates.index(best)
    if i + 1 >= len(candidates):
        return []
    return list(range(best + step, candidates[i + 1], step))


def find_max_fit(
    candidates: List[int], fits: Callable[[int], bool]
) -> Tuple[Optional[int], Dict[int, bool]]:
    """Largest candidate for which fits() is true, assuming fits is monotone
    (if a context fits, every smaller one does too). Returns (best, tried)."""
    tried: Dict[int, bool] = {}
    lo, hi = 0, len(candidates) - 1
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        ctx = candidates[mid]
        ok = fits(ctx)
        tried[ctx] = ok
        if ok:
            best = ctx
            lo = mid + 1
        else:
            hi = mid - 1
    return best, tried


def recommend(
    results: Dict[str, Dict[str, Any]], target_ctx: int
) -> Optional[Dict[str, Any]]:
    """Pick the highest-precision KV type whose max on-GPU context reaches the
    target; otherwise the one that gets the most context (ties go to higher
    precision)."""
    # A quantized KV type only counts once its answers were shown to hold up:
    # broken (False) is never used, and neither is unknown (None).
    tested = [
        kv for kv in KV_TYPES
        if kv in results and results[kv].get("max_ctx")
        and (kv == "f16" or results[kv].get("quality_ok") is True)
    ]
    if not tested:
        return None
    for kv in tested:
        if results[kv]["max_ctx"] >= target_ctx:
            return {"kv": kv, "num_ctx": target_ctx, "reaches_target": True}
    best = max(tested, key=lambda kv: (results[kv]["max_ctx"], -KV_TYPES.index(kv)))
    return {"kv": best, "num_ctx": results[best]["max_ctx"], "reaches_target": False}


def best_partial(results: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Highest GPU share seen in any probe, for models that never fit fully.

    Only KV types whose answers passed the recall guard count: when nothing
    fits, the quantized types usually never got checked.
    """
    best = None
    for kv, r in results.items():
        if r.get("quality_ok") is not True:
            continue
        for p in r.get("probes") or []:
            frac = p.get("gpu_fraction")
            if frac is not None and (best is None or frac > best["gpu_fraction"]):
                best = {"kv": kv, "ctx": p["ctx"], "gpu_fraction": frac}
    return best


def server_env(kv: str) -> Dict[str, str]:
    """Server settings for a KV type. Quantized KV needs flash attention."""
    env = {"OLLAMA_KV_CACHE_TYPE": kv, "OLLAMA_NUM_PARALLEL": "1"}
    if kv != "f16":
        env["OLLAMA_FLASH_ATTENTION"] = "1"
    return env


def config_snippets(rec: Dict[str, Any], platform_name: str) -> Dict[str, str]:
    env = {"OLLAMA_CONTEXT_LENGTH": str(rec["num_ctx"])}
    env.update(server_env(rec["kv"]))
    if rec["kv"] == "f16":
        env.pop("OLLAMA_KV_CACHE_TYPE")  # f16 is the default
    if platform_name == "Windows":
        shell = "\n".join("setx %s %s" % kv for kv in env.items())
        shell += "\n# then quit Ollama from the tray and start it again"
    else:
        shell = "\n".join("export %s=%s" % kv for kv in env.items())
        shell += "\nollama serve\n# systemd: add Environment=\"KEY=VALUE\" lines via `systemctl edit ollama`"
    modelfile = "FROM <model>\nPARAMETER num_ctx %d" % rec["num_ctx"]
    return {"env": env, "shell": shell, "modelfile": modelfile}


# ------------------------------------------------------------ Temp server


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


class TempServer:
    """`ollama serve` on its own port with given env; killed with its runners."""

    def __init__(self, port: int, extra_env: Dict[str, str], log_path: str):
        self.port = port
        self.url = "http://127.0.0.1:%d" % port
        self.extra_env = extra_env
        self.log_path = log_path
        self._proc: Optional[subprocess.Popen] = None
        self._log = None

    def start(self, timeout: float = 30.0) -> None:
        if port_in_use(self.port):
            raise TuneError(
                "Port %d is already in use by another program; pass --port." % self.port
            )
        exe = shutil.which("ollama")
        if not exe:
            raise TuneError("ollama not found on PATH")
        env = dict(os.environ)
        for k in ("OLLAMA_FLASH_ATTENTION", "OLLAMA_KV_CACHE_TYPE", "OLLAMA_CONTEXT_LENGTH"):
            env.pop(k, None)
        env.update(self.extra_env)
        env["OLLAMA_HOST"] = "127.0.0.1:%d" % self.port
        env["OLLAMA_MAX_LOADED_MODELS"] = "1"
        self._log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        kwargs: Dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        self._proc = subprocess.Popen(
            [exe, "serve"], env=env, stdout=self._log, stderr=subprocess.STDOUT, **kwargs
        )
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise TuneError("ollama serve exited; see %s" % self.log_path)
            if probe._get_json(self.url + "/api/version", timeout=1.0) is not None:
                return
            time.sleep(0.3)
        self.stop()
        raise TuneError("ollama serve did not start; see %s" % self.log_path)

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/PID", str(self._proc.pid), "/T", "/F"],
                    capture_output=True,
                )
            else:
                import signal
                try:
                    os.killpg(self._proc.pid, signal.SIGTERM)
                except OSError:
                    pass
            try:
                self._proc.wait(timeout=10)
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


# ----------------------------------------------------------- Measurements


def read_vram_free(gpu_index: int) -> Optional[int]:
    out = probe._run(
        [
            "nvidia-smi",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
            "-i", str(gpu_index),
        ]
    )
    try:
        return int(out.strip()) if out else None
    except ValueError:
        return None


def try_ctx(url: str, model: str, ctx: int, gpu_index: int, margin_mib: int) -> Dict[str, Any]:
    """Load the model at `ctx` and report whether it sits fully in VRAM."""
    error = None
    try:
        bench.chat(url, model, [{"role": "user", "content": "Hi"}], ctx, 1)
    except (bench.BenchError, urllib.error.URLError, OSError) as e:
        error = str(e)
    res = bench.residency(url, model) if error is None else None
    free = read_vram_free(gpu_index) if bench.VramSampler.available() else None
    frac = res.get("gpu_fraction") if res else None
    loaded_ctx = res.get("context_length") if res else None
    fits = (
        error is None
        and frac is not None and frac >= FULL_GPU
        and (loaded_ctx is None or loaded_ctx >= ctx)
        and (free is None or free >= margin_mib)
    )
    return {
        "ctx": ctx,
        "fits": fits,
        "gpu_fraction": frac,
        "loaded_ctx": loaded_ctx,
        "vram_free_mib": free,
        "error": error,
    }


def tune_kv(
    kv: str,
    model: str,
    candidates: List[int],
    cpt: Optional[float],
    prefix_tokens: int,
    warm_runs: int,
    num_predict: int,
    gpu_index: int,
    margin_mib: int,
    port: int,
    log,
    quality_ctx: Optional[int] = None,
) -> Dict[str, Any]:
    """Search, speed check and recall guard for one KV type.

    quality_ctx: context for the recall guard. None for the f16 reference
    run, which then picks it from its own result; later KV types reuse it so
    every type answers the same questions over the same context.
    """
    log_path = os.path.join(tempfile.gettempdir(), "llm-tuner-serve-%s.log" % kv)
    log("== KV cache %s (server log: %s)" % (kv, log_path))
    with TempServer(port, server_env(kv), log_path) as srv:
        if cpt is None:
            cpt, _ = bench.calibrate_chars_per_token(srv.url, model)
            log("Calibrated %.2f chars/token" % cpt)

        probes: Dict[int, Dict[str, Any]] = {}

        def fits(ctx: int) -> bool:
            r = try_ctx(srv.url, model, ctx, gpu_index, margin_mib)
            probes[ctx] = r
            pct = "-" if r["gpu_fraction"] is None else "%d%%" % (r["gpu_fraction"] * 100)
            log(
                "  ctx %6d: GPU %s, free %s MiB%s -> %s"
                % (ctx, pct, r["vram_free_mib"] if r["vram_free_mib"] is not None else "-",
                   ", error" if r["error"] else "", "fits" if r["fits"] else "no")
            )
            return r["fits"]

        max_ctx, _ = find_max_fit(candidates, fits)
        fine = refine_candidates(max_ctx, candidates)
        if fine:
            better, _ = find_max_fit(fine, fits)
            if better:
                max_ctx = better
        result: Dict[str, Any] = {
            "kv": kv,
            "max_ctx": max_ctx,
            "probes": [probes[c] for c in sorted(probes)],
            "speed": None,
            "quality": None,
            "chars_per_token": cpt,
        }
        if quality_ctx is None:
            quality_ctx = min(max_ctx or candidates[0], QUALITY_CTX_CAP)
        if max_ctx is None:
            log("  nothing fits fully on the GPU")
            if kv == "f16":
                result["quality"] = _recall_guard(srv.url, model, quality_ctx, cpt, log)
            return result

        sampler = bench.VramSampler(gpu_index) if bench.VramSampler.available() else None
        if sampler:
            sampler.start()
        try:
            mark = sampler.mark() if sampler else 0
            bench.chat(srv.url, model, [{"role": "user", "content": "Hi"}], max_ctx, 1)
            short = [
                bench.chat(srv.url, model, [{"role": "user", "content": bench.SHORT_PROMPT}],
                           max_ctx, num_predict)
                for _ in range(2)
            ]
            target = min(prefix_tokens, int(max_ctx * 0.6))
            prefix = bench.measure_prefix(
                srv.url, model, max_ctx, target, warm_runs, num_predict, cpt, log
            )
            peak = sampler.peak_since(mark) if sampler else None
        finally:
            if sampler:
                sampler.stop()

        result["speed"] = {
            "decode_tps": bench._median([r["server_decode_tps"] for r in short]),
            "prefix_tokens": prefix["prompt_tokens"],
            "prefix_truncated": prefix["truncated"],
            "cold_ttft_ms": prefix["summary"]["cold_ttft_ms"],
            "warm_ttft_ms": prefix["summary"]["warm_ttft_ms"],
            "peak_vram_mib": peak,
        }
        result["quality"] = _recall_guard(srv.url, model, quality_ctx, cpt, log)
        return result


def _recall_guard(url: str, model: str, ctx: int, cpt: float, log, ask=None) -> Dict[str, Any]:
    try:
        return _run_guard(url, model, ctx, cpt, log, ask)
    except (bench.BenchError, urllib.error.URLError, OSError, ValueError) as e:
        # No verdict rather than a crashed tune: the KV type stays unverified
        # and is not recommended.
        log("  quality guard at ctx %d failed: %s" % (ctx, e))
        return {"ctx": ctx, "error": str(e)}


def _run_guard(url: str, model: str, ctx: int, cpt: float, log, ask=None) -> Dict[str, Any]:
    from . import quality  # quality imports this module

    q = quality.needle_recall(url, model, ctx, cpt, n=QUALITY_NEEDLES, ask=ask)
    b = quality.basics_check(url, model, ctx, ask=ask)
    q["basics_hits"] = b["hits"]
    q["basics_n"] = b["n"]
    q["basics_answers"] = b["answers"]
    # Same long context as the recall check, so the prefix cache is reused.
    system = quality.build_haystack(
        int(ctx * quality.FILL_RATIO), quality.make_needles(QUALITY_NEEDLES), cpt
    )
    c = quality.code_check(url, model, system, ctx, ask=ask)
    q["code_solved"] = c["solved"]
    q["code_n"] = c["n"]
    q["code_tasks"] = c["tasks"]
    log("  quality guard at ctx %d: %d/%d planted facts, %d/%d basic questions, "
        "%d/%d coding tasks" % (ctx, q["hits"], q["n"], b["hits"], b["n"],
                                c["solved"], c["n"]))
    return q


def judge_quality(results: Dict[str, Dict[str, Any]]) -> None:
    """Mark each KV type's quality_ok against the f16 reference, in place.

    Two checks, each used only when f16 itself does well enough on it:
      * planted-fact recall within QUALITY_MAX_DROP of f16;
      * basic questions within BASICS_MAX_DROP answers of f16;
      * coding tasks within CODE_MAX_DROP solved tasks of f16.
    False if either check says the KV type is clearly worse (unsafe for this
    model), True if at least one check passed and none failed, None if
    neither could judge.
    """
    ref = (results.get("f16") or {}).get("quality") or {}
    for kv, r in results.items():
        if kv == "f16":
            r["quality_ok"] = True
            continue
        r["quality_ok"] = quality_verdict(ref, r.get("quality") or {})


def basics_agreement(ref: Dict[str, Any], q: Dict[str, Any]) -> Optional[float]:
    """Mean word similarity of the basic-question answers to f16's."""
    from . import quality  # quality imports this module

    a = [x["answer"] for x in ref.get("basics_answers") or []]
    b = [x["answer"] for x in q.get("basics_answers") or []]
    if not a or len(a) != len(b):
        return None
    return sum(quality.similarity(x, y) for x, y in zip(a, b)) / len(a)


def quality_verdict(ref: Dict[str, Any], q: Dict[str, Any]) -> Optional[bool]:
    """False: clearly worse than f16. True: shown to be as good. None: unknown.

    Correctness checks decide when f16 does well on them. Otherwise answers
    that match f16's almost word for word show the KV type changed nothing
    (llama3-ko: identical answers with q4_0). Disagreement alone does not
    mark a type broken, since answers also drift a little without any change.
    """
    verdicts = []
    if (ref.get("recall") is not None and ref["recall"] >= QUALITY_MIN_REF
            and q.get("recall") is not None):
        verdicts.append(q["recall"] >= ref["recall"] - QUALITY_MAX_DROP)
    if (ref.get("basics_hits") is not None and ref["basics_hits"] >= BASICS_MIN_REF
            and q.get("basics_hits") is not None):
        verdicts.append(q["basics_hits"] >= ref["basics_hits"] - BASICS_MAX_DROP)
    if (ref.get("code_solved") is not None and ref["code_solved"] >= CODE_MIN_REF
            and q.get("code_solved") is not None):
        verdicts.append(q["code_solved"] >= ref["code_solved"] - CODE_MAX_DROP)
    if False in verdicts:
        return False
    if verdicts:
        return True
    agree = basics_agreement(ref, q)
    if agree is not None and agree >= AGREEMENT_OK:
        return True
    return None


def unload_all(base_url: str, log) -> None:
    """Free VRAM held by the user's own server so the search sees it all."""
    ps = probe._get_json(base_url + "/api/ps")
    for m in (ps or {}).get("models") or []:
        name = m.get("name")
        log("Unloading %s from %s to free VRAM" % (name, base_url))
        try:
            bench.unload_model(base_url, name)
            bench.wait_unloaded(base_url, name)
        except (urllib.error.URLError, OSError):
            pass


def run_tune(
    model: str,
    kv_types: List[str] = KV_TYPES,
    target_ctx: Optional[int] = None,
    prefix_tokens: int = 8192,
    warm_runs: int = 2,
    num_predict: int = 64,
    gpu_index: int = 0,
    margin_mib: int = DEFAULT_MARGIN_MIB,
    port: int = DEFAULT_PORT,
    try_all: bool = False,
    log=print,
) -> Dict[str, Any]:
    for kv in kv_types:
        if kv not in KV_TYPES:
            raise TuneError("Unknown KV type %r; use %s" % (kv, ",".join(KV_TYPES)))

    main_url = probe.ollama_base_url()
    if probe._get_json(main_url + "/api/version") is not None:
        if not bench.model_installed(model, bench.list_models(main_url)):
            raise TuneError("Model %r is not installed. Run: ollama pull %s" % (model, model))
        unload_all(main_url, log)
        show = None
        try:
            show = bench._post_json(main_url + "/api/show", {"model": model})
        except (urllib.error.URLError, OSError):
            pass
        model_max = parse_model_max_context(show or {})
    else:
        model_max = None

    idle_used = bench.read_vram_used(gpu_index) if bench.VramSampler.available() else None
    if idle_used is not None:
        log("VRAM already used by other apps: %d MiB" % idle_used)

    candidates = ctx_candidates(model_max)
    target = target_ctx or min(DEFAULT_TARGET_CTX, model_max or DEFAULT_TARGET_CTX)
    log("Model %s, max context %s, target %d, candidates %s"
        % (model, model_max or "?", target, candidates))

    # Highest precision first, so the search can stop at the first KV type
    # that reaches the target: lower precision would only cost quality.
    # f16 always runs first: it is the reference for the recall guard.
    ordered = ["f16"] + [kv for kv in KV_TYPES if kv in kv_types and kv != "f16"]
    results: Dict[str, Dict[str, Any]] = {}
    skipped: List[str] = []
    cpt = None
    quality_ctx = None
    for kv in ordered:
        reached = [k for k, r in results.items() if (r.get("max_ctx") or 0) >= target]
        if reached and not try_all:
            skipped.append(kv)
            continue
        r = tune_kv(kv, model, candidates, cpt, prefix_tokens, warm_runs,
                    num_predict, gpu_index, margin_mib, port, log, quality_ctx)
        cpt = r.get("chars_per_token", cpt)
        if quality_ctx is None and r.get("quality"):
            quality_ctx = r["quality"]["ctx"]
        results[kv] = r
        time.sleep(2.0)  # let the driver release the old runner's VRAM
    judge_quality(results)
    if skipped:
        log("Skipped %s: a higher-precision KV type already reaches the target "
            "(use --all to compare them anyway)" % ",".join(skipped))

    rec = recommend(results, target)
    snippets = config_snippets(rec, platform.system()) if rec else None
    return {
        "model": model,
        "model_max_ctx": model_max,
        "target_ctx": target,
        "margin_mib": margin_mib,
        "idle_vram_used_mib": idle_used,
        "skipped_kv": skipped,
        "results": results,
        "recommendation": rec,
        "config": snippets,
    }


# ----------------------------------------------------------------- Output


def format_text(t: Dict[str, Any]) -> str:
    f = bench._fmt
    lines = [
        "Model %s  (model max ctx %s, target %d, VRAM margin %d MiB)"
        % (t["model"], t["model_max_ctx"] or "?", t["target_ctx"], t["margin_mib"]),
    ]
    idle = t.get("idle_vram_used_mib")
    if idle is not None:
        lines.append(
            "Other apps were using %d MiB of VRAM during the run. Results hold for "
            "that load; closing apps (games, browsers) frees room for more context." % idle
        )
        if idle >= IDLE_WARN_MIB:
            lines.append(
                "WARN: that is a lot. Re-run with those apps closed if you normally "
                "use Ollama without them."
            )
    lines += [
        "",
        "| KV cache | Max ctx 100% on GPU | Peak VRAM MiB | Decode tok/s | Prefix tokens | Cold TTFT ms | Warm TTFT ms | Quality check |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for kv in KV_TYPES:
        r = t["results"].get(kv)
        if not r:
            continue
        s = r.get("speed") or {}
        q = r.get("quality") or {}
        verdict = {True: "ok", False: "BROKEN", None: "no verdict"}[r.get("quality_ok")]
        recall = (
            "facts %d/%d, basics %s/%s, code %s/%s: %s"
            % (q["hits"], q["n"], q.get("basics_hits", "-"), q.get("basics_n", "-"),
               q.get("code_solved", "-"), q.get("code_n", "-"), verdict)
            if q.get("n") else ("check failed: no verdict" if q.get("error") else "-")
        )
        lines.append(
            "| %s | %s | %s | %s | %s%s | %s | %s | %s |"
            % (kv, f(r["max_ctx"]) if r["max_ctx"] else "none",
               f(s.get("peak_vram_mib")), f(s.get("decode_tps"), "%.1f"),
               f(s.get("prefix_tokens")), " TRUNCATED" if s.get("prefix_truncated") else "",
               f(s.get("cold_ttft_ms")), f(s.get("warm_ttft_ms")), recall)
        )
    if t.get("skipped_kv"):
        lines.append(
            "Not tested: %s (a higher-precision KV type already reaches the target; "
            "--all compares them)." % ", ".join(t["skipped_kv"])
        )
    broken = [kv for kv, r in t["results"].items() if r.get("quality_ok") is False]
    if broken:
        lines.append(
            "BROKEN: with KV %s this model answered clearly worse than with f16 "
            "(lost planted facts, missed basic questions or broke code); it is never "
            "recommended." % ", ".join(broken)
        )
    ref = (t["results"].get("f16") or {}).get("quality") or {}
    if ref.get("basics_hits") is not None and ref["basics_hits"] < BASICS_MIN_REF:
        sample = (ref.get("basics_answers") or [{}])[0]
        lines.append(
            "WARN: even with f16 this model answered only %d/%d basic questions "
            "(asked %r, got %r). The model or its chat template looks broken; "
            "fix that before tuning it for agent work."
            % (ref["basics_hits"], ref["basics_n"],
               sample.get("question", "")[:40], sample.get("answer", "")[:60])
        )
    unjudged = [
        kv for kv, r in t["results"].items()
        if kv != "f16" and r.get("quality") and r.get("quality_ok") is None
    ]
    if unjudged:
        lines.append(
            "Unverified: %s changed this model's answers but there was no "
            "reliable way to tell whether for the worse, so it is not "
            "recommended. Compare answers yourself (`llm-tuner quality`)."
            % ", ".join(unjudged)
        )
    rec = t["recommendation"]
    lines.append("")
    if not rec:
        best = best_partial(t["results"])
        if best:
            lines.append(
                "No KV type keeps this model fully on the GPU. Best seen: %d%% on GPU "
                "with KV %s at ctx %d; the rest runs on the CPU, so expect far lower "
                "speed. A smaller model or weight quantization fits better."
                % (best["gpu_fraction"] * 100, best["kv"], best["ctx"])
            )
        else:
            lines.append("No KV type keeps this model fully on the GPU. Try a smaller model.")
        return "\n".join(lines)
    if rec["reaches_target"]:
        lines.append(
            "Recommendation: KV %s with num_ctx %d (target reached, model fully on GPU)."
            % (rec["kv"], rec["num_ctx"])
        )
    else:
        lines.append(
            "Recommendation: KV %s with num_ctx %d. The target %d does not fit fully on "
            "this GPU; above %d part of the model runs on the CPU."
            % (rec["kv"], rec["num_ctx"], t["target_ctx"], rec["num_ctx"])
        )
    if rec["kv"] == "q4_0":
        lines.append("Note: q4_0 KV saves the most memory but can lower answer quality on long contexts.")
    lines.append("")
    if t.get("backend") == "llama.cpp":
        lines.append("Start llama-server with (all layers on the GPU, fixed context):")
        lines.append(t["config"]["command"])
        lines.append(
            "Without -c and -ngl, llama-server sizes both itself to fit free VRAM "
            "(--fit, on by default): it may then pick a smaller context or move "
            "layers to the CPU when other apps hold VRAM."
        )
        return "\n".join(lines)
    lines.append("Server settings (the tuner changed nothing; `llm-tuner apply --from <saved tune JSON> --yes` writes them with a backup, or set them yourself):")
    lines.append(t["config"]["shell"])
    lines.append("")
    lines.append("Or per model (num_ctx only; the KV type is server-wide):")
    lines.append(t["config"]["modelfile"])
    return "\n".join(lines)
