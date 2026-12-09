"""Agent-workload benchmark against a running Ollama server.

What it measures, per scenario:
  * TTFT  - wall-clock time from sending the request to the first streamed
            content token (not Ollama's prompt_eval_duration).
  * TPOT  - mean time per output token after the first one.
  * Peak VRAM - sampled continuously by `nvidia-smi -lms` in a background
            process, reported as absolute and as delta over an idle baseline.
  * GPU residency - share of the loaded model in VRAM, from /api/ps.

Scenarios:
  * short  - a small prompt, for plain generation speed.
  * prefix - a long fixed system prompt (N tokens) like a coding agent's.
             The first request uses a fresh prefix (cold); following requests
             reuse the same prefix with a different user turn (warm).

The server's own settings (flash attention, KV cache type) are not changed
here; that is the tuner's job. num_ctx is sent per request.
"""

from __future__ import annotations

import json
import shutil
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import probe

DEFAULT_PREFIX_TOKENS = [4096, 8192]
CTX_STEPS = [2048, 4096, 8192, 16384, 32768, 65536, 131072]

# Starting guess only. run_bench calibrates the real ratio for each model
# with one request, because tokenizers differ (gemma:2b gives ~3 chars/token
# on this filler text).
CHARS_PER_TOKEN = 4.0
CALIBRATION_TOKENS = 1000

# A prompt that comes back with fewer tokens than this share of the expected
# count was cut by Ollama to fit num_ctx (it drops whole messages silently).
TRUNCATION_RATIO = 0.8

WARM_QUESTIONS = [
    "Which function in the codebase validates user input? Answer briefly.",
    "Name one place where errors are logged. Answer briefly.",
    "Which module handles configuration loading? Answer briefly.",
    "Suggest one small refactor for the HTTP client. Answer briefly.",
    "Where would you add a retry on network failure? Answer briefly.",
]
SHORT_PROMPT = "Write a Python function that checks whether a number is prime."


class BenchError(RuntimeError):
    pass


# ----------------------------------------------------------------- Prompts


_FILLER_LINES = [
    "def load_config(path):\n    with open(path) as f:\n        return json.load(f)\n",
    "class HttpClient:\n    def __init__(self, base_url, timeout=10):\n        self.base_url = base_url\n        self.timeout = timeout\n",
    "def validate_user(payload):\n    if 'name' not in payload:\n        raise ValueError('missing name')\n    return payload\n",
    "logger.error('request failed: %s', err)\n",
    "for item in queue:\n    result = worker.process(item)\n    store.save(result)\n",
    "# Rule: never commit secrets; keep functions under 50 lines.\n",
    "async def fetch(session, url):\n    async with session.get(url) as resp:\n        return await resp.text()\n",
]


def build_system_prompt(
    target_tokens: int, salt: str, chars_per_token: float = CHARS_PER_TOKEN
) -> str:
    """A coding-agent style system prompt of roughly `target_tokens` tokens.

    `salt` goes first so a new salt guarantees no prefix-cache hit.
    """
    header = (
        "Session %s.\nYou are a coding agent working in the repository below. "
        "Follow the rules, read the files, and answer the user's questions.\n\n"
        % salt
    )
    target_chars = int(target_tokens * chars_per_token)
    parts = [header]
    size = len(header)
    i = 0
    while size < target_chars:
        line = "# file src/module_%d.py\n%s\n" % (i, _FILLER_LINES[i % len(_FILLER_LINES)])
        parts.append(line)
        size += len(line)
        i += 1
    return "".join(parts)


def pick_num_ctx(prompt_tokens: int, num_predict: int) -> int:
    """Smallest standard context size that fits prompt + output with headroom."""
    need = int(prompt_tokens * 1.15) + num_predict + 256
    for step in CTX_STEPS:
        if step >= need:
            return step
    return CTX_STEPS[-1]


# --------------------------------------------------------------- VRAM


class VramSampler:
    """Samples GPU memory.used with `nvidia-smi -lms` in one child process."""

    def __init__(self, gpu_index: int = 0, interval_ms: int = 100):
        self.gpu_index = gpu_index
        self.interval_ms = interval_ms
        self.samples: List[int] = []
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    @staticmethod
    def available() -> bool:
        return shutil.which("nvidia-smi") is not None

    def start(self) -> None:
        self._proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i", str(self.gpu_index),
                "-lms", str(self.interval_ms),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            try:
                value = int(line.strip())
            except ValueError:
                continue
            with self._lock:
                self.samples.append(value)

    def mark(self) -> int:
        with self._lock:
            return len(self.samples)

    def peak_since(self, mark: int) -> Optional[int]:
        with self._lock:
            window = self.samples[mark:]
        return max(window) if window else None

    def stop(self) -> None:
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread:
            self._thread.join(timeout=3)


def read_vram_used(gpu_index: int = 0) -> Optional[int]:
    out = probe._run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
            "-i", str(gpu_index),
        ]
    )
    try:
        return int(out.strip()) if out else None
    except ValueError:
        return None


# -------------------------------------------------------------- Ollama


def _post_json(url: str, body: Dict[str, Any], timeout: float = 600.0) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_models(base_url: str) -> List[str]:
    tags = probe._get_json(base_url + "/api/tags")
    if not isinstance(tags, dict):
        raise BenchError("Ollama server not reachable at %s" % base_url)
    return [m.get("name") for m in tags.get("models") or []]


def model_installed(model: str, installed: Iterable[str]) -> bool:
    names = set(installed)
    if model in names:
        return True
    return ":" not in model and (model + ":latest") in names


def unload_model(base_url: str, model: str) -> None:
    _post_json(base_url + "/api/generate", {"model": model, "keep_alive": 0})


def wait_unloaded(base_url: str, model: str, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        ps = probe._get_json(base_url + "/api/ps")
        loaded = [m.get("name") for m in (ps or {}).get("models") or []]
        if not any(n == model or n == model + ":latest" for n in loaded):
            return
        time.sleep(0.3)


def residency(base_url: str, model: str) -> Optional[Dict[str, Any]]:
    ps = probe._get_json(base_url + "/api/ps")
    if not isinstance(ps, dict):
        return None
    for m in probe.parse_ollama_ps(ps):
        if m["name"] in (model, model + ":latest"):
            return m
    return None


def parse_stream(lines: Iterable[bytes], t_start: float, clock=time.perf_counter) -> Dict[str, Any]:
    """Consume an Ollama /api/chat NDJSON stream and time it.

    Returns client-side timings plus the server metrics from the final chunk.
    """
    t_first = None
    t_last = None
    chunks = 0
    text = []
    final: Dict[str, Any] = {}
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        if msg.get("error"):
            raise BenchError(msg["error"])
        content = (msg.get("message") or {}).get("content") or ""
        if content:
            now = clock()
            if t_first is None:
                t_first = now
            t_last = now
            chunks += 1
            text.append(content)
        if msg.get("done"):
            final = msg
            break
    t_end = clock()

    eval_count = final.get("eval_count")
    tpot_ms = None
    if t_first is not None and t_last is not None and eval_count and eval_count > 1:
        tpot_ms = (t_last - t_first) * 1000 / (eval_count - 1)

    def ns_to_ms(v):
        return v / 1e6 if isinstance(v, (int, float)) else None

    eval_duration = final.get("eval_duration")
    return {
        "ttft_ms": (t_first - t_start) * 1000 if t_first is not None else None,
        "total_ms": (t_end - t_start) * 1000,
        "tpot_ms": tpot_ms,
        "output_tokens": eval_count,
        "prompt_tokens_evaluated": final.get("prompt_eval_count"),
        "server_prompt_eval_ms": ns_to_ms(final.get("prompt_eval_duration")),
        "server_load_ms": ns_to_ms(final.get("load_duration")),
        "server_decode_tps": (
            eval_count / (eval_duration / 1e9)
            if eval_count and eval_duration else None
        ),
        "done_reason": final.get("done_reason"),
        "text_chars": sum(len(t) for t in text),
    }


def chat(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    num_ctx: int,
    num_predict: int,
    timeout: float = 600.0,
) -> Dict[str, Any]:
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": "10m",
        "options": {
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "temperature": 0,
            "seed": 42,
        },
    }
    req = urllib.request.Request(
        base_url + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return parse_stream(resp, t_start)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        raise BenchError("Ollama returned %s: %s" % (e.code, detail)) from None


# ------------------------------------------------------------- Scenarios


def _median(values: List[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


def estimate_prefix_reuse(cold: Dict[str, Any], warm: List[Dict[str, Any]]) -> Optional[float]:
    """Share of the warm prompt served from the KV cache.

    Some Ollama versions report only the tokens they evaluated, so a drop in
    prompt_eval_count shows the hit directly. Others (0.7.0 included) report
    the full prompt length even on a hit; then fall back to how much shorter
    the server's prompt-eval time got.
    """
    cold_eval = cold.get("prompt_tokens_evaluated")
    warm_eval = _median([w.get("prompt_tokens_evaluated") for w in warm])
    if cold_eval and warm_eval is not None and warm_eval < 0.9 * cold_eval:
        return max(0.0, min(1.0, 1 - warm_eval / cold_eval))
    cold_ms = cold.get("server_prompt_eval_ms")
    warm_ms = _median([w.get("server_prompt_eval_ms") for w in warm])
    if cold_ms and warm_ms is not None:
        return max(0.0, min(1.0, 1 - warm_ms / cold_ms))
    return None


def summarize_prefix(cold: Dict[str, Any], warm: List[Dict[str, Any]]) -> Dict[str, Any]:
    warm_ttft = _median([w["ttft_ms"] for w in warm])
    reuse = estimate_prefix_reuse(cold, warm)
    speedup = None
    if cold.get("ttft_ms") and warm_ttft:
        speedup = cold["ttft_ms"] / warm_ttft
    return {
        "cold_ttft_ms": cold.get("ttft_ms"),
        "warm_ttft_ms": warm_ttft,
        "warm_speedup": speedup,
        "est_prefix_reuse": reuse,
        "tpot_ms": _median([r["tpot_ms"] for r in [cold] + warm]),
        "decode_tps": _median([r["server_decode_tps"] for r in [cold] + warm]),
    }


def is_truncated(prompt_tokens: Optional[int], expected_tokens: float) -> bool:
    return prompt_tokens is not None and prompt_tokens < TRUNCATION_RATIO * expected_tokens


def calibrate_chars_per_token(base_url: str, model: str) -> Tuple[float, Optional[float]]:
    """Measure this model's chars/token on the filler text with one request.

    Returns (chars_per_token, server load ms). The model is unloaded before
    this call, so the load time here is a cold load.
    """
    system = build_system_prompt(CALIBRATION_TOKENS, uuid.uuid4().hex[:12])
    r = chat(
        base_url, model, [{"role": "system", "content": system}],
        num_ctx=pick_num_ctx(CALIBRATION_TOKENS * 2, 1), num_predict=1,
    )
    tokens = r.get("prompt_tokens_evaluated")
    cpt = len(system) / tokens if tokens else CHARS_PER_TOKEN
    return cpt, r.get("server_load_ms")


def measure_prefix(
    base_url: str,
    model: str,
    ctx: int,
    target: int,
    warm_runs: int,
    num_predict: int,
    cpt: float,
    log=print,
) -> Dict[str, Any]:
    """One cold request on a fresh ~`target`-token system prompt, then
    `warm_runs` requests that reuse it with a different user turn."""
    system = build_system_prompt(target, uuid.uuid4().hex[:12], cpt)
    expected = len(system) / cpt
    log("Scenario: prefix ~%d tokens (1 cold + %d warm)" % (target, warm_runs))

    def msgs(question: str) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]

    cold = chat(base_url, model, msgs(WARM_QUESTIONS[0]), ctx, num_predict)
    warm = [
        chat(base_url, model, msgs(WARM_QUESTIONS[(i + 1) % len(WARM_QUESTIONS)]), ctx, num_predict)
        for i in range(warm_runs)
    ]
    truncated = is_truncated(cold.get("prompt_tokens_evaluated"), expected)
    if truncated:
        log(
            "  WARNING: Ollama processed only %s of ~%d prompt tokens; "
            "num_ctx=%d is too small and the system prompt was dropped."
            % (cold.get("prompt_tokens_evaluated"), expected, ctx)
        )
    return {
        "target_tokens": target,
        "expected_prompt_tokens": int(expected),
        "prompt_tokens": cold.get("prompt_tokens_evaluated"),
        "truncated": truncated,
        "summary": summarize_prefix(cold, warm),
        "cold": cold,
        "warm": warm,
    }


def run_bench(
    model: str,
    prefix_tokens: List[int],
    warm_runs: int = 3,
    num_predict: int = 128,
    num_ctx: Optional[int] = None,
    gpu_index: int = 0,
    base_url: Optional[str] = None,
    log=print,
) -> Dict[str, Any]:
    base_url = base_url or probe.ollama_base_url()
    if not model_installed(model, list_models(base_url)):
        raise BenchError(
            "Model %r is not installed. Pull it first: ollama pull %s" % (model, model)
        )

    sampler = VramSampler(gpu_index) if VramSampler.available() else None

    log("Unloading %s to measure idle VRAM..." % model)
    unload_model(base_url, model)
    wait_unloaded(base_url, model)
    time.sleep(1.0)
    baseline = read_vram_used(gpu_index) if sampler else None

    if sampler:
        sampler.start()
    try:
        mark = sampler.mark() if sampler else 0
        cpt, cold_load_ms = calibrate_chars_per_token(base_url, model)
        log("Calibrated %.2f chars/token for %s" % (cpt, model))

        largest = max(prefix_tokens) if prefix_tokens else 0
        ctx = num_ctx or pick_num_ctx(largest, num_predict)
        log("Loading %s with num_ctx=%d..." % (model, ctx))
        load = chat(base_url, model, [{"role": "user", "content": "Hi"}], ctx, 1)
        res = residency(base_url, model)

        log("Scenario: short prompt")
        short_runs = [
            chat(base_url, model, [{"role": "user", "content": SHORT_PROMPT}], ctx, num_predict)
            for _ in range(max(1, warm_runs))
        ]

        prefixes = [
            measure_prefix(base_url, model, ctx, target, warm_runs, num_predict, cpt, log)
            for target in prefix_tokens
        ]

        peak = sampler.peak_since(mark) if sampler else None
        res_after = residency(base_url, model) or res
    finally:
        if sampler:
            sampler.stop()

    return {
        "model": model,
        "chars_per_token": cpt,
        "num_ctx": ctx,
        "num_predict": num_predict,
        "warm_runs": warm_runs,
        "server_url": base_url,
        # Cold load from disk. A num_ctx change afterwards reloads the model,
        # which can be faster thanks to the OS file cache; report the larger.
        "load_ms": max(
            [v for v in (cold_load_ms, load.get("server_load_ms")) if v is not None],
            default=None,
        ),
        "vram": {
            "baseline_mib": baseline,
            "peak_mib": peak,
            "delta_mib": (peak - baseline) if peak is not None and baseline is not None else None,
            "gpu_index": gpu_index if sampler else None,
        },
        "residency": res_after,
        "short": {
            "ttft_ms": _median([r["ttft_ms"] for r in short_runs]),
            "tpot_ms": _median([r["tpot_ms"] for r in short_runs]),
            "decode_tps": _median([r["server_decode_tps"] for r in short_runs]),
            "runs": short_runs,
        },
        "prefix": prefixes,
    }


# ---------------------------------------------------------------- Output


def _fmt(v: Optional[float], spec: str = "%.0f") -> str:
    return "-" if v is None else spec % v


def format_text(result: Dict[str, Any]) -> str:
    lines = []
    vram = result["vram"]
    res = result.get("residency") or {}
    gpu_pct = res.get("gpu_fraction")
    lines.append(
        "Model %s  num_ctx=%d  num_predict=%d  warm_runs=%d"
        % (result["model"], result["num_ctx"], result["num_predict"], result["warm_runs"])
    )
    lines.append(
        "VRAM peak %s MiB (idle %s, +%s)  GPU residency %s  load %s ms"
        % (_fmt(vram["peak_mib"]), _fmt(vram["baseline_mib"]), _fmt(vram["delta_mib"]),
           "-" if gpu_pct is None else "%d%%" % (gpu_pct * 100), _fmt(result["load_ms"]))
    )
    s = result["short"]
    lines.append(
        "Short prompt: TTFT %s ms, TPOT %s ms, decode %s tok/s"
        % (_fmt(s["ttft_ms"]), _fmt(s["tpot_ms"], "%.1f"), _fmt(s["decode_tps"], "%.1f"))
    )
    lines.append("")
    lines.append("| Prefix tokens | Cold TTFT ms | Warm TTFT ms | Speedup | Prefix reuse | TPOT ms | Decode tok/s |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for p in result["prefix"]:
        sm = p["summary"]
        lines.append(
            "| %s%s | %s | %s | %s | %s | %s | %s |"
            % (_fmt(p["prompt_tokens"]), " TRUNCATED" if p["truncated"] else "",
               _fmt(sm["cold_ttft_ms"]), _fmt(sm["warm_ttft_ms"]),
               _fmt(sm["warm_speedup"], "%.1fx"),
               "-" if sm["est_prefix_reuse"] is None else "%d%%" % (sm["est_prefix_reuse"] * 100),
               _fmt(sm["tpot_ms"], "%.1f"), _fmt(sm["decode_tps"], "%.1f"))
        )
    if gpu_pct is not None and gpu_pct < 1.0:
        lines.append("")
        lines.append("WARN: model is not fully in VRAM; part runs on the CPU.")
    if any(p["truncated"] for p in result["prefix"]):
        lines.append("")
        lines.append(
            "WARN: TRUNCATED rows exceeded num_ctx=%d; Ollama silently dropped "
            "the system prompt. Raise num_ctx." % result["num_ctx"]
        )
    lines.append("")
    lines.append(
        "Prefix reuse is estimated from prompt token counts or, when Ollama "
        "reports full counts on cache hits, from prompt-eval time."
    )
    return "\n".join(lines)
