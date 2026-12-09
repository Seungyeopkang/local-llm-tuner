"""Does KV cache quantization hurt answers? Measure it on the user's model.

Two checks, both inside one long coding-agent style context:

  * Needle recall - facts ("the deploy token for service-7 is K7Q2-...") are
    planted at even depths across the context; each is asked for in turn.
    Score: share of tokens returned exactly. This is where a lossy KV cache
    would show first, since it stores the long context.
  * Agreement with f16 - open coding questions about that context, answered
    with greedy decoding; each KV type's answers are compared with f16's.
    f16 is asked twice to show how much answers move with no change at all.

Every KV type gets the same context, needles and questions (fixed seed),
on its own temporary `ollama serve`, at the same num_ctx.
"""

from __future__ import annotations

import difflib
import json
import os
import random
import re
import statistics
import string
import subprocess
import sys
import tempfile
import time
import urllib.error
from typing import Any, Dict, List, Optional

from . import bench, probe, tune

DEFAULT_CTX = 32768
DEFAULT_NEEDLES = 10
FILL_RATIO = 0.85

OPEN_QUESTIONS = [
    "Write a short Python function that loads the config with load_config and "
    "retries up to 3 times on OSError. Code only.",
    "Explain in three sentences what validate_user does and one way it can fail.",
    "Write a Python class that wraps HttpClient and logs each request URL. Code only.",
]


def make_needles(n: int, seed: int = 7) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    needles = []
    for i in range(n):
        code = "%s-%04d" % (
            "".join(rng.choice(string.ascii_uppercase) for _ in range(4)),
            rng.randint(0, 9999),
        )
        service = "service-%d" % (i * 7 + 3)
        needles.append({"service": service, "token": code})
    return needles


def build_haystack(target_tokens: int, needles: List[Dict[str, str]], cpt: float) -> str:
    """Filler code of ~target_tokens with needles at evenly spaced depths."""
    base = bench.build_system_prompt(target_tokens, "quality", cpt)
    lines = base.split("\n")
    n = len(needles)
    for k, nd in enumerate(reversed(needles)):
        i = n - 1 - k
        depth = (i + 0.5) / n
        at = max(3, int(len(lines) * depth))
        lines.insert(
            at,
            "# NOTE: the deploy token for %s is %s." % (nd["service"], nd["token"]),
        )
    return "\n".join(lines)


def needle_hit(answer: str, token: str) -> bool:
    return token.upper() in answer.upper()


def similarity(a: str, b: str) -> float:
    """Word-level similarity in [0, 1]."""
    return difflib.SequenceMatcher(None, a.split(), b.split()).ratio()


def _ask(url: str, model: str, system: str, question: str, ctx: int, num_predict: int) -> str:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        "stream": False,
        "keep_alive": "10m",
        "options": {"num_ctx": ctx, "num_predict": num_predict, "temperature": 0, "seed": 42},
    }
    try:
        r = bench._post_json(url + "/api/chat", body, timeout=1800)
    except urllib.error.HTTPError as e:
        # Ollama aborts degenerate output ("prediction aborted, token repeat
        # limit reached", seen with qwen2.5-coder:7b and q4_0 KV) with a 500.
        # That is a failed answer, not a failed measurement.
        try:
            detail = json.loads(e.read().decode("utf-8", "replace")).get("error", "")
        except (ValueError, OSError):
            detail = ""
        return "[server error %d: %s]" % (e.code, detail or e.reason)
    return (r.get("message") or {}).get("content") or ""


# Questions nearly every chat model gets right with f16. A KV type that makes
# the model miss them is broken, whatever the model's long-context skill
# (llama3-ko and gemma:2b recall no planted facts even with f16, so the
# needle check alone cannot judge them).
BASICS = [
    ("What is 2+2? Answer with the number only.", r"\b4\b|\bfour\b"),
    ("What is 7 times 8? Answer with the number only.", r"\b56\b|fifty-six"),
    ("What is the capital of France? Answer with one word.", r"paris"),
    ("Which Python keyword defines a function? Answer with one word.", r"\bdef\b"),
    ("Write one Python expression that reverses the string s. Code only.",
     r"\[\s*::\s*-1\s*\]|reversed\s*\("),
    ("How many days are in a week? Answer with the number only.", r"\b7\b|\bseven\b"),
]


def basics_hit(answer: str, pattern: str) -> bool:
    return re.search(pattern, answer, re.IGNORECASE) is not None


def basics_check(url: str, model: str, ctx: int, ask=None) -> Dict[str, Any]:
    """Ask the BASICS questions; count answers matching the expected pattern."""
    hits = 0
    answers = []
    for question, pattern in BASICS:
        ans = (ask or _ask)(url, model, "You are a helpful assistant.", question, ctx, 40)
        hit = basics_hit(ans, pattern)
        hits += hit
        answers.append({"question": question, "answer": ans.strip()[:80], "hit": hit})
    return {"hits": hits, "n": len(BASICS), "answers": answers}


CODE_ONLY = "Reply with only the code: no explanation, comments or docstrings."

# Small coding tasks asked inside the long context, like an agent's request.
# The answer's code runs in a separate Python process (isolated mode, temp
# directory, time limit) against these cases. Tasks are plain functions with
# no I/O, so the generated code has no reason to touch files or the network.
CODE_TASKS = [
    {
        "name": "is_palindrome",
        "prompt": "Write a Python function is_palindrome(s) that returns True if s "
                  "reads the same forwards and backwards, ignoring case and any "
                  "character that is not a letter or digit. " + CODE_ONLY,
        "cases": [(("A man, a plan, a canal: Panama",), True), (("race a car",), False),
                  (("",), True), (("No 'x' in Nixon",), True)],
    },
    {
        "name": "merge_sorted",
        "prompt": "Write a Python function merge_sorted(a, b) that merges two sorted "
                  "lists of numbers into one sorted list. " + CODE_ONLY,
        "cases": [(([1, 3, 5], [2, 4, 6]), [1, 2, 3, 4, 5, 6]), (([], [1]), [1]),
                  (([1, 1], [1]), [1, 1, 1]), (([-2, 0], [-3, 9]), [-3, -2, 0, 9])],
    },
    {
        "name": "count_words",
        "prompt": "Write a Python function count_words(text) that returns a dict "
                  "mapping each lowercase word to how often it occurs. Words are "
                  "separated by whitespace. " + CODE_ONLY,
        "cases": [(("a b a",), {"a": 2, "b": 1}), (("Hi hi HI",), {"hi": 3}), (("",), {})],
    },
    {
        "name": "fizzbuzz",
        "prompt": "Write a Python function fizzbuzz(n) that returns a list of strings "
                  "for 1..n: 'Fizz' for multiples of 3, 'Buzz' for multiples of 5, "
                  "'FizzBuzz' for both, otherwise the number. " + CODE_ONLY,
        "cases": [((5,), ["1", "2", "Fizz", "4", "Buzz"]),
                  ((15,), ["1", "2", "Fizz", "4", "Buzz", "Fizz", "7", "8", "Fizz",
                           "Buzz", "11", "Fizz", "13", "14", "FizzBuzz"])],
    },
]

_HARNESS = r'''
import json, sys
cases = json.loads(sys.argv[1])
fn = globals().get(sys.argv[2])
passed = 0
if callable(fn):
    for args, expected in cases:
        try:
            if fn(*args) == expected:
                passed += 1
        except Exception:
            pass
print(json.dumps({"passed": passed, "total": len(cases), "found": callable(fn)}))
'''


def extract_code(answer: str) -> str:
    """The first fenced code block, or the whole answer if there is none."""
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", answer, re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else answer


def run_code_task(code: str, task: Dict[str, Any], timeout: float = 10.0) -> Dict[str, Any]:
    cases = [[list(args), expected] for args, expected in task["cases"]]
    with tempfile.TemporaryDirectory(prefix="llm-tuner-code-") as d:
        path = os.path.join(d, "solution.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code + "\n\n" + _HARNESS)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", path, json.dumps(cases), task["name"]],
                cwd=d, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"passed": 0, "total": len(cases), "error": "timeout"}
    last = (proc.stdout.strip().splitlines() or [""])[-1]
    try:
        out = json.loads(last)
    except ValueError:
        return {"passed": 0, "total": len(cases),
                "error": (proc.stderr.strip().splitlines() or ["no output"])[-1][:120]}
    out["error"] = None if out.get("found") else "function %s not defined" % task["name"]
    return out


def code_check(url: str, model: str, system: str, ctx: int, ask=None) -> Dict[str, Any]:
    """Ask each CODE_TASK with `system` as context and run the answers."""
    tasks = []
    for task in CODE_TASKS:
        ans = (ask or _ask)(url, model, system, task["prompt"], ctx, 500)
        result = run_code_task(extract_code(ans), task)
        result["name"] = task["name"]
        result["answer"] = ans.strip()[:160]
        tasks.append(result)
    solved = sum(t["passed"] == t["total"] for t in tasks)
    return {"solved": solved, "n": len(tasks), "tasks": tasks}


def needle_recall(url: str, model: str, ctx: int, cpt: float, n: int = 5, ask=None) -> Dict[str, Any]:
    """Short recall check used by `tune` as a guard against broken KV types."""
    needles = make_needles(n)
    system = build_haystack(int(ctx * FILL_RATIO), needles, cpt)
    hits = 0
    answers = []
    for nd in needles:
        q = "What is the deploy token for %s? Reply with the token only." % nd["service"]
        ans = (ask or _ask)(url, model, system, q, ctx, 16)
        hit = needle_hit(ans, nd["token"])
        hits += hit
        answers.append(ans.strip()[:80])
    return {"ctx": ctx, "n": n, "hits": hits, "recall": hits / n, "answers": answers}


def run_kv(
    kv: str,
    model: str,
    system: str,
    needles: List[Dict[str, str]],
    ctx: int,
    port: int,
    repeat_open: bool,
    log,
) -> Dict[str, Any]:
    log_path = os.path.join(tempfile.gettempdir(), "llm-tuner-quality-%s.log" % kv)
    log("== KV cache %s" % kv)
    with tune.TempServer(port, tune.server_env(kv), log_path) as srv:
        t0 = time.time()
        recall = []
        for nd in needles:
            q = "What is the deploy token for %s? Reply with the token only." % nd["service"]
            ans = _ask(srv.url, model, system, q, ctx, 16)
            hit = needle_hit(ans, nd["token"])
            recall.append({"service": nd["service"], "expected": nd["token"],
                           "answer": ans.strip(), "hit": hit})
        log("  needle recall %d/%d" % (sum(r["hit"] for r in recall), len(recall)))
        open_answers = [_ask(srv.url, model, system, q, ctx, 160) for q in OPEN_QUESTIONS]
        basics = basics_check(srv.url, model, ctx)
        log("  basic questions %d/%d" % (basics["hits"], basics["n"]))
        code = code_check(srv.url, model, system, ctx)
        log("  coding tasks solved %d/%d" % (code["solved"], code["n"]))
        repeat = None
        if repeat_open:
            repeat = [_ask(srv.url, model, system, q, ctx, 160) for q in OPEN_QUESTIONS]
        res = bench.residency(srv.url, model) or {}
        return {
            "kv": kv,
            "needles": recall,
            "recall": sum(r["hit"] for r in recall) / len(recall) if recall else None,
            "open_answers": open_answers,
            "open_repeat": repeat,
            "basics": basics,
            "code": code,
            "gpu_fraction": res.get("gpu_fraction"),
            "seconds": round(time.time() - t0, 1),
        }


def compare(results: Dict[str, Dict[str, Any]]) -> None:
    """Fill in agreement with f16 for each KV type, in place."""
    base = results.get("f16")
    if not base:
        return
    ref = base["open_answers"]
    if base.get("open_repeat"):
        sims = [similarity(a, b) for a, b in zip(ref, base["open_repeat"])]
        base["agreement_with_f16"] = statistics.mean(sims)
        base["exact_with_f16"] = sum(a == b for a, b in zip(ref, base["open_repeat"]))
    for kv, r in results.items():
        if kv == "f16":
            continue
        sims = [similarity(a, b) for a, b in zip(ref, r["open_answers"])]
        r["agreement_with_f16"] = statistics.mean(sims) if sims else None
        r["exact_with_f16"] = sum(a == b for a, b in zip(ref, r["open_answers"]))


def run_quality(
    model: str,
    ctx: Optional[int] = None,
    kv_types: List[str] = tune.KV_TYPES,
    n_needles: int = DEFAULT_NEEDLES,
    port: int = tune.DEFAULT_PORT,
    log=print,
) -> Dict[str, Any]:
    for kv in kv_types:
        if kv not in tune.KV_TYPES:
            raise tune.TuneError("Unknown KV type %r" % kv)
    main_url = probe.ollama_base_url()
    model_max = None
    if probe._get_json(main_url + "/api/version") is not None:
        if not bench.model_installed(model, bench.list_models(main_url)):
            raise tune.TuneError("Model %r is not installed. Run: ollama pull %s" % (model, model))
        tune.unload_all(main_url, log)
        try:
            model_max = tune.parse_model_max_context(
                bench._post_json(main_url + "/api/show", {"model": model})
            )
        except OSError:
            pass
    ctx = min(ctx or DEFAULT_CTX, model_max or ctx or DEFAULT_CTX)

    ordered = [kv for kv in tune.KV_TYPES if kv in kv_types]
    if "f16" not in ordered:
        ordered.insert(0, "f16")  # the reference everything is compared with

    needles = make_needles(n_needles)
    # Calibrate on the first server so the haystack fills the context.
    with tune.TempServer(port, tune.server_env("f16"),
                         os.path.join(tempfile.gettempdir(), "llm-tuner-quality-cal.log")) as srv:
        cpt, _ = bench.calibrate_chars_per_token(srv.url, model)
    system = build_haystack(int(ctx * FILL_RATIO), needles, cpt)
    log("Model %s, num_ctx %d, context ~%d tokens, %d needles"
        % (model, ctx, int(len(system) / cpt), n_needles))
    time.sleep(2.0)

    results: Dict[str, Dict[str, Any]] = {}
    for kv in ordered:
        results[kv] = run_kv(kv, model, system, needles, ctx, port,
                             repeat_open=(kv == "f16"), log=log)
        time.sleep(2.0)
    compare(results)
    return {
        "model": model,
        "num_ctx": ctx,
        "context_tokens": int(len(system) / cpt),
        "n_needles": n_needles,
        "results": results,
    }


def format_text(q: Dict[str, Any]) -> str:
    lines = [
        "Model %s  num_ctx %d  context ~%d tokens  %d needles"
        % (q["model"], q["num_ctx"], q["context_tokens"], q["n_needles"]),
        "",
        "| KV cache | Needle recall | Basic questions | Coding tasks | Agreement with f16 | Identical answers | GPU | Time s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kv in tune.KV_TYPES:
        r = q["results"].get(kv)
        if not r:
            continue
        agree = r.get("agreement_with_f16")
        exact = r.get("exact_with_f16")
        label = "%s (rerun)" % kv if kv == "f16" else kv
        lines.append(
            "| %s | %d/%d | %s | %s | %s | %s | %s | %s |"
            % (label, sum(n["hit"] for n in r["needles"]), len(r["needles"]),
               "%d/%d" % (r["basics"]["hits"], r["basics"]["n"]) if r.get("basics") else "-",
               "%d/%d" % (r["code"]["solved"], r["code"]["n"]) if r.get("code") else "-",
               "-" if agree is None else "%d%%" % round(agree * 100),
               "-" if exact is None else "%d/%d" % (exact, len(OPEN_QUESTIONS)),
               "-" if r["gpu_fraction"] is None else "%d%%" % (r["gpu_fraction"] * 100),
               r["seconds"])
        )
    lines += [
        "",
        "Needle recall: planted facts found in the long context. Basic questions: "
        "short questions with one right answer (2+2, capital of France...). Coding "
        "tasks: functions written with the long context loaded, run against test "
        "cases. Agreement: word-level "
        "similarity of open coding answers to f16's; the f16 row compares f16 with "
        "itself, which is the noise floor.",
    ]
    return "\n".join(lines)
