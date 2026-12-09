"""Quick health check of the running Ollama server for coding-agent use.

Agents such as Claude Code talk to Ollama without setting num_ctx, so they
get the server's default context. This sends one request the same way,
then reads back from /api/ps the context the model was actually loaded with
and how much of it sits in VRAM. Takes seconds, changes no settings.
"""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.error
from typing import Any, Dict, List, Optional

from . import bench, probe

DEFAULT_MIN_CTX = 32768
OK, WARN, FAIL = "OK", "WARN", "FAIL"


def configured_env() -> Dict[str, Dict[str, str]]:
    """OLLAMA_* settings the server is likely started with, best effort.

    Windows: the tray app reads user and system environment variables from
    the registry. Linux: the systemd unit's Environment=. This shell's own
    environment is listed too.
    """
    found: Dict[str, Dict[str, str]] = {}
    shell = {k: v for k, v in os.environ.items() if k.startswith("OLLAMA_")}
    if shell:
        found["this shell"] = shell
    if sys.platform == "win32":
        import winreg

        for label, root, path in (
            ("user env (registry)", winreg.HKEY_CURRENT_USER, "Environment"),
            ("system env (registry)", winreg.HKEY_LOCAL_MACHINE,
             r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
        ):
            try:
                with winreg.OpenKey(root, path) as key:
                    vals = {}
                    i = 0
                    while True:
                        try:
                            name, value, _ = winreg.EnumValue(key, i)
                        except OSError:
                            break
                        if name.upper().startswith("OLLAMA_"):
                            vals[name.upper()] = str(value)
                        i += 1
                    if vals:
                        found[label] = vals
            except OSError:
                pass
    elif sys.platform.startswith("linux"):
        out = probe._run(["systemctl", "show", "ollama", "--property=Environment"])
        if out and "=" in out:
            vals = {}
            for item in out.strip().split("=", 1)[1].split():
                if item.startswith("OLLAMA_") and "=" in item:
                    k, v = item.split("=", 1)
                    vals[k] = v
            if vals:
                found["systemd ollama.service"] = vals
    return found


def pick_model(base_url: str, requested: Optional[str]) -> str:
    installed = bench.list_models(base_url)
    if requested:
        if not bench.model_installed(requested, installed):
            raise bench.BenchError(
                "Model %r is not installed. Run: ollama pull %s" % (requested, requested)
            )
        return requested
    ps = probe._get_json(base_url + "/api/ps") or {}
    loaded = [m.get("name") for m in ps.get("models") or []]
    if len(loaded) == 1:
        return loaded[0]
    raise bench.BenchError(
        "Pass --model (installed: %s)" % ", ".join(installed or ["none"])
    )


def load_like_an_agent(base_url: str, model: str) -> Dict[str, Any]:
    """One tiny request with no num_ctx, as an agent would send it."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": False,
        "options": {"num_predict": 1},
    }
    return bench._post_json(base_url + "/api/chat", body)


def evaluate(
    loaded_ctx: Optional[int],
    gpu_fraction: Optional[float],
    min_ctx: int,
    model_max: Optional[int],
    other_models: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    findings = []
    want = min(min_ctx, model_max) if model_max else min_ctx
    if loaded_ctx is None:
        findings.append({"level": WARN, "msg": "Could not read the loaded context from /api/ps."})
    elif loaded_ctx < want:
        findings.append({
            "level": FAIL,
            "msg": (
                "Default context is %d tokens. Agent prompts longer than that are cut "
                "silently: Ollama drops the system prompt and still answers. Aim for "
                "at least %d (Ollama suggests 64K+ for coding agents)." % (loaded_ctx, want)
            ),
        })
    else:
        findings.append({"level": OK, "msg": "Default context is %d tokens." % loaded_ctx})

    if gpu_fraction is None:
        findings.append({"level": WARN, "msg": "Could not read GPU residency."})
    elif gpu_fraction < 0.999:
        findings.append({
            "level": WARN,
            "msg": (
                "Only %d%% of the model is in VRAM at this context; the rest runs on "
                "the CPU and slows every token." % int(gpu_fraction * 100)
            ),
        })
    else:
        findings.append({"level": OK, "msg": "Model is fully in VRAM at this context."})

    if other_models:
        findings.append({
            "level": WARN,
            "msg": (
                "Other models are loaded on this server too (%s) and share the VRAM. "
                "Set OLLAMA_MAX_LOADED_MODELS=1 or unload them for agent work."
                % ", ".join(other_models)
            ),
        })
    return findings


def run_check(model: Optional[str], min_ctx: int = DEFAULT_MIN_CTX) -> Dict[str, Any]:
    base_url = probe.ollama_base_url()
    version = probe._get_json(base_url + "/api/version")
    if version is None:
        raise bench.BenchError("Ollama server not reachable at %s" % base_url)
    model = pick_model(base_url, model)

    show = None
    try:
        show = bench._post_json(base_url + "/api/show", {"model": model})
    except (urllib.error.URLError, OSError):
        pass
    from .tune import parse_model_max_context  # avoid import cycle at module load
    model_max = parse_model_max_context(show or {})

    load_like_an_agent(base_url, model)
    res = bench.residency(base_url, model) or {}
    loaded_ctx = res.get("context_length")
    frac = res.get("gpu_fraction")

    ps = probe._get_json(base_url + "/api/ps") or {}
    others = [
        m.get("name") for m in ps.get("models") or []
        if m.get("name") not in (model, model + ":latest")
    ]
    findings = evaluate(loaded_ctx, frac, min_ctx, model_max, others)
    return {
        "server_url": base_url,
        "server_version": version.get("version"),
        "model": model,
        "model_max_ctx": model_max,
        "loaded_ctx": loaded_ctx,
        "gpu_fraction": frac,
        "min_ctx": min_ctx,
        "configured_env": configured_env(),
        "findings": findings,
        "ok": all(f["level"] == OK for f in findings),
    }


def format_text(c: Dict[str, Any]) -> str:
    lines = [
        "Ollama %s at %s, model %s (max context %s)"
        % (c["server_version"], c["server_url"], c["model"], c["model_max_ctx"] or "?"),
    ]
    for f in c["findings"]:
        lines.append("[%s] %s" % (f["level"], f["msg"]))
    env = c["configured_env"]
    if env:
        lines.append("Configured settings found:")
        for where, vals in env.items():
            lines.append("  %s: %s" % (where, ", ".join("%s=%s" % kv for kv in sorted(vals.items()))))
    else:
        lines.append("No OLLAMA_* settings found; the server runs on defaults.")
    if not c["ok"]:
        lines.append("")
        lines.append(
            "Next: run `llm-tuner tune %s` to find the largest context that fits "
            "fully on your GPU and the settings for it." % c["model"]
        )
    return "\n".join(lines)
