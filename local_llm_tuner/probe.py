"""Hardware and runtime probe.

Collects the facts the tuner needs before benchmarking: NVIDIA GPUs (VRAM,
driver, compute capability), system RAM and CPU, and the state of the local
Ollama install and server. Standard library only.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

NVIDIA_SMI_FIELDS = [
    "index",
    "name",
    "memory.total",
    "memory.used",
    "memory.free",
    "driver_version",
    "compute_cap",
]

# Ollama server settings that change VRAM use and prefix reuse.
OLLAMA_ENV_VARS = [
    "OLLAMA_HOST",
    "OLLAMA_FLASH_ATTENTION",
    "OLLAMA_KV_CACHE_TYPE",
    "OLLAMA_CONTEXT_LENGTH",
    "OLLAMA_NUM_PARALLEL",
    "OLLAMA_MAX_LOADED_MODELS",
    "OLLAMA_KEEP_ALIVE",
]

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


def _run(cmd: List[str], timeout: float = 10.0) -> Optional[str]:
    """Run a command and return its stdout, or None if it is missing or fails."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


# --------------------------------------------------------------------- GPU


def _to_int(value: str) -> Optional[int]:
    try:
        return int(float(value))
    except ValueError:
        return None


def parse_compute_capability(value: str) -> Optional[str]:
    value = value.strip()
    return value if re.fullmatch(r"\d+\.\d+", value) else None


def supports_fp8(compute_capability: Optional[str]) -> bool:
    """FP8 needs Ada (8.9) or Hopper (9.0) and newer."""
    if not compute_capability:
        return False
    major, minor = (int(p) for p in compute_capability.split("."))
    return (major, minor) >= (8, 9)


def parse_nvidia_smi(output: str) -> List[Dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`."""
    gpus = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(NVIDIA_SMI_FIELDS):
            continue
        index, name, total, used, free, driver, cc = parts
        compute_capability = parse_compute_capability(cc)
        gpus.append(
            {
                "index": _to_int(index),
                "name": name,
                "vram_total_mib": _to_int(total),
                "vram_used_mib": _to_int(used),
                "vram_free_mib": _to_int(free),
                "driver_version": driver,
                "compute_capability": compute_capability,
                "fp8_capable": supports_fp8(compute_capability),
            }
        )
    return gpus


def probe_gpus() -> Dict[str, Any]:
    if not shutil.which("nvidia-smi"):
        return {"vendor": None, "devices": [], "error": "nvidia-smi not found"}
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=" + ",".join(NVIDIA_SMI_FIELDS),
            "--format=csv,noheader,nounits",
        ]
    )
    if out is None:
        return {"vendor": "nvidia", "devices": [], "error": "nvidia-smi failed"}
    return {"vendor": "nvidia", "devices": parse_nvidia_smi(out), "error": None}


# ------------------------------------------------------------------ System


def _total_ram_mib() -> Optional[int]:
    if sys.platform == "win32":

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat.ullTotalPhys // (1024 * 1024)
        return None
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) // 1024
        except OSError:
            return None
        return None
    if sys.platform == "darwin":
        out = _run(["sysctl", "-n", "hw.memsize"])
        return int(out.strip()) // (1024 * 1024) if out else None
    return None


def _is_wsl() -> bool:
    return "microsoft" in platform.release().lower()


def probe_system() -> Dict[str, Any]:
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "is_wsl": _is_wsl(),
        "cpu_count": os.cpu_count(),
        "ram_total_mib": _total_ram_mib(),
        "python": platform.python_version(),
    }


# ------------------------------------------------------------------ Ollama


def parse_ollama_version(output: str) -> Optional[str]:
    """Pull the version out of `ollama --version` (may include a warning line)."""
    match = re.search(r"version is (\d+\.\d+\.\d+\S*)", output)
    return match.group(1) if match else None


def ollama_base_url(env: Optional[Dict[str, str]] = None) -> str:
    """Resolve the server URL the way the ollama client does from OLLAMA_HOST."""
    host = (env if env is not None else os.environ).get("OLLAMA_HOST", "").strip()
    if not host:
        return DEFAULT_OLLAMA_URL
    if "://" not in host:
        host = "http://" + host
    scheme, rest = host.split("://", 1)
    rest = rest.rstrip("/")
    if rest.startswith("0.0.0.0"):
        rest = "127.0.0.1" + rest[len("0.0.0.0"):]
    if ":" not in rest.split("/")[0]:
        rest += ":11434"
    return scheme + "://" + rest


def _get_json(url: str, timeout: float = 3.0) -> Optional[Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return None


def parse_ollama_ps(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Summarise /api/ps: how much of each loaded model sits in VRAM."""
    models = []
    for m in payload.get("models") or []:
        size = m.get("size") or 0
        size_vram = m.get("size_vram") or 0
        models.append(
            {
                "name": m.get("name"),
                "size_mib": size // (1024 * 1024),
                "size_vram_mib": size_vram // (1024 * 1024),
                "gpu_fraction": round(size_vram / size, 3) if size else None,
                "context_length": m.get("context_length"),
            }
        )
    return models


def probe_ollama() -> Dict[str, Any]:
    path = shutil.which("ollama")
    version = None
    if path:
        out = _run([path, "--version"])
        version = parse_ollama_version(out) if out else None

    url = ollama_base_url()
    server = _get_json(url + "/api/version")
    loaded = None
    if server is not None:
        ps = _get_json(url + "/api/ps")
        loaded = parse_ollama_ps(ps) if isinstance(ps, dict) else None

    return {
        "installed": path is not None,
        "path": path,
        "version": version,
        "server_url": url,
        "server_running": server is not None,
        "server_version": server.get("version") if isinstance(server, dict) else None,
        "loaded_models": loaded,
        # Only this shell's environment. The server process may run with
        # different values (e.g. the Windows tray app or a systemd service).
        "env_in_this_shell": {k: os.environ.get(k) for k in OLLAMA_ENV_VARS},
    }


# ------------------------------------------------------------------- Probe


def build_warnings(report: Dict[str, Any]) -> List[str]:
    warnings = []
    gpu = report["gpu"]
    if not gpu["devices"]:
        warnings.append(
            "No NVIDIA GPU found (nvidia-smi). tune and check still work from Ollama's own GPU residency report, but VRAM numbers are not shown; AMD and Apple GPUs are untested."
        )
    ollama = report["ollama"]
    if not ollama["installed"]:
        warnings.append("Ollama not found on PATH.")
    elif not ollama["server_running"]:
        warnings.append(
            "Ollama server is not reachable at %s. Start it with `ollama serve`."
            % ollama["server_url"]
        )
    for m in ollama.get("loaded_models") or []:
        if m["gpu_fraction"] is not None and m["gpu_fraction"] < 1.0:
            warnings.append(
                "%s is only %d%% in VRAM: part of it runs on the CPU."
                % (m["name"], int(m["gpu_fraction"] * 100))
            )
    if report["system"]["is_wsl"]:
        warnings.append(
            "Running under WSL2: per-process VRAM figures may be inaccurate."
        )
    return warnings


def probe() -> Dict[str, Any]:
    report = {
        "system": probe_system(),
        "gpu": probe_gpus(),
        "ollama": probe_ollama(),
        "other_engines": {
            name: shutil.which(name) is not None
            for name in ("llama-server", "vllm", "docker")
        },
    }
    report["warnings"] = build_warnings(report)
    return report


def format_text(report: Dict[str, Any]) -> str:
    lines = []
    s = report["system"]
    ram = "%.1f GiB" % (s["ram_total_mib"] / 1024) if s["ram_total_mib"] else "?"
    lines.append(
        "System : %s %s%s, %s CPUs, %s RAM"
        % (s["os"], s["os_release"], " (WSL)" if s["is_wsl"] else "",
           s["cpu_count"], ram)
    )
    for g in report["gpu"]["devices"]:
        lines.append(
            "GPU %s  : %s, %s/%s MiB used, driver %s, sm %s%s"
            % (g["index"], g["name"], g["vram_used_mib"], g["vram_total_mib"],
               g["driver_version"], g["compute_capability"],
               ", FP8-capable" if g["fp8_capable"] else "")
        )
    o = report["ollama"]
    if o["installed"]:
        state = "running" if o["server_running"] else "not running"
        lines.append(
            "Ollama : %s, server %s at %s" % (o["version"], state, o["server_url"])
        )
        for m in o.get("loaded_models") or []:
            pct = "?" if m["gpu_fraction"] is None else "%d%%" % (m["gpu_fraction"] * 100)
            lines.append(
                "  loaded: %s, %s MiB, %s in VRAM, ctx %s"
                % (m["name"], m["size_mib"], pct, m["context_length"])
            )
        env = {k: v for k, v in o["env_in_this_shell"].items() if v}
        lines.append(
            "  env (this shell): %s"
            % (", ".join("%s=%s" % kv for kv in env.items()) or "none set")
        )
    else:
        lines.append("Ollama : not installed")
    others = [k for k, v in report["other_engines"].items() if v]
    lines.append("Other  : %s" % (", ".join(others) or "none"))
    for w in report["warnings"]:
        lines.append("WARN   : " + w)
    return "\n".join(lines)
