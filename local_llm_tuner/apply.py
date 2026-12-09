"""Write tuned Ollama server settings, with a backup to roll back to.

Ollama reads its KV cache type, flash attention and default context from
environment variables of the server process, so applying settings means
changing where the server gets its environment:

* Windows: user environment variables (registry HKCU\\Environment), which the
  tray app reads when it starts.
* macOS: `launchctl setenv`, which the Ollama app reads when it starts.
* Linux with systemd: a drop-in file for ollama.service. Writing it needs
  root, so without root the commands are printed instead.

Nothing is written without --yes. The values a variable had before the
first apply are kept in a backup file; `rollback` restores them. Ollama must
be restarted afterwards for the settings to take effect.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

from . import tune

BACKUP_DIR = os.path.join(os.path.expanduser("~"), ".local-llm-tuner")
BACKUP_FILE = os.path.join(BACKUP_DIR, "backup.json")
SYSTEMD_DROPIN = "/etc/systemd/system/ollama.service.d/llm-tuner.conf"
MANAGED = [
    "OLLAMA_KV_CACHE_TYPE",
    "OLLAMA_FLASH_ATTENTION",
    "OLLAMA_CONTEXT_LENGTH",
    "OLLAMA_NUM_PARALLEL",
]


class ApplyError(Exception):
    pass


def target_env(kv: str, num_ctx: int) -> Dict[str, Optional[str]]:
    """Every managed variable: value to set, or None to remove it."""
    if kv not in tune.KV_TYPES:
        raise ApplyError("unknown KV type %r (one of %s)" % (kv, ", ".join(tune.KV_TYPES)))
    if num_ctx < 2048:
        raise ApplyError("context %d is too small" % num_ctx)
    env: Dict[str, Optional[str]] = {k: None for k in MANAGED}
    env.update(tune.config_snippets({"kv": kv, "num_ctx": num_ctx}, "")["env"])
    return env


def from_tune_result(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        t = json.load(f)
    rec = t.get("recommendation")
    if not rec:
        raise ApplyError("%s has no recommendation (no KV type fit on the GPU)" % path)
    return rec


def detect_backend() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    if shutil.which("systemctl"):
        r = subprocess.run(["systemctl", "cat", "ollama"], capture_output=True, text=True)
        if r.returncode == 0:
            return "systemd"
    return "shell"


# ------------------------------------------------------------- Backends


def _win_key(write: bool = False):
    import winreg

    access = winreg.KEY_READ | (winreg.KEY_SET_VALUE if write else 0)
    return winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, access)


def _win_broadcast() -> None:
    """Tell running programs (Explorer, the tray app's launcher) env changed."""
    import ctypes

    HWND_BROADCAST, WM_SETTINGCHANGE, SMTO_ABORTIFHUNG = 0xFFFF, 0x1A, 0x2
    ctypes.windll.user32.SendMessageTimeoutW(
        HWND_BROADCAST, WM_SETTINGCHANGE, 0, "Environment", SMTO_ABORTIFHUNG, 2000,
        ctypes.byref(ctypes.c_ulong()),
    )


def read_current(backend: str) -> Dict[str, Optional[str]]:
    cur: Dict[str, Optional[str]] = {k: None for k in MANAGED}
    if backend == "windows":
        import winreg

        with _win_key() as key:
            for k in MANAGED:
                try:
                    cur[k] = str(winreg.QueryValueEx(key, k)[0])
                except OSError:
                    pass
    elif backend == "macos":
        for k in MANAGED:
            r = subprocess.run(["launchctl", "getenv", k], capture_output=True, text=True)
            cur[k] = r.stdout.strip() or None
    elif backend == "systemd":
        r = subprocess.run(
            ["systemctl", "show", "ollama", "--property=Environment"],
            capture_output=True, text=True,
        )
        cur.update(parse_systemd_env(r.stdout, MANAGED))
    else:
        for k in MANAGED:
            cur[k] = os.environ.get(k)
    return cur


def parse_systemd_env(out: str, keys: List[str]) -> Dict[str, Optional[str]]:
    """Values from `systemctl show --property=Environment` output."""
    vals: Dict[str, Optional[str]] = {}
    if "=" not in out:
        return vals
    for item in out.strip().split("=", 1)[1].split():
        item = item.strip('"')
        if "=" in item:
            k, v = item.split("=", 1)
            if k in keys:
                vals[k] = v
    return vals


def systemd_dropin(env: Dict[str, Optional[str]]) -> str:
    lines = ["# written by llm-tuner apply; `llm-tuner rollback` removes it", "[Service]"]
    lines += ['Environment="%s=%s"' % (k, v) for k, v in env.items() if v is not None]
    return "\n".join(lines) + "\n"


def commands_for(backend: str, env: Dict[str, Optional[str]]) -> List[str]:
    """What will be done, as shell commands a person could run themselves."""
    if backend == "windows":
        return [
            ("setx %s %s" % (k, v)) if v is not None
            else ('reg delete HKCU\\Environment /v %s /f' % k)
            for k, v in env.items()
        ]
    if backend == "macos":
        return [
            ("launchctl setenv %s %s" % (k, v)) if v is not None
            else ("launchctl unsetenv %s" % k)
            for k, v in env.items()
        ]
    if backend == "systemd":
        if any(v is not None for v in env.values()):
            body = systemd_dropin(env).rstrip("\n").replace("\n", "\\n")
            write = "printf '%s\\n' | sudo tee %s" % (body, SYSTEMD_DROPIN)
            write = "sudo mkdir -p %s && %s" % (os.path.dirname(SYSTEMD_DROPIN), write)
        else:
            write = "sudo rm -f %s" % SYSTEMD_DROPIN
        return [write, "sudo systemctl daemon-reload", "sudo systemctl restart ollama"]
    return [
        ("export %s=%s" % (k, v)) if v is not None else ("unset %s" % k)
        for k, v in env.items()
    ] + ["# then restart `ollama serve` from this shell"]


def write_env(backend: str, env: Dict[str, Optional[str]]) -> None:
    if backend == "windows":
        import winreg

        with _win_key(write=True) as key:
            for k, v in env.items():
                if v is None:
                    try:
                        winreg.DeleteValue(key, k)
                    except OSError:
                        pass
                else:
                    winreg.SetValueEx(key, k, 0, winreg.REG_SZ, v)
        _win_broadcast()
    elif backend == "macos":
        for k, v in env.items():
            args = ["launchctl", "setenv", k, v] if v is not None else ["launchctl", "unsetenv", k]
            subprocess.run(args, check=True)
    elif backend == "systemd":
        if os.geteuid() != 0:
            raise ApplyError(
                "writing the systemd drop-in needs root; run these yourself:\n  "
                + "\n  ".join(commands_for(backend, env))
            )
        if any(v is not None for v in env.values()):
            os.makedirs(os.path.dirname(SYSTEMD_DROPIN), exist_ok=True)
            with open(SYSTEMD_DROPIN, "w", encoding="utf-8") as f:
                f.write(systemd_dropin(env))
        elif os.path.exists(SYSTEMD_DROPIN):
            os.remove(SYSTEMD_DROPIN)
        subprocess.run(["systemctl", "daemon-reload"], check=True)
    else:
        raise ApplyError(
            "Ollama here is started by hand, not by a service this tool can "
            "configure; run these in the shell that starts `ollama serve`:\n  "
            + "\n  ".join(commands_for(backend, env))
        )


RESTART_HINT = {
    "windows": "Quit Ollama from the tray icon and start it again.",
    "macos": "Quit Ollama from the menu bar and start it again.",
    "systemd": "Run: sudo systemctl restart ollama",
    "shell": "Restart `ollama serve`.",
}


# ------------------------------------------------------------- Commands


def load_backup(path: str = BACKUP_FILE) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def plan_changes(current: Dict[str, Optional[str]], env: Dict[str, Optional[str]]) -> Dict[str, Any]:
    return {k: {"from": current.get(k), "to": v} for k, v in env.items() if current.get(k) != v}


def run_apply(kv: str, num_ctx: int, yes: bool, backend: Optional[str] = None,
              backup_path: str = BACKUP_FILE) -> Dict[str, Any]:
    backend = backend or detect_backend()
    env = target_env(kv, num_ctx)
    current = read_current(backend)
    changes = plan_changes(current, env)
    out = {
        "backend": backend, "kv": kv, "num_ctx": num_ctx, "changes": changes,
        "commands": commands_for(backend, {k: env[k] for k in changes}),
        "applied": False, "restart": RESTART_HINT[backend],
    }
    if not yes or not changes:
        return out
    # Keep the state from before the first apply, so repeated applies can
    # still roll back to what the user originally had.
    new_backup = load_backup(backup_path) is None
    if new_backup:
        os.makedirs(os.path.dirname(backup_path), exist_ok=True)
        with open(backup_path, "w", encoding="utf-8") as f:
            json.dump({"backend": backend, "env": current}, f, indent=2)
    try:
        write_env(backend, {k: env[k] for k in changes})
    except Exception:
        if new_backup:  # nothing was applied: no backup to roll back to
            os.remove(backup_path)
        raise
    out["applied"] = True
    out["backup"] = backup_path
    return out


def run_rollback(yes: bool, backup_path: str = BACKUP_FILE) -> Dict[str, Any]:
    b = load_backup(backup_path)
    if b is None:
        raise ApplyError("no backup at %s: nothing was applied, or it was rolled back" % backup_path)
    backend = b["backend"]
    restore = dict(b["env"])
    if backend == "systemd":
        # Only our drop-in was written; removing it restores the unit's own
        # Environment= lines.
        restore = {k: None for k in MANAGED}
    current = read_current(backend)
    changes = plan_changes(current, restore)
    out = {
        "backend": backend, "changes": changes,
        "commands": commands_for(backend, {k: restore[k] for k in changes}),
        "applied": False, "restart": RESTART_HINT[backend],
    }
    if not yes:
        return out
    if changes:
        write_env(backend, {k: restore[k] for k in changes})
    os.remove(backup_path)
    out["applied"] = True
    return out


def format_text(r: Dict[str, Any], action: str = "apply") -> str:
    lines = []
    if action == "apply":
        lines.append("Target: KV %s, default context %d (%s)" % (r["kv"], r["num_ctx"], r["backend"]))
    else:
        lines.append("Restore settings from before the first apply (%s)" % r["backend"])
    if not r["changes"]:
        lines.append("Nothing to change: the settings are already in place.")
        return "\n".join(lines)
    for k, c in r["changes"].items():
        lines.append("  %s: %s -> %s" % (k, c["from"] or "(unset)", c["to"] or "(unset)"))
    if r["applied"]:
        lines.append("Done." + (" Backup of the previous values: %s" % r["backup"] if r.get("backup") else ""))
        lines.append("Ollama only reads these when it starts. " + r["restart"])
    else:
        lines.append("Dry run, nothing written. Re-run with --yes to write; equivalent commands:")
        lines += ["  " + c for c in r["commands"]]
    return "\n".join(lines)
