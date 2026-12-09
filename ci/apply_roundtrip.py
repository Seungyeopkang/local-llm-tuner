"""apply -> verify -> rollback -> verify, for real, on a throwaway CI machine.

Writes the actual Ollama server settings of this machine (user environment
on Windows, launchctl on macOS, the systemd drop-in on Linux; run as root
there). Never run it on a machine you care about.
"""

import os
import subprocess
import sys

from local_llm_tuner import apply

CLI = [sys.executable, "-m", "local_llm_tuner"]


def run(*args, expect=0):
    r = subprocess.run(CLI + list(args), capture_output=True, text=True)
    print("$ llm-tuner %s  (exit %d)\n%s%s" % (" ".join(args), r.returncode, r.stdout, r.stderr))
    assert r.returncode == expect, "exit %d, expected %d" % (r.returncode, expect)
    return r


def main():
    backend = apply.detect_backend()
    print("backend:", backend)
    expected_backend = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "systemd")
    assert backend == expected_backend, backend
    before = apply.read_current(backend)
    print("before:", before)
    assert not os.path.exists(apply.BACKUP_FILE), "a backup already exists"

    run("apply", "--kv", "q8_0", "--ctx", "24576")  # dry run
    assert apply.read_current(backend) == before, "dry run changed settings"

    run("apply", "--kv", "q8_0", "--ctx", "24576", "--yes")
    cur = apply.read_current(backend)
    print("after apply:", cur)
    assert cur["OLLAMA_KV_CACHE_TYPE"] == "q8_0"
    assert cur["OLLAMA_FLASH_ATTENTION"] == "1"
    assert cur["OLLAMA_CONTEXT_LENGTH"] == "24576"
    assert cur["OLLAMA_NUM_PARALLEL"] == "1"
    if backend == "systemd":
        assert os.path.exists(apply.SYSTEMD_DROPIN)

    # A second apply must keep the original values in the backup.
    run("apply", "--kv", "f16", "--ctx", "8192", "--yes")
    cur = apply.read_current(backend)
    assert cur["OLLAMA_KV_CACHE_TYPE"] is None and cur["OLLAMA_CONTEXT_LENGTH"] == "8192", cur

    run("rollback")  # dry run
    run("rollback", "--yes")
    after = apply.read_current(backend)
    print("after rollback:", after)
    assert after == before, (after, before)
    assert not os.path.exists(apply.BACKUP_FILE)
    if backend == "systemd":
        assert not os.path.exists(apply.SYSTEMD_DROPIN)
    run("rollback", "--yes", expect=2)  # nothing left to roll back
    print("OK")


if __name__ == "__main__":
    main()
