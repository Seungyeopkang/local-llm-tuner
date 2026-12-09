---
name: local-llm-tuner
description: Measure and tune a local Ollama or llama.cpp (llama-server) setup for coding agents on the user's own GPU. Finds the largest context that stays fully on the GPU for each KV cache type (f16, q8_0, q4_0), checks that quantized KV does not break the model's answers, catches silent prompt truncation from Ollama's 4096-token default, and writes the settings with a backup. Use when the user runs a coding agent (Claude Code, OpenCode, Aider, Continue, Cline...) against Ollama or llama-server, asks how to set num_ctx, OLLAMA_CONTEXT_LENGTH, OLLAMA_KV_CACHE_TYPE or llama-server's -c/-ctk/-ngl, says a local model forgets instructions, ignores the system prompt, answers off-topic or got slow with long prompts, or wants the best context size for their VRAM.
license: MIT
compatibility: Python 3.9+ (standard library only) and Ollama on PATH (tested with 0.7.0 and 0.40.21), or llama.cpp binaries with llama-fit-params (tested with b13098). VRAM numbers need an NVIDIA GPU with nvidia-smi; without one the GPU fit still comes from Ollama's own report. Tested on Windows 10 and Ubuntu 24.04 (WSL2) with an RTX 4060 8GB.
---

# local-llm-tuner

Coding agents send long prompts: a system prompt, tool definitions, and file
contents easily pass 10K tokens. Ollama loads models with a 4096-token
context by default (under 24 GB VRAM) and, when a prompt is longer, **drops
the start of it silently**: the system prompt and tool definitions vanish and
the model still answers, just badly. Raising the context costs VRAM; once the
model no longer fits on the GPU it spills to the CPU and gets several times
slower. Compressing the KV cache (q8_0, q4_0) buys context, but on some
models it breaks the answers: qwen2.5-coder:7b with q4_0 answers "What is
2+2?" with "Two thousand two two."

This skill measures all of that on the user's machine and recommends the
largest safe setting. Every number comes from the user's own GPU, model and
Ollama version; nothing is looked up.

## Running the tool

The Python package sits next to this file. From this skill's directory:

```
python -m local_llm_tuner <command> ...
```

(`python3` on Linux and macOS. If the user installed it with `pipx install .`,
`llm-tuner <command>` is the same.) Every command takes `--json` for
machine-readable output; prefer it when you will parse results.

## Workflow

### 1. Check readiness (seconds)

```
python -m local_llm_tuner probe
python -m local_llm_tuner check --model <model>
```

`probe` lists the GPU, RAM, Ollama version and current `OLLAMA_*` settings.
`check` loads the model the way an agent does (no num_ctx sent) and reports
`[OK]`, `[WARN]` or `[FAIL]` for: the context the server actually uses,
whether the model sits fully in VRAM, and other models occupying the GPU.
Exit code 0 = ready, 1 = issues, 2 = error (Ollama not running, model
missing).

If `check` is all OK and the user only wanted to know, stop here.

### 2. Tune (5–20 minutes per model)

Before starting, tell the user it takes a while and ask them to **close games
and other GPU-heavy apps**: free VRAM is what is being measured. The tool
warns if more than 2 GB is in use at idle.

```
python -m local_llm_tuner tune <model> --out tune.json
```

It starts its own temporary `ollama serve` on port 11500 for each KV type,
so the user's running Ollama and its settings are not touched. Per KV type it
binary-searches the context ladder (4K…128K, then 4K steps between the last
fit and the first miss), measures speed at that context, and runs the
quality guard. It stops at the first KV type (f16 → q8_0 → q4_0) that reaches
the target context (default 64K, capped at the model's maximum); add `--all`
to compare every type.

Useful options: `--target-ctx 32768` (what the agent needs), `--kv f16,q8_0`,
`--margin-mib 300` (VRAM kept free), `--port` if 11500 is busy. Run it in the
background if your environment allows and report when it finishes.

### 3. Read the result

The table has one row per KV type: max context fully on GPU, peak VRAM,
decode speed, cold/warm time-to-first-token, and the quality check. The
**Recommendation** line is the answer: KV type plus `num_ctx`, and whether
the target context was reached.

How to explain it to the user, and what every verdict means:
[references/reading-results.md](references/reading-results.md).

Key rules the recommendation already follows (do not override them):

- A quantized KV type is recommended **only if the quality guard showed its
  answers hold up**. BROKEN types are never recommended, and neither are
  "Unverified" ones.
- If no setting reaches the target, the largest verified context that fits
  fully on the GPU is recommended, and the output says above which size the
  model spills to the CPU.

### 4. Apply (asks the user first)

Applying changes persistent settings of the user's Ollama server. Show the
dry run, explain the change, and **get an explicit yes before `--yes`**.

```
python -m local_llm_tuner apply --from tune.json          # dry run
python -m local_llm_tuner apply --from tune.json --yes    # write
```

- Windows: user environment variables (the tray app reads them at start).
- macOS: `launchctl setenv`.
- Linux with systemd: a drop-in at
  `/etc/systemd/system/ollama.service.d/llm-tuner.conf`; needs root, so
  without it the tool prints the exact `sudo` commands for the user to run.
- Ollama started by hand: prints `export` lines.

The values from before the first apply are saved to
`~/.local-llm-tuner/backup.json`. Ollama only reads these settings at
startup: the user must restart it (the output says how). Then run `check`
again to confirm the new context is in effect.

To undo: `python -m local_llm_tuner rollback` (dry run), then `--yes`.

The KV cache type is server-wide; the context can also be set per model
instead (the output includes a two-line Modelfile) or per request with the
agent's own `num_ctx` option, which overrides the server default.

### llama.cpp instead of Ollama

If the user runs `llama-server` rather than Ollama:

```
python -m local_llm_tuner tune <model.gguf or Ollama model name> --backend llama.cpp --llama-bin <folder with llama-server>
```

`--llama-bin` can be left out when `llama-server` is on PATH or
`LLAMA_CPP_BIN` is set; `llama-fit-params` must sit next to it (llama.cpp
releases from late 2025 on). An installed Ollama model name works too: its
GGUF file is used directly. The context search uses llama.cpp's own memory
projection and takes seconds; speed and the quality guard then load the
model once per KV type. The result is a `llama-server` command line to give
the user; `check`, `apply` and `quality` do not apply to llama.cpp.

llama-server's defaults size the context and GPU layers to free VRAM by
themselves (`--fit`), so there is no 4096-token trap; the risk there is a
quietly smaller context or layers on the CPU when other apps hold VRAM. The
recommended command pins both (`-c N -ngl all`).

### 5. Optional: deeper quality comparison

```
python -m local_llm_tuner quality <model> --ctx 16384
```

Plants 10 facts in a long context and asks for them, asks basic questions and
coding tasks, and compares open answers word-for-word with f16 (with an f16
rerun as the noise floor). Use it when the user doubts a recommendation or
wants evidence for a KV type marked Unverified. Takes 5–15 minutes.

## Safety

- `probe`, `check`, `tune`, `quality` change no settings. `tune` and
  `quality` load models into VRAM (they unload afterwards) and run a temporary
  server on a separate port.
- `apply` and `rollback` write nothing without `--yes`; ask before using it.
- The coding-task check runs the model's generated code in a separate,
  isolated Python process in a temporary directory with a time limit. The
  tasks are plain functions with no I/O.
- Never tell the user q4_0 is "fine for most models" without measuring: the
  breakage is model-specific.

## Problems

[references/troubleshooting.md](references/troubleshooting.md) covers: port
busy, model spilling to CPU even at 4K, results that change between runs,
`check` still reporting 4096 after apply, no NVIDIA GPU, and Ollama versions.
