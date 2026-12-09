---
name: local-llm-tuner
description: Measure and tune a local Ollama or llama.cpp (llama-server) setup for coding agents on the user's own GPU. Finds the largest context that stays fully on the GPU for each KV cache type (f16, q8_0, q4_0), checks that quantized KV does not break the model's answers, catches silent prompt truncation from Ollama's 4096-token default, and writes the settings with a backup. Use when the user runs a coding agent (Claude Code, OpenCode, Aider, Continue, Cline...) against Ollama or llama-server, asks how to set num_ctx, OLLAMA_CONTEXT_LENGTH, OLLAMA_KV_CACHE_TYPE or llama-server's -c/-ctk/-ngl, says a local model forgets instructions, ignores the system prompt, answers off-topic or got slow with long prompts, or wants the best context size for their VRAM.
license: MIT
compatibility: Python 3.9+ (standard library only) and Ollama on PATH (tested with 0.7.0 and 0.40.21), or llama.cpp binaries with llama-fit-params (tested with b13098). VRAM numbers need an NVIDIA GPU with nvidia-smi; without one the GPU fit still comes from Ollama's own report. Tested on Windows 10, Ubuntu 24.04 (WSL2) and Colab (Tesla T4).
---

# local-llm-tuner

Coding agents send long prompts: a system prompt, tool definitions and file
contents easily pass 10K tokens. Three things go wrong on a consumer GPU, all
without an error message:

1. **Truncation.** Ollama loads models with a 4096-token context by default
   (under 24 GB VRAM) and drops the start of a longer prompt: the system
   prompt and tool definitions vanish, and the model still answers, badly.
2. **CPU spill.** Too large a context pushes part of the model to the CPU,
   several times slower.
3. **Broken KV compression.** q8_0/q4_0 KV cache buys context, but breaks
   some models: qwen2.5-coder:7b with q4_0 answers "What is 2+2?" with
   "Two thousand two two.", while qwen2.5-coder:14b is unaffected.

This skill measures all three on the user's machine and recommends the
largest safe setting. Every number comes from the user's own GPU, model and
server version. Do not substitute numbers from memory or from the web.

## Running the tool

The Python package sits next to this file. Run it **from this skill's
directory**:

```
python -m local_llm_tuner <command> ...
```

Use `python3` on Linux and macOS, `python` or `py` on Windows. If the user
installed it with pipx, `llm-tuner <command>` is the same. Every command
takes `--json`; prefer it when you will parse the output.

## Which path

- **Ollama** (the usual case): steps 1 → 4 below.
- **llama.cpp's `llama-server`**: skip to [llama.cpp](#llamacpp).
- **Not sure:** run `probe`. It shows whether Ollama is installed and running.
- **LM Studio, vLLM or others:** not supported. Say so instead of guessing.

## 1. Check (seconds)

```
python -m local_llm_tuner probe
python -m local_llm_tuner check --model <model>
```

`probe` lists the GPU, RAM, Ollama version and current `OLLAMA_*` settings.
`check` loads the model the way an agent does (no `num_ctx` sent) and reports
`[OK]`, `[WARN]` or `[FAIL]` for: the context the server really uses, whether
the model is fully in VRAM, and other models holding the GPU. Exit code 0 =
ready, 1 = issues, 2 = error (Ollama not running, model missing).

If everything is OK and the user only asked whether the setup is fine, report
that and stop. If they asked for the best setting, go on to step 2.

## 2. Tune (5–20 minutes per model)

Before starting, tell the user it takes a while and ask them to **close games
and other GPU-heavy apps**: free VRAM is what gets measured. The tool warns
when more than 2 GB is in use at idle.

```
python -m local_llm_tuner tune <model> --out tune.json
```

It starts its own temporary `ollama serve` on port 11500 for each KV type, so
the user's running Ollama and its settings are untouched. Per KV type it
finds the largest context fully on the GPU, measures speed there, and runs
the quality guard. It stops at the first KV type (f16 → q8_0 → q4_0) that
reaches the target (default 64K, capped at the model's maximum).

| Option | Use |
|---|---|
| `--target-ctx 32768` | the context the user's agent needs |
| `--all` | compare every KV type instead of stopping early |
| `--kv f16,q8_0` | limit the KV types |
| `--margin-mib 300` | VRAM to keep free |
| `--port N` | if 11500 is busy |

Run it in the background if your environment allows, and report when it
finishes. Keep `tune.json`: `apply` reads it.

## 3. Read and report the result

The output has one row per KV type (max context fully on GPU, peak VRAM,
decode speed, cold and warm time to first token, quality check) and a
**Recommendation** line: KV type plus `num_ctx`, and whether the target was
reached. Explanations of every column and verdict:
[references/reading-results.md](references/reading-results.md).

Report to the user in a few lines:

- before → after context (for example 4096 → 32768) and that the model stays
  fully on the GPU, with the speed;
- the recommended KV type, and any type rejected as BROKEN, in plain words
  ("q4_0 made the model's answers wrong, so it is excluded");
- any warning the output printed (other apps holding VRAM, a broken chat
  template, target not reached).

The recommendation already follows these rules. Do not override them:

- A quantized KV type is recommended **only if the quality guard showed its
  answers hold up**. BROKEN and Unverified types are never recommended.
- If no setting reaches the target, the largest verified context fully on
  the GPU is recommended, and the output says where the CPU spill begins.

Cases worth saying out loud:

- **Nothing fits fully on the GPU, even at 4K** (for example a 14B model on
  8 GB): no setting fixes that. Suggest a smaller model or a smaller weight
  quantization, and mention that the model then runs mostly on the CPU.
- **The model fails basic questions even with f16:** the model or its chat
  template is broken. Tuning will not help; suggest another model build.

## 4. Apply (ask first)

Applying changes persistent settings of the user's Ollama server. Show the
dry run, explain what changes, and **get an explicit yes before `--yes`**.

```
python -m local_llm_tuner apply --from tune.json          # dry run
python -m local_llm_tuner apply --from tune.json --yes    # write
```

| Where Ollama runs | What apply does |
|---|---|
| Windows | sets user environment variables (the tray app reads them at start) |
| macOS | `launchctl setenv` |
| Linux, systemd | writes `/etc/systemd/system/ollama.service.d/llm-tuner.conf`; without root, prints the `sudo` commands for the user to run |
| Started by hand | prints `export` lines |

The values from before the first apply are saved to
`~/.local-llm-tuner/backup.json`. Ollama reads these settings only at
startup: tell the user to **restart Ollama** (the output says how), then run
`check` again to confirm the new context is in effect.

Undo: `python -m local_llm_tuner rollback` (dry run), then with `--yes`,
again after asking.

The KV cache type is server-wide. The context can instead be set per model
(the output includes a two-line Modelfile) or per request with the agent's
own `num_ctx` option, which overrides the server default.

## llama.cpp

If the user runs `llama-server` rather than Ollama:

```
python -m local_llm_tuner tune <model.gguf or Ollama model name> --backend llama.cpp --llama-bin <folder with llama-server>
```

- `--llama-bin` can be left out when `llama-server` is on PATH or
  `LLAMA_CPP_BIN` is set. `llama-fit-params` must sit next to it (releases
  from late 2025 on).
- An installed Ollama model name works too: its GGUF file is used directly.
- The fit search uses llama.cpp's own memory projection and takes seconds.
  Speed and the quality guard then load the model once per KV type.
- The result is a `llama-server` command line to give the user. There is
  nothing to `apply`, and `check` and `quality` are Ollama only.

llama-server sizes the context and GPU layers to free VRAM by itself, so it
has no 4096-token trap. Its risk is a quietly smaller context, or layers on
the CPU, when other apps hold VRAM. The recommended command pins both
(`-c N -ngl all`).

## Optional: deeper quality comparison

```
python -m local_llm_tuner quality <model> --ctx 16384
```

Plants 10 facts in a long context, asks basic questions and coding tasks, and
compares open answers with f16, using an f16 rerun as the noise floor. Use it
when the user doubts a recommendation or wants evidence for a KV type marked
Unverified. Takes 5–15 minutes; Ollama only.

## Safety

- `probe`, `check`, `tune` and `quality` change no settings. `tune` and
  `quality` load models into VRAM (and unload them) on a temporary server on
  a separate port.
- `apply` and `rollback` write nothing without `--yes`. Ask before using it,
  every time.
- The coding-task check runs the model's generated code in a separate,
  isolated Python process in a temporary directory, with a time limit. The
  tasks are plain functions with no I/O.
- Never tell the user that q4_0 "is fine for most models" without measuring:
  the breakage is model-specific.

## Problems

[references/troubleshooting.md](references/troubleshooting.md) covers: port
busy, model spilling to the CPU even at 4K, results that change between
runs, `check` still reporting 4096 after apply, no NVIDIA GPU, and Ollama
versions.
