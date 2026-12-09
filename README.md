# local-llm-tuner

[![CI](https://github.com/Seungyeopkang/local-llm-tuner/actions/workflows/ci.yml/badge.svg)](https://github.com/Seungyeopkang/local-llm-tuner/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Seungyeopkang/local-llm-tuner)](https://github.com/Seungyeopkang/local-llm-tuner/releases)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Find the largest context your GPU can hold for a local coding-agent model, without breaking its answers.**

An agent skill and a small CLI for [Ollama](https://ollama.com) and [llama.cpp](https://github.com/ggml-org/llama.cpp). It measures on your machine, recommends a setting, and applies it with a backup. Python standard library only, no dependencies.

| qwen2.5-coder:7b on an RTX 4060 8GB | Before | After |
|---|---|---|
| Context the agent gets | 4,096 tokens (longer prompts cut silently) | **32,768 tokens** (model maximum) |
| Model on the GPU | 100% | 100% |
| Generation speed | 53 tok/s | 53 tok/s |
| KV cache setting | f16 (default) | q8_0. q4_0 was tested and **rejected: it breaks this model** |

---

## Quick start

**As an agent skill** (Claude Code shown; [other agents](#install)):

```bash
git clone https://github.com/Seungyeopkang/local-llm-tuner ~/.claude/skills/local-llm-tuner
```

Then ask your agent in plain words:

> I use qwen2.5-coder:7b in Ollama for my coding agent and it keeps forgetting my instructions. Check my setup and tune it for my GPU.

It checks, measures (5–20 minutes), explains the result, and **asks before changing anything**.

**As a CLI:**

```bash
pipx install git+https://github.com/Seungyeopkang/local-llm-tuner
llm-tuner check --model qwen2.5-coder:7b     # seconds: is the agent getting a usable context?
llm-tuner tune qwen2.5-coder:7b --out tune.json   # minutes: measure every KV cache type
llm-tuner apply --from tune.json --yes       # write the recommended settings (backup kept)
```

---

## Why

Coding agents (Claude Code, OpenCode, Aider, Continue, Cline...) send long prompts: system prompt, tool definitions, file contents. On a consumer GPU three things go wrong without any error message:

1. **Silent truncation.** Ollama loads models with a 4,096-token context by default (under 24 GB VRAM). A longer prompt loses its beginning, system prompt and tool definitions included. The model still answers, just badly: it "forgets" your instructions.
2. **CPU spill.** Raise the context too far and part of the model moves to the CPU. It still works, several times slower.
3. **Broken KV cache compression.** Compressing the KV cache (`q8_0`, `q4_0`) buys context, but on some models it wrecks the output. With `q4_0`, `qwen2.5-coder:7b` answers *"What is 2+2?"* with *"Two thousand two two."* The 14B model of the same family is unaffected. No rule of thumb tells you which kind your model is.

The limits depend on your GPU, model, server version and whatever else uses VRAM, so this tool measures them instead of looking them up.

## What it measures

For each KV cache type (`f16`, `q8_0`, `q4_0`):

- the **largest context that keeps the model fully on the GPU**,
- **speed** at that context: generation tok/s, time to first token for a new prompt (cold) and for a follow-up turn (warm),
- a **quality guard** against f16: five facts hidden in a long context, six basic questions, four coding tasks run against test cases.

It recommends the least compressed KV type that reaches your target context. A compressed type is recommended **only if the quality guard shows its answers hold up**.

---

## Results

| GPU | Engine | Model | f16 | q8_0 | q4_0 | Recommended |
|---|---|---|---|---|---|---|
| RTX 4060 8GB | Ollama | qwen2.5-coder:7b | 28K | 32K | 32K, **broken** | **q8_0, 32K**, 53 tok/s |
| RTX 4060 8GB | llama.cpp | qwen2.5-coder:7b | 32K | 32K | 32K, **broken** | **f16, 32K**, 52 tok/s |
| RTX 4060 8GB | Ollama | qwen2.5-coder:14b | does not fit | does not fit | does not fit | — (8 tok/s with CPU spill) |
| RTX 4060 8GB | Ollama | gemma:2b | 8K | 8K | 8K | **f16, 8K** (model max) |
| Tesla T4 16GB | Ollama | qwen2.5-coder:7b | 32K | 32K | 32K, **broken** | **f16, 32K**, 31 tok/s |
| Tesla T4 16GB | Ollama | qwen2.5-coder:14b | 28K | 32K | 32K, ok | **q8_0, 32K**, 13 tok/s |

Context sizes are the largest fully on the GPU, up to the model's maximum (32K for qwen2.5-coder, 8K for gemma:2b).

- **q4_0 breaks qwen2.5-coder:7b on every setup tested** (both engines, both GPUs) but not the 14B model of the same family. Measure each model.
- **More VRAM changes the answer.** On 16 GB, the 7B model needs no compression and the 14B model fits fully.
- **llama.cpp keeps less spare memory than Ollama**, so f16 reaches 32K there.
- **The tool also flags broken models.** llama3-ko 8B failed every basic question even with f16 (it echoes the question: broken chat template), and the tool warns about the model instead of tuning it.

Full tables with VRAM and time to first token: [references/reading-results.md](references/reading-results.md).

### In a real agent task

After applying q8_0 at 32K for qwen2.5-coder:7b, an agent-style request was sent without `num_ctx`, as agents send it: six source files and three tasks, about 20K tokens, with six rules at the start of the system prompt.

| | Default (4K) | Tuned (32K) |
|---|---|---|
| Prompt reaching the model | cut: the rules at the start are lost | all of it |
| Result | did not finish in 10 minutes | finished |
| Recalled a codeword given only in the system prompt | — | yes |
| Reused helpers defined at the top of the first file | — | yes |
| Rules followed | — | 4 of 6 |

Tuning gets the instructions to the model. It does not make a 7B model perfect: in a long context it still drops some rules. Repeating the important rules at the end of the request, and keeping them few, helps.

---

## Install

You need Python 3.9+ and either:

- [Ollama](https://ollama.com/download) on `PATH`, with the model pulled (`ollama pull qwen2.5-coder:7b`), or
- [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) binaries from late 2025 or later (`llama-server` and `llama-fit-params`), with a GGUF file or an installed Ollama model.

### As an agent skill

The repository root is the skill: `SKILL.md` plus the Python package next to it.

| Agent | Install |
|---|---|
| Claude Code | `git clone https://github.com/Seungyeopkang/local-llm-tuner ~/.claude/skills/local-llm-tuner` |
| Google Antigravity | clone into `<project>/.agents/skills/local-llm-tuner` (one project) or `~/.gemini/config/skills/local-llm-tuner` (all projects) |
| Gemini CLI | `gemini skills install https://github.com/Seungyeopkang/local-llm-tuner` |
| Others | clone into the agent's skills folder |

On Windows, `~` is `%USERPROFILE%`, for example `"$env:USERPROFILE\.claude\skills\local-llm-tuner"` in PowerShell.

Tested: in a fresh Claude Code session, a plain request (no skill name) was enough. It found the skill, ran check → tune, and asked before applying. Antigravity followed the same steps. Gemini CLI installed the skill and read it.

### As a CLI

```bash
pipx install git+https://github.com/Seungyeopkang/local-llm-tuner
```

This installs `llm-tuner`. Without installing, `python -m local_llm_tuner` from a clone does the same.

---

## Usage

### 1. Check (seconds)

```bash
llm-tuner check --model qwen2.5-coder:7b
```
```
[FAIL] Default context is 4096 tokens. Agent prompts longer than that are cut silently: ...
[OK] Model is fully in VRAM at this context.
```

Exit code 0 means ready, 1 means issues, 2 means error.

### 2. Tune (5–20 minutes)

Close games and other GPU-heavy apps first: free VRAM is what gets measured.

```bash
llm-tuner tune qwen2.5-coder:7b --out tune.json
```

It runs its own temporary server on a separate port, so your running Ollama and its settings are untouched. It stops at the first KV type that reaches the target.

| Option | Default | |
|---|---|---|
| `--target-ctx N` | 65536, capped at the model max | context your agent needs |
| `--all` | off | measure every KV type instead of stopping early |
| `--kv f16,q8_0` | all three | KV types to try |
| `--margin-mib N` | 300 | VRAM to keep free |
| `--port N` | 11500 (llama.cpp: 11600) | port for the temporary server |

Output, abbreviated:

| KV cache | Max ctx 100% on GPU | Peak VRAM MiB | Decode tok/s | Quality check |
|---|---:|---:|---:|---|
| f16 | 28672 | 6934 | 53.3 | facts 5/5, basics 6/6, code 4/4: ok |
| q8_0 | 32768 | 6328 | 52.8 | facts 5/5, basics 6/6, code 4/4: ok |
| q4_0 | 32768 | 5880 | 53.2 | facts 0/5, basics 4/6, code 0/4: **BROKEN** |

> Recommendation: KV q8_0 with num_ctx 32768 (target reached, model fully on GPU).

How to read every column and verdict: [references/reading-results.md](references/reading-results.md).

### 3. Apply

```bash
llm-tuner apply --from tune.json          # dry run: shows what would change
llm-tuner apply --from tune.json --yes    # writes it and backs up the old values
```

| OS | Where it writes |
|---|---|
| Windows | user environment variables (read by the Ollama tray app) |
| macOS | `launchctl setenv` |
| Linux (systemd) | `/etc/systemd/system/ollama.service.d/llm-tuner.conf` (needs root; otherwise prints the `sudo` commands) |
| Ollama started by hand | prints `export` lines |

Then **restart Ollama** (the output says how) and run `check` again. To set values yourself: `llm-tuner apply --kv q8_0 --ctx 32768 --yes`.

Undo with `llm-tuner rollback` (dry run), then `llm-tuner rollback --yes`.

### llama.cpp

```bash
llm-tuner tune qwen2.5-coder:7b --backend llama.cpp --llama-bin /path/to/llama.cpp
llm-tuner tune ./model.gguf --backend llama.cpp      # llama-server on PATH
```

The model is a `.gguf` file or an installed Ollama model, whose weights are a GGUF file. The fit comes from llama.cpp's own memory projection (`llama-fit-params`), which loads nothing, so the search takes seconds. The result is a `llama-server` command line to start it with. llama-server has no 4K trap: by default it sizes the context to free VRAM. But it may shrink the context or move layers to the CPU when other apps use VRAM, so the command pins both.

### Other commands

| Command | What it does |
|---|---|
| `llm-tuner probe` | GPU, VRAM, RAM, Ollama version, current `OLLAMA_*` settings |
| `llm-tuner quality <model> --ctx 16384` | longer quality comparison against f16, answers side by side |
| `llm-tuner bench <model>` | speed of the running server at given prompt sizes |

Every command takes `--json`.

---

## How the quality guard decides

Every KV type is tested at the same long context and compared with f16:

- **Planted facts:** five facts hidden in filler code, asked for one by one.
- **Basic questions:** 2+2, 7×8, the capital of France, and so on.
- **Coding tasks:** four small functions, run against test cases in an isolated Python process with a time limit.

A check counts only where f16 itself does well. A clear drop on any check marks the type **BROKEN**, and it is never recommended. If no check can judge (the model fails them even with f16), the type is reported as unverified and not recommended either.

## Limits

- Ollama and llama.cpp's `llama-server` only (not LM Studio or vLLM). `check`, `apply` and `quality` work with Ollama only.
- VRAM numbers need an NVIDIA GPU with `nvidia-smi`. Without one, the fit still comes from Ollama's own report. AMD and Apple Silicon are untested.
- The quality guard catches broken output, not small accuracy losses in real coding work.
- Results hold for the VRAM free at measurement time.

Tested on Windows 10 and Ubuntu 24.04 (WSL2) with an RTX 4060 8GB (Ollama 0.7.0 and 0.40.21, llama.cpp b13098), and on a Colab Tesla T4 16GB. CI runs on Windows, macOS and Linux.

## Share your results

[notebooks/cloud_tune.ipynb](notebooks/cloud_tune.ipynb) runs `tune` on Google Colab's or Kaggle's free T4: open it there, choose a GPU runtime, and run all cells. The T4 rows above came from it. Results from other GPUs are welcome as a GitHub issue; attach the JSON it saves.

## Development

```bash
python -m unittest discover -s tests -t .
```

## License

[MIT](LICENSE)
