# local-llm-tuner

**Find the largest context your GPU can hold for a local coding-agent model, without breaking its answers.**

An agent skill and a small CLI for [Ollama](https://ollama.com) and [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`. It measures on your own machine, per KV cache type (`f16`, `q8_0`, `q4_0`):

- the largest context that keeps the model **fully on the GPU**,
- speed at that context (decode tok/s, cold and warm time to first token),
- whether the KV type **breaks the model's answers** (planted facts, basic questions, coding tasks run against tests),

then recommends a setting and writes it for you, with a backup.

Python 3.9+, standard library only. No dependencies.

---

## Why

Coding agents (Claude Code, OpenCode, Aider, Continue, Cline...) send long prompts: system prompt, tool definitions, file contents. Three traps on a consumer GPU:

1. **Silent truncation.** Ollama loads models with a **4096-token context** by default (under 24 GB VRAM). A longer prompt loses its beginning, system prompt and tool definitions included, with no error. The model still answers, just badly.
2. **CPU spill.** Raise the context too far and part of the model moves to the CPU. It keeps working, several times slower.
3. **Broken KV quantization.** Compressing the KV cache buys context, but on some models it wrecks the output. On an RTX 4060, `qwen2.5-coder:7b` with `OLLAMA_KV_CACHE_TYPE=q4_0` answers *"What is 2+2?"* with *"Two thousand two two."*, while `qwen2.5-coder:14b` (same family) and `llama3-ko 8B` with the same setting answer exactly as with f16. Guides that say "q4_0 is fine" can't know which kind your model is.

The limits depend on your GPU, model, Ollama version and whatever else uses VRAM, so they are measured, not looked up.

## Example result (RTX 4060 8GB, Ollama 0.40.21)

```
| KV cache | Max ctx 100% on GPU | Peak VRAM MiB | Decode tok/s | ... | Quality check |
|---|---:|---:|---:|---|---|
| f16  | 28672 | 6934 | 53.3 | ... | facts 5/5, basics 6/6, code 4/4: ok |
| q8_0 | 32768 | 6328 | 52.8 | ... | facts 5/5, basics 6/6, code 4/4: ok |
| q4_0 | 32768 | 5880 | 53.2 | ... | facts 0/5, basics 4/6, code 0/4: BROKEN |
BROKEN: with KV q4_0 this model answered clearly worse than with f16 (...); it is never recommended.

Recommendation: KV q8_0 with num_ctx 32768 (target reached, model fully on GPU).
```

| Model | Default | After tuning |
|---|---|---|
| qwen2.5-coder:7b | 4K context | **q8_0, 32K** (model max) fully on GPU, 53 tok/s. q4_0 rejected as broken. |
| gemma:2b | 4K | f16, 8K (model max) |
| llama3-ko 8B | 4K | q8_0, 8K, plus a warning: the model fails basic questions even with f16 (broken chat template) |
| qwen2.5-coder:14b | — | doesn't fit in 8 GB at any setting (49–67% on GPU, 8 tok/s) |

### On a 16 GB GPU (Colab T4, free)

Run with [the cloud notebook](notebooks/cloud_tune.ipynb):

| Model | f16 | q8_0 | q4_0 | Recommendation |
|---|---|---|---|---|
| qwen2.5-coder:7b | 32K, 6451 MiB | 32K, 5615 MiB | 32K, **BROKEN** (2+2 → "2222", code 0/4) | **f16, 32K**, 31 tok/s |
| qwen2.5-coder:14b | 28K, 13811 MiB | 32K, 11769 MiB | 32K, ok (facts 5/5, code 4/4) | **q8_0, 32K**, 13 tok/s |

The 14B model that does not fit on 8 GB runs fully on the GPU at its maximum context here. q4_0 breaks the 7B model on every setup tested (RTX 4060 with Ollama and with llama.cpp, T4 with Ollama) but not the 14B model of the same family.

More: [references/reading-results.md](references/reading-results.md).

### In a real agent-style task

After applying the recommendation (q8_0, 32K) for qwen2.5-coder:7b, an agent-style request was sent the way agents send it, without `num_ctx`: six real source files and three tasks, about 20K tokens, with six rules at the very start of the system prompt.

| | Default (4096) | Tuned (q8_0, 32K) |
|---|---|---|
| Prompt reaching the model | cut to 4096 tokens: the start, with the rules, is lost | all of it |
| Result | did not finish within 10 minutes; stopped | finished |
| Codeword stated only in the system prompt | — | answered correctly |
| New code reusing helpers defined at the top of the first file | — | yes |
| System-prompt rules followed | — | 4 of 6 (wrote English instead of Korean, left out the closing line) |

Tuning fixes the truncation: the instructions now reach the model. It does not make a 7B model perfect. In a long context it still drops some rules. Two things help:

- repeat the rules that matter most at the end of the request, not only in the system prompt;
- keep the number of rules small.

A bigger model (14B) would follow rules better, but on an 8 GB GPU it does not fit and runs several times slower.

### Same model on llama.cpp

`llama-server` (build b13098, CUDA) with the same GGUF file Ollama uses:

| KV | Max ctx on GPU | Peak VRAM | Decode | Quality |
|---|---:|---:|---:|---|
| f16 | 32K | 7116 MiB | 52 tok/s | ok → **recommended** |
| q8_0 | 32K | 6287 MiB | 51 tok/s | ok |
| q4_0 | 32K | 5839 MiB | 51 tok/s | **BROKEN** (facts 0/5, code 0/4) |

q4_0 breaks this model on llama.cpp too, so the breakage comes from the model and the inference engine, not from Ollama. llama.cpp needs less spare memory than Ollama: f16 already fits the model's full 32K. Its default settings size the context and GPU layers to fit free VRAM on their own, so it does not have Ollama's 4096-token trap; it can instead pick a smaller context or move layers to the CPU when other apps hold VRAM.

---

## Install

You need Python 3.9+ and one of:

- [Ollama](https://ollama.com/download) on `PATH`, with the model pulled (`ollama pull qwen2.5-coder:7b`);
- [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) binaries (`llama-server` and `llama-fit-params`, releases from late 2025 on) and a GGUF file or an installed Ollama model.

### As an agent skill

The repository root is the skill (`SKILL.md` plus the Python package next to it). Clone it into your agent's skills folder:

```bash
# Claude Code (personal skills)
git clone https://github.com/Seungyeopkang/local-llm-tuner ~/.claude/skills/local-llm-tuner
```

```powershell
# Windows
git clone https://github.com/Seungyeopkang/local-llm-tuner "$env:USERPROFILE\.claude\skills\local-llm-tuner"
```

Other agents that read `SKILL.md` skills:

| Agent | Install |
|---|---|
| Google Antigravity | clone into `<project>/.agents/skills/local-llm-tuner` (that project only) or `~/.gemini/config/skills/local-llm-tuner` (all projects) |
| Gemini CLI | `gemini skills install https://github.com/Seungyeopkang/local-llm-tuner` (add `--scope workspace` for the current folder only) |
| Others | clone into the agent's skills directory |

Tested: Claude Code finds the skill from a plain request and follows check → tune → ask before apply; Antigravity loads it from `.agents/skills` and follows the same steps; Gemini CLI installs it and reads its description.

### As a CLI

```bash
pipx install git+https://github.com/Seungyeopkang/local-llm-tuner
# or, from a clone:  pip install .
```

This installs the `llm-tuner` command. Without installing, `python -m local_llm_tuner` from the repository root does the same.

---

## Usage

### With an agent

Ask in plain words; the skill is picked up from what you describe:

> I use qwen2.5-coder:7b in Ollama as the backend for my coding agent. It keeps forgetting my instructions. Can you check my setup and tune it?

> What context size and KV cache type should I use for my GPU?

The agent runs `check`, then `tune` (it tells you this takes 5–20 minutes and asks you to close games and other GPU apps), explains the result, and **asks before applying anything**.

### With the CLI

**1. Check (seconds).** Is the agent getting a usable context?

```bash
llm-tuner check --model qwen2.5-coder:7b
```
```
[FAIL] Default context is 4096 tokens. Agent prompts longer than that are cut silently: ...
[OK] Model is fully in VRAM at this context.
```

Exit code: 0 ready, 1 issues, 2 error.

**2. Tune (5–20 minutes).** Close GPU-heavy apps first.

```bash
llm-tuner tune qwen2.5-coder:7b --out tune.json
```

It runs its own temporary `ollama serve` on port 11500 per KV type, so your running Ollama and its settings are untouched. It stops at the first KV type that reaches the target context.

| Option | Default | |
|---|---|---|
| `--target-ctx N` | 65536, capped at the model max | context your agent needs |
| `--all` | off | measure every KV type instead of stopping early |
| `--kv f16,q8_0` | all three | KV types to try |
| `--margin-mib N` | 300 | VRAM to keep free |
| `--port N` | 11500 | port for the temporary server |

**3. Apply.** Dry run first, then write with `--yes`:

```bash
llm-tuner apply --from tune.json          # shows what would change
llm-tuner apply --from tune.json --yes    # writes it, backs up the old values
```

| OS | Where it writes |
|---|---|
| Windows | user environment variables (read by the Ollama tray app) |
| macOS | `launchctl setenv` |
| Linux (systemd) | `/etc/systemd/system/ollama.service.d/llm-tuner.conf` (needs root; otherwise prints the `sudo` commands) |
| Ollama started by hand | prints `export` lines |

Then **restart Ollama** (the output says how) and run `check` again. Set a value by hand instead: `llm-tuner apply --kv q8_0 --ctx 32768 --yes`.

**Undo:**

```bash
llm-tuner rollback          # dry run
llm-tuner rollback --yes    # restore the values from before the first apply
```

**llama.cpp**

```bash
llm-tuner tune qwen2.5-coder:7b --backend llama.cpp --llama-bin /path/to/llama.cpp/bin
llm-tuner tune ./model.gguf --backend llama.cpp      # llama-server on PATH
```

The model is a `.gguf` file or the name of an installed Ollama model (its weights are a GGUF file in Ollama's store). Whether a context fits fully on the GPU comes from llama.cpp's own memory projection (`llama-fit-params`), which loads no weights, so the search takes seconds; the model is then loaded once per KV type for speed and quality. The result is a `llama-server` command line to start it with; there is nothing to `apply`.

**Other commands**

| Command | What it does |
|---|---|
| `llm-tuner probe` | GPU, VRAM, RAM, Ollama version, current `OLLAMA_*` settings |
| `llm-tuner quality <model> --ctx 16384` | longer quality comparison of KV types against f16, with answers side by side |
| `llm-tuner bench <model>` | speed of the running server at given prompt sizes |

Every command takes `--json`.

---

## How the quality guard decides

Every KV type is tested at the same long context against the f16 reference:

- **Planted facts:** five facts hidden in filler code; ask for each.
- **Basic questions:** 2+2, 7×8, capital of France and so on.
- **Coding tasks:** four small functions, run against test cases in an isolated Python process with a time limit.

A check counts only if f16 itself does well on it. A clear drop on any check marks the KV type **BROKEN**. A quantized KV type is recommended **only when shown to hold up**; if nothing can judge it (the model fails every check even with f16), it is reported as unverified and not recommended.

## Limits

- Ollama and llama.cpp's `llama-server` only (not LM Studio or vLLM). `check`, `apply` and `quality` are Ollama only.
- VRAM numbers need an NVIDIA GPU with `nvidia-smi`. Without one, the GPU fit still comes from Ollama's own report. AMD and Apple Silicon are untested.
- The quality checks are a proxy: they catch broken output, not small accuracy losses on real coding work.
- Results hold for the free VRAM at measurement time.

Tested on Windows 10 and Ubuntu 24.04 (WSL2) with an RTX 4060 8GB, Ollama 0.7.0 and 0.40.21, llama.cpp b13098; and on Google Colab's Tesla T4 16GB with the current Ollama.

## Measure on a free cloud GPU

[notebooks/cloud_tune.ipynb](notebooks/cloud_tune.ipynb) runs `tune` on Google Colab's or Kaggle's free T4 (16 GB): open it there, pick a GPU runtime, run all cells. It saves the results as JSON (the T4 table above came from it); results from GPUs not listed here are welcome as an issue.

## Development

```bash
python -m unittest discover -s tests -t .
```

## License

MIT
