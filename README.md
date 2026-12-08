# local-llm-tuner

**An AI Agent Skill & lightweight CLI for benchmarking and auto-tuning local LLM serving (`Ollama`, `llama.cpp`, `vLLM`) on your GPU.**

Stop guessing KV cache quantization, context length, or offload flags. `local-llm-tuner` probes your hardware, runs realistic serving workloads (including long-context prefix caching for coding agents), measures **TTFT**, **TPOT**, **throughput**, and **Peak VRAM**, and generates optimal launch configurations.

---

## Why `local-llm-tuner`?

Running local LLMs on consumer GPUs (8GB–24GB VRAM)—especially as a backend for coding agents (Claude Code, Cursor, Codex, Antigravity)—hits two painful bottlenecks:
1. **Silent VRAM OOM / CPU fallback** when context length grows (`8K` → `32K`).
2. **Slow Time-to-First-Token (TTFT)** on repeated system prompts when prefix caching or KV cache quantization isn't tuned.

Existing tools focus on single-engine load testing (`GuideLLM`, `llama-bench`) or static advice. `local-llm-tuner` bridges **hardware probing + real API benchmarking + agent-driven tuning** across `Ollama`, `llama.cpp`, and `vLLM`.

---

## Key Features (Planned)

- **Hardware & Runtime Probe**: Automatically detects GPU model, VRAM, compute capability (e.g., Ada `sm_89` FP8 support), system RAM, and installed serving backends.
- **Agent-Realistic Workload Benchmark**:
  - Measures **TTFT**, **TPOT (tok/s)**, **Total Latency**, and **Peak VRAM** via OpenAI-compatible endpoints.
  - Tests **Cold vs. Warm Prefix Cache** (simulating repeated coding-agent system prompts).
- **KV Cache & Memory Auto-Tuning**:
  - **Ollama**: `OLLAMA_FLASH_ATTENTION`, `OLLAMA_KV_CACHE_TYPE` (`f16` / `q8_0` / `q4_0`), `num_ctx`, `num_gpu`.
  - **llama.cpp**: `-fa`, `-ctk` / `-ctv`, `-ngl`, `-c`, `-cb`, prompt cache tuning.
  - **vLLM**: `--enable-prefix-caching`, `--enable-chunked-prefill`, `--kv-cache-dtype fp8`, `--gpu-memory-utilization`, `--max-model-len`.
- **Standard Agent Skill (`SKILL.md`)**: Works out-of-the-box with Claude Code, Codex, Cursor, and Antigravity.

---

## Benchmark Preview (RTX 4060 8GB)

> *Real measured results coming in `v0.1` (Qwen2.5-Coder 7B / 3B on RTX 4060 8GB).*

| Backend & Config | Context | Peak VRAM | Cold TTFT | Warm TTFT | Decode (tok/s) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Default (FP16 KV) | 16K | TBD | TBD | TBD | TBD | Baseline |
| Tuned (FA + Q8_0 KV + Prefix Cache) | 16K | TBD | TBD | TBD | TBD | Tuned |

---

## Roadmap

- [ ] **v0.1**: Hardware probe + OpenAI-compatible benchmark CLI + `Ollama` tuning + `SKILL.md`
- [ ] **v0.1.5**: `llama.cpp` (`llama-server`) auto-tuning + RTX 4060 8GB Before/After benchmark report
- [ ] **v0.2**: `vLLM` (WSL2 / Linux / Docker) tuning including FP8 KV cache & prefix caching
- [ ] **v0.3**: Cross-engine comparison report & one-command skill installation

---

## License

MIT
