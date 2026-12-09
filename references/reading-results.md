# Reading tune results

## The table

| Column | Meaning |
|---|---|
| KV cache | `f16` = uncompressed (Ollama default). `q8_0` ≈ half the KV memory, `q4_0` ≈ a quarter. Quantized KV needs flash attention; the tool sets it. |
| Max ctx 100% on GPU | Largest context at which the whole model sits in VRAM, with the VRAM margin (default 300 MiB) still free. `none`: not even 4096 fits. |
| Peak VRAM MiB | Highest GPU memory use while processing the test prompt (NVIDIA only). |
| Decode tok/s | Generation speed at that context. Roughly the same for all KV types while the model is fully on the GPU; it collapses once it spills to the CPU. |
| Prefix tokens | Size of the agent-like test prompt actually processed. |
| Cold TTFT ms | Time to the first token for a new prompt of that size (agent's first turn, or after the prompt changed). |
| Warm TTFT ms | Same prompt prefix with a new question (later agent turns): Ollama reuses the cached prefix. |
| Quality check | Results of the guard and its verdict, below. |

## Quality verdicts

The guard runs every KV type at the same context (the largest that fits with
f16, at most 16K), filled to 85% with filler code: five facts planted in filler code, six basic questions (2+2, 7×8,
capital of France, Python's function keyword, reversing a string, days in a
week) and four small coding tasks whose code is run against test cases. Each
quantized KV type is compared with f16 on the same machine:

| Verdict | Meaning | Recommended? |
|---|---|---|
| `ok` | At least one check where f16 does well shows no clear drop, and none shows one. Or, if no check can judge, answers match f16's almost word for word (≥90%). | yes |
| `BROKEN` | Clearly worse than f16 on a check f16 does well: more than 1 in 5 planted facts lost, 2+ more basic questions missed, or 2+ more coding tasks failed. | never |
| `no verdict` / Unverified | f16 itself scores too low on every check to compare against, and the answers differ from f16's. | no |

f16 is the reference and always counts as `ok`.

## Measured examples (RTX 4060 8GB, Ollama 0.40.21)

Nothing else on the GPU; target = model maximum. Quality: planted facts,
basic questions, coding tasks, with the long context loaded.

| Model | KV | Max ctx on GPU | Peak VRAM | Decode | Quality | Result |
|---|---|---:|---:|---:|---|---|
| qwen2.5-coder:7b | f16 | 28K | 6934 MiB | 53 tok/s | 5/5, 6/6, 4/4 | |
| | q8_0 | 32K | 6328 MiB | 53 tok/s | 5/5, 6/6, 4/4 ok | **recommended** |
| | q4_0 | 32K | 5880 MiB | 53 tok/s | 0/5, 4/6, 0/4 **BROKEN** | never |
| gemma:2b | all | 8K (model max) | ~3000 MiB | 130 tok/s | 0/5, 5/6, 0/4 ok | f16 (already reaches 8K) |
| llama3-ko 8B | f16 | 4K | 6775 MiB | 47 tok/s | 0/5, 0/6, 0/4 | model warning |
| | q8_0 | 8K | 6817 MiB | 47 tok/s | answers identical to f16: ok | recommended, with the warning |
| qwen2.5-coder:14b | q8_0 | none (only 49–67% on GPU) | | 8 tok/s | q4_0 ok | spills to CPU: too big for 8 GB |

- qwen2.5-coder:7b with q4_0 answers "What is 2+2?" with "Two thousand two
  two." and its code degenerates into repetition that Ollama aborts. llama3-ko
  8B gives answers identical to f16 with q4_0: the breakage depends on the
  model, not on its size.
- gemma:2b finds no planted facts and writes no working code even with f16
  when an 8K code context is loaded; the basic questions still judge it.
- llama3-ko repeats the question back with f16 already (broken chat
  template); the tool warns instead of pretending the model is usable.
- With a game using 2.3 GB of VRAM, qwen2.5-coder:7b dropped to q8_0 with 24K.
- On llama.cpp (b13098) the same qwen2.5-coder:7b file fits f16 at 32K
  (7116 MiB peak) and q4_0 is BROKEN the same way (facts 0/5, code 0/4): the
  breakage is not Ollama's.

On a Tesla T4 16GB (Google Colab, current Ollama):

| Model | KV | Max ctx on GPU | Peak VRAM | Decode | Quality | Result |
|---|---|---:|---:|---:|---|---|
| qwen2.5-coder:7b | f16 | 32K | 6451 MiB | 31 tok/s | 5/5, 6/6, 4/4 ok | **recommended** |
| | q8_0 | 32K | 5615 MiB | 29 tok/s | 5/5, 6/6, 4/4 ok | |
| | q4_0 | 32K | 5167 MiB | 29 tok/s | 0/5, 4/6, 0/4 **BROKEN** | never |
| qwen2.5-coder:14b | f16 | 28K | 13811 MiB | 13 tok/s | 5/5, 6/6, 4/4 ok | |
| | q8_0 | 32K | 11769 MiB | 13 tok/s | 5/5, 6/6, 4/4 ok | **recommended** |
| | q4_0 | 32K | 10233 MiB | 13 tok/s | 5/5, 6/6, 4/4 ok | |

- q4_0 breaks qwen2.5-coder:7b on every setup measured (on the T4 it
  answers 2+2 with "2222") but leaves qwen2.5-coder:14b of the same family
  intact: measure each model, not each family.

With `--backend llama.cpp` the output ends with a `llama-server` command line
instead of server settings; the table and verdicts read the same.

## Explaining a result to the user

Lead with the recommendation and what it changes for their agent, then the
trade-off. For example:

> Your agent currently gets 4096 tokens of context; prompts longer than that
> lose their beginning without any error. With KV cache q8_0 your GPU holds
> qwen2.5-coder:7b with 32K context (the model's maximum) entirely in VRAM at
> 53 tok/s; uncompressed it fits 28K. q4_0 would save more memory but breaks
> this model's answers (it answered 2+2 with "Two thousand two two"), so it
> is not recommended.

Mention, when relevant:

- The default 4096-token context is the biggest problem for agents, more than
  speed.
- Above the recommended context the model spills to the CPU: it still works,
  much slower.
- Warm TTFT is what later turns of an agent session feel like; cold TTFT is
  the first turn.
- The result holds for the current free VRAM; another GPU app running later
  shrinks it.
