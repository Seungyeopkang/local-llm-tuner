# Troubleshooting

## "Port 11500 is already in use"

`tune` and `quality` run a temporary Ollama server on their own port. Another
program holds it, or a previous run was killed before cleaning up. Pass
`--port 11600` (any free port). A leftover `ollama serve` from a killed run
can be ended in the task manager; it is the one not started by the tray app.

## The model is not fully on the GPU even at 4096

The row shows `none` for max context. The model weights alone do not fit:
for example a 14B model at Q4 (~9 GB) on an 8 GB card. Options for the user:

- a smaller model, or a lower-bit quantization of the same model;
- accept partial offload: it works, but decode speed drops several times
  (qwen2.5-coder:14b on an RTX 4060 8GB: 8 tok/s, 13 s to the first token
  of an 8K prompt).

`tune` then reports the best partial setting and says the model spills to the
CPU.

## Results change between runs

Free VRAM is what is measured. A game, a browser with hardware acceleration,
or another loaded model shifts the result by one or two steps. The output
shows VRAM in use at idle and warns above 2 GB. Close other GPU apps and run
again; `--margin-mib` raises the free VRAM kept in reserve if the user wants
headroom for other apps.

## `check` still reports 4096 after `apply`

Ollama reads its settings only when it starts.

- Windows: quit Ollama from the tray icon (not just close a window) and start
  it again. Programs started before `apply` (including the terminal running
  the agent) keep the old environment; open a new terminal.
- Linux systemd: `sudo systemctl restart ollama`. `systemctl show ollama
  --property=Environment` lists what the service got.
- If Ollama runs in Docker, environment variables go on the container
  (`docker run -e OLLAMA_CONTEXT_LENGTH=...`); `apply` does not handle that.
  Print the values with the dry run and set them there.

An agent that sends its own `num_ctx` per request overrides the server
default; `check` measures the default an agent gets when it sends none.

## No NVIDIA GPU

`probe` warns that nvidia-smi is missing. `tune` and `check` still work: the
GPU fit comes from Ollama's `/api/ps` report (share of the model in VRAM). Peak
VRAM columns show `-`, and the VRAM margin cannot be enforced. AMD (ROCm) and
Apple Silicon are untested; on Apple Silicon memory is shared, so "fully on
GPU" is nearly always true and the limit is system RAM.

## Quality check says "Unverified"

The model scored too low with f16 on every check to compare against, and the
quantized answers differed from f16's. The tool does not recommend that KV
type. Run `quality <model>` to see the answers side by side; if they look
fine to the user, they can apply that KV type by hand
(`apply --kv q8_0 --ctx N`).

## "even with f16 this model answered only N/6 basic questions"

The model fails trivial questions before any tuning. Most often the chat
template is broken (a model imported from GGUF without a proper `TEMPLATE`):
it repeats the question back or continues the text instead of answering.
Fix or replace the model first; tuning it is pointless.

## Ollama versions

Tested with Ollama 0.7.0 and 0.40.21. Versions old enough to lack
`OLLAMA_CONTEXT_LENGTH` ignore the default-context setting (`check` shows it
unchanged after a restart); the per-model Modelfile in the output still works. Ollama 0.7.0 reports the
full prompt token count even on a prefix-cache hit, so warm-cache reuse is
estimated from prompt-eval time.
