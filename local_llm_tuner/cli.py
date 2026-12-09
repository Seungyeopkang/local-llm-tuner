import argparse
import json
import sys
from typing import List, Optional

from . import __version__, apply, bench, check, llamacpp, probe, quality, tune


def _int_list(value: str) -> List[int]:
    return [int(v) for v in value.split(",") if v.strip()]


def _emit(result, as_json: bool, text: str, out: Optional[str]) -> None:
    if as_json:
        json.dump(result, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print(text)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print("Saved JSON to %s" % out, file=sys.stderr)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-tuner")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="detect GPU, RAM and Ollama state")
    p_probe.add_argument("--json", action="store_true", help="print JSON")

    p_check = sub.add_parser(
        "check", help="seconds-long check of the running server's agent readiness"
    )
    p_check.add_argument("--model", help="model to check (default: the one loaded)")
    p_check.add_argument(
        "--min-ctx", type=int, default=check.DEFAULT_MIN_CTX,
        help="context an agent needs (default 32768)",
    )
    p_check.add_argument("--json", action="store_true", help="print JSON")

    p_bench = sub.add_parser(
        "bench", help="measure TTFT, cold/warm prefix reuse and VRAM on Ollama"
    )
    p_bench.add_argument("model", help="installed Ollama model, e.g. qwen2.5-coder:7b")
    p_bench.add_argument(
        "--prefix-tokens", type=_int_list,
        default=bench.DEFAULT_PREFIX_TOKENS,
        help="comma-separated system prompt sizes (default 4096,8192)",
    )
    p_bench.add_argument("--warm-runs", type=int, default=3)
    p_bench.add_argument("--num-predict", type=int, default=128)
    p_bench.add_argument(
        "--num-ctx", type=int, default=None,
        help="context window to request (default: smallest that fits)",
    )
    p_bench.add_argument("--gpu", type=int, default=0, help="GPU index for VRAM sampling")
    p_bench.add_argument(
        "--url", default=None,
        help="Ollama server URL (default: from OLLAMA_HOST, else http://127.0.0.1:11434)",
    )
    p_bench.add_argument("--json", action="store_true", help="print JSON")
    p_bench.add_argument("--out", help="also save JSON to this file")

    p_tune = sub.add_parser(
        "tune", help="find the largest context fully on GPU per KV cache type"
    )
    p_tune.add_argument(
        "model",
        help="installed Ollama model, e.g. qwen2.5-coder:7b; with --backend "
             "llama.cpp also a .gguf file",
    )
    p_tune.add_argument(
        "--backend", choices=["ollama", "llama.cpp"], default="ollama",
        help="server to tune (default ollama)",
    )
    p_tune.add_argument(
        "--llama-bin", help="folder with llama-server and llama-fit-params "
                            "(default: PATH or LLAMA_CPP_BIN)",
    )
    p_tune.add_argument(
        "--kv", type=lambda v: [x.strip() for x in v.split(",") if x.strip()],
        default=tune.KV_TYPES, help="KV cache types to try (default f16,q8_0,q4_0)",
    )
    p_tune.add_argument(
        "--target-ctx", type=int, default=None,
        help="context you want (default 65536, capped at the model's max)",
    )
    p_tune.add_argument("--prefix-tokens", type=int, default=8192,
                        help="system prompt size for the speed check")
    p_tune.add_argument("--warm-runs", type=int, default=2)
    p_tune.add_argument("--margin-mib", type=int, default=tune.DEFAULT_MARGIN_MIB,
                        help="VRAM to keep free (default 300)")
    p_tune.add_argument("--port", type=int, default=None,
                        help="port for the tuner's own server (default 11500, "
                             "llama.cpp 11600)")
    p_tune.add_argument("--gpu", type=int, default=0)
    p_tune.add_argument(
        "--all", action="store_true",
        help="test every KV type even after one reaches the target",
    )
    p_tune.add_argument("--json", action="store_true", help="print JSON")
    p_tune.add_argument("--out", help="also save JSON to this file")

    p_quality = sub.add_parser(
        "quality", help="measure how KV cache quantization changes answers"
    )
    p_quality.add_argument("model", help="installed Ollama model")
    p_quality.add_argument(
        "--ctx", type=int, default=None,
        help="num_ctx to test at (default 32768, capped at the model's max)",
    )
    p_quality.add_argument(
        "--kv", type=lambda v: [x.strip() for x in v.split(",") if x.strip()],
        default=tune.KV_TYPES, help="KV cache types (f16 is always included)",
    )
    p_quality.add_argument("--needles", type=int, default=quality.DEFAULT_NEEDLES)
    p_quality.add_argument("--port", type=int, default=tune.DEFAULT_PORT)
    p_quality.add_argument("--json", action="store_true", help="print JSON")
    p_quality.add_argument("--out", help="also save JSON to this file")

    p_apply = sub.add_parser(
        "apply", help="write tuned settings for the Ollama server (dry run without --yes)"
    )
    src = p_apply.add_mutually_exclusive_group(required=True)
    src.add_argument("--from", dest="from_file", help="tune JSON saved with --out")
    src.add_argument("--kv", choices=tune.KV_TYPES, help="KV cache type to set")
    p_apply.add_argument("--ctx", type=int, help="default context length (with --kv)")
    p_apply.add_argument("--yes", action="store_true", help="actually write the settings")
    p_apply.add_argument("--json", action="store_true", help="print JSON")

    p_rollback = sub.add_parser(
        "rollback", help="restore settings from before the first apply (dry run without --yes)"
    )
    p_rollback.add_argument("--yes", action="store_true", help="actually restore")
    p_rollback.add_argument("--json", action="store_true", help="print JSON")

    args = parser.parse_args(argv)

    if args.command == "probe":
        report = probe.probe()
        _emit(report, args.json, probe.format_text(report), None)
        return 0

    if args.command == "check":
        try:
            result = check.run_check(args.model, args.min_ctx)
        except bench.BenchError as e:
            print("error: %s" % e, file=sys.stderr)
            return 2
        _emit(result, args.json, check.format_text(result), None)
        return 0 if result["ok"] else 1

    if args.command == "bench":
        log = (lambda m: print(m, file=sys.stderr))
        try:
            result = bench.run_bench(
                args.model,
                args.prefix_tokens,
                warm_runs=args.warm_runs,
                num_predict=args.num_predict,
                num_ctx=args.num_ctx,
                gpu_index=args.gpu,
                base_url=args.url,
                log=log,
            )
        except bench.BenchError as e:
            print("error: %s" % e, file=sys.stderr)
            return 2
        _emit(result, args.json, bench.format_text(result), args.out)
        return 0

    if args.command == "tune":
        log = (lambda m: print(m, file=sys.stderr))
        try:
            if args.backend == "llama.cpp":
                result = llamacpp.run_tune(
                    args.model, kv_types=args.kv, target_ctx=args.target_ctx,
                    prefix_tokens=args.prefix_tokens, warm_runs=args.warm_runs,
                    gpu_index=args.gpu, margin_mib=args.margin_mib,
                    port=args.port or llamacpp.DEFAULT_PORT, try_all=args.all,
                    bin_dir=args.llama_bin, log=log,
                )
                _emit(result, args.json, tune.format_text(result), args.out)
                return 0
            result = tune.run_tune(
                args.model,
                kv_types=args.kv,
                target_ctx=args.target_ctx,
                prefix_tokens=args.prefix_tokens,
                warm_runs=args.warm_runs,
                gpu_index=args.gpu,
                margin_mib=args.margin_mib,
                port=args.port or tune.DEFAULT_PORT,
                try_all=args.all,
                log=log,
            )
        except (tune.TuneError, bench.BenchError, llamacpp.LlamaCppError) as e:
            print("error: %s" % e, file=sys.stderr)
            return 2
        _emit(result, args.json, tune.format_text(result), args.out)
        return 0

    if args.command == "apply":
        try:
            if args.from_file:
                rec = apply.from_tune_result(args.from_file)
                kv, ctx = rec["kv"], rec["num_ctx"]
            else:
                if not args.ctx:
                    parser.error("--kv needs --ctx")
                kv, ctx = args.kv, args.ctx
            result = apply.run_apply(kv, ctx, args.yes)
        except (apply.ApplyError, OSError) as e:
            print("error: %s" % e, file=sys.stderr)
            return 2
        _emit(result, args.json, apply.format_text(result, "apply"), None)
        return 0

    if args.command == "rollback":
        try:
            result = apply.run_rollback(args.yes)
        except (apply.ApplyError, OSError) as e:
            print("error: %s" % e, file=sys.stderr)
            return 2
        _emit(result, args.json, apply.format_text(result, "rollback"), None)
        return 0

    if args.command == "quality":
        log = (lambda m: print(m, file=sys.stderr))
        try:
            result = quality.run_quality(
                args.model, ctx=args.ctx, kv_types=args.kv,
                n_needles=args.needles, port=args.port, log=log,
            )
        except (tune.TuneError, bench.BenchError) as e:
            print("error: %s" % e, file=sys.stderr)
            return 2
        _emit(result, args.json, quality.format_text(result), args.out)
        return 0
    return 1
