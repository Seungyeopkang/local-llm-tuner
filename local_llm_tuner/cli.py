import argparse
import json
import sys
from typing import List, Optional

from . import __version__, bench, probe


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
    p_bench.add_argument("--json", action="store_true", help="print JSON")
    p_bench.add_argument("--out", help="also save JSON to this file")

    args = parser.parse_args(argv)

    if args.command == "probe":
        report = probe.probe()
        _emit(report, args.json, probe.format_text(report), None)
        return 0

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
                log=log,
            )
        except bench.BenchError as e:
            print("error: %s" % e, file=sys.stderr)
            return 2
        _emit(result, args.json, bench.format_text(result), args.out)
        return 0
    return 1
