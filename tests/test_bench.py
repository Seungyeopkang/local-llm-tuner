import json
import unittest

from local_llm_tuner import bench


def _line(obj):
    return (json.dumps(obj) + "\n").encode("utf-8")


class FakeClock:
    def __init__(self, times):
        self.times = list(times)

    def __call__(self):
        return self.times.pop(0)


class ParseStreamTest(unittest.TestCase):
    def test_ttft_and_tpot_from_client_clock(self):
        stream = [
            _line({"message": {"content": ""}, "done": False}),
            _line({"message": {"content": "Hel"}, "done": False}),
            _line({"message": {"content": "lo"}, "done": False}),
            _line({"message": {"content": "!"}, "done": False}),
            _line({
                "message": {"content": ""}, "done": True, "done_reason": "stop",
                "eval_count": 3, "eval_duration": 30_000_000,
                "prompt_eval_count": 4100, "prompt_eval_duration": 900_000_000,
                "load_duration": 5_000_000,
            }),
        ]
        # t_start=0; token chunks at 1.0, 1.1, 1.2 s; end at 1.25 s.
        clock = FakeClock([1.0, 1.1, 1.2, 1.25])
        r = bench.parse_stream(stream, 0.0, clock=clock)
        self.assertAlmostEqual(r["ttft_ms"], 1000.0)
        self.assertAlmostEqual(r["tpot_ms"], 100.0)
        self.assertAlmostEqual(r["total_ms"], 1250.0)
        self.assertEqual(r["prompt_tokens_evaluated"], 4100)
        self.assertAlmostEqual(r["server_prompt_eval_ms"], 900.0)
        self.assertAlmostEqual(r["server_decode_tps"], 100.0)
        self.assertEqual(r["done_reason"], "stop")

    def test_error_chunk_raises(self):
        with self.assertRaises(bench.BenchError):
            bench.parse_stream([_line({"error": "model not found"})], 0.0)

    def test_single_token_has_no_tpot(self):
        stream = [
            _line({"message": {"content": "x"}}),
            _line({"done": True, "eval_count": 1, "eval_duration": 1}),
        ]
        r = bench.parse_stream(stream, 0.0, clock=FakeClock([0.5, 0.6]))
        self.assertIsNone(r["tpot_ms"])


class PromptTest(unittest.TestCase):
    def test_size_and_salt(self):
        p = bench.build_system_prompt(4096, "abc123")
        self.assertTrue(p.startswith("Session abc123."))
        self.assertGreaterEqual(len(p), 4096 * bench.CHARS_PER_TOKEN)
        self.assertLess(len(p), 4096 * bench.CHARS_PER_TOKEN + 400)

    def test_calibrated_ratio_scales_size(self):
        p = bench.build_system_prompt(4096, "s", chars_per_token=3.0)
        self.assertGreaterEqual(len(p), 4096 * 3)
        self.assertLess(len(p), 4096 * 3 + 400)

    def test_same_salt_same_prompt(self):
        self.assertEqual(
            bench.build_system_prompt(1000, "s"), bench.build_system_prompt(1000, "s")
        )
        self.assertNotEqual(
            bench.build_system_prompt(1000, "s"), bench.build_system_prompt(1000, "t")
        )


class NumCtxTest(unittest.TestCase):
    def test_fits_with_headroom(self):
        self.assertEqual(bench.pick_num_ctx(4096, 128), 8192)
        self.assertEqual(bench.pick_num_ctx(1000, 128), 2048)
        self.assertEqual(bench.pick_num_ctx(0, 128), 2048)
        self.assertEqual(bench.pick_num_ctx(10**7, 128), 131072)


class SummaryTest(unittest.TestCase):
    def test_reuse_and_speedup(self):
        cold = {"ttft_ms": 2000.0, "prompt_tokens_evaluated": 4000,
                "tpot_ms": 20.0, "server_decode_tps": 50.0}
        warm = [
            {"ttft_ms": 200.0, "prompt_tokens_evaluated": 20, "tpot_ms": 20.0, "server_decode_tps": 50.0},
            {"ttft_ms": 250.0, "prompt_tokens_evaluated": 24, "tpot_ms": 22.0, "server_decode_tps": 48.0},
            {"ttft_ms": 220.0, "prompt_tokens_evaluated": 22, "tpot_ms": 21.0, "server_decode_tps": 49.0},
        ]
        s = bench.summarize_prefix(cold, warm)
        self.assertEqual(s["warm_ttft_ms"], 220.0)
        self.assertAlmostEqual(s["warm_speedup"], 2000 / 220)
        self.assertAlmostEqual(s["est_prefix_reuse"], 1 - 22 / 4000)

    def test_falls_back_to_prompt_eval_time(self):
        # Ollama 0.7.0 reports the full prompt length even on a cache hit.
        cold = {"ttft_ms": 452.0, "prompt_tokens_evaluated": 2758,
                "server_prompt_eval_ms": 379.0, "tpot_ms": None, "server_decode_tps": None}
        warm = [{"ttft_ms": 61.0, "prompt_tokens_evaluated": 2756,
                 "server_prompt_eval_ms": 6.0, "tpot_ms": None, "server_decode_tps": None}]
        s = bench.summarize_prefix(cold, warm)
        self.assertAlmostEqual(s["est_prefix_reuse"], 1 - 6 / 379)
        self.assertIsNone(s["tpot_ms"])

    def test_no_reuse(self):
        cold = {"ttft_ms": 1000.0, "prompt_tokens_evaluated": 4000,
                "server_prompt_eval_ms": 900.0}
        warm = [{"ttft_ms": 1000.0, "prompt_tokens_evaluated": 4000,
                 "server_prompt_eval_ms": 950.0}]
        self.assertEqual(bench.estimate_prefix_reuse(cold, warm), 0.0)

    def test_unknown_without_data(self):
        self.assertIsNone(bench.estimate_prefix_reuse({}, [{}]))


class TruncationTest(unittest.TestCase):
    def test_dropped_system_prompt(self):
        # Seen on gemma:2b: ~8200-token prompt in num_ctx=8192 came back as 35.
        self.assertTrue(bench.is_truncated(35, 8200))

    def test_full_prompt(self):
        self.assertFalse(bench.is_truncated(6100, 6144))

    def test_unknown_count(self):
        self.assertFalse(bench.is_truncated(None, 6144))


class ModelInstalledTest(unittest.TestCase):
    def test_latest_alias(self):
        self.assertTrue(bench.model_installed("llama3-ko", ["llama3-ko:latest"]))
        self.assertTrue(bench.model_installed("gemma:2b", ["gemma:2b"]))
        self.assertFalse(bench.model_installed("qwen2.5-coder:7b", ["gemma:2b"]))


if __name__ == "__main__":
    unittest.main()
