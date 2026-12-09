import unittest

from local_llm_tuner import tune


class ModelMaxContextTest(unittest.TestCase):
    def test_reads_arch_key(self):
        show = {"model_info": {"general.architecture": "qwen2", "qwen2.context_length": 32768}}
        self.assertEqual(tune.parse_model_max_context(show), 32768)

    def test_missing(self):
        self.assertIsNone(tune.parse_model_max_context({}))


class CandidatesTest(unittest.TestCase):
    def test_capped_at_model_max(self):
        self.assertEqual(tune.ctx_candidates(32768)[-1], 32768)
        self.assertNotIn(49152, tune.ctx_candidates(32768))

    def test_off_ladder_max_added(self):
        c = tune.ctx_candidates(40960)
        self.assertEqual(c[-2:], [32768, 40960])

    def test_huge_model_max_capped_at_ladder(self):
        self.assertEqual(tune.ctx_candidates(262144), tune.CTX_LADDER)

    def test_unknown(self):
        self.assertEqual(tune.ctx_candidates(None), tune.CTX_LADDER)


class FindMaxFitTest(unittest.TestCase):
    def test_binary_search(self):
        cands = tune.CTX_LADDER
        best, tried = tune.find_max_fit(cands, lambda c: c <= 24576)
        self.assertEqual(best, 24576)
        self.assertLessEqual(len(tried), 4)

    def test_all_fit(self):
        best, _ = tune.find_max_fit([4096, 8192], lambda c: True)
        self.assertEqual(best, 8192)

    def test_none_fit(self):
        best, _ = tune.find_max_fit([4096, 8192], lambda c: False)
        self.assertIsNone(best)


class RefineTest(unittest.TestCase):
    def test_between_rungs(self):
        self.assertEqual(tune.refine_candidates(24576, tune.CTX_LADDER), [28672])
        self.assertEqual(
            tune.refine_candidates(32768, tune.CTX_LADDER), [36864, 40960, 45056]
        )

    def test_nothing_to_refine(self):
        self.assertEqual(tune.refine_candidates(None, tune.CTX_LADDER), [])
        self.assertEqual(tune.refine_candidates(131072, tune.CTX_LADDER), [])
        self.assertEqual(tune.refine_candidates(4096, [4096, 8192]), [])


class RecommendTest(unittest.TestCase):
    def test_prefers_precision_when_target_reached(self):
        results = {
            "f16": {"max_ctx": 24576},
            "q8_0": {"max_ctx": 32768, "quality_ok": True},
            "q4_0": {"max_ctx": 32768, "quality_ok": True},
        }
        rec = tune.recommend(results, 32768)
        self.assertEqual(rec, {"kv": "q8_0", "num_ctx": 32768, "reaches_target": True})

    def test_falls_back_to_largest(self):
        results = {
            "f16": {"max_ctx": 8192},
            "q8_0": {"max_ctx": 16384, "quality_ok": True},
            "q4_0": {"max_ctx": 24576, "quality_ok": True},
        }
        rec = tune.recommend(results, 65536)
        self.assertEqual(rec, {"kv": "q4_0", "num_ctx": 24576, "reaches_target": False})

    def test_tie_goes_to_precision(self):
        results = {"q8_0": {"max_ctx": 16384, "quality_ok": True},
                   "q4_0": {"max_ctx": 16384, "quality_ok": True}}
        self.assertEqual(tune.recommend(results, 65536)["kv"], "q8_0")

    def test_nothing_fits(self):
        self.assertIsNone(tune.recommend({"f16": {"max_ctx": None}}, 32768))


class QualityGuardTest(unittest.TestCase):
    def _results(self, f16, q8, q4):
        return {
            "f16": {"max_ctx": 8192, "quality": {"recall": f16}},
            "q8_0": {"max_ctx": 24576, "quality": {"recall": q8}},
            "q4_0": {"max_ctx": 32768, "quality": {"recall": q4}},
        }

    def test_broken_q4_is_never_recommended(self):
        # Measured: qwen2.5-coder:7b recalls 10/10 with f16 and q8_0, 0/10 with q4_0.
        results = self._results(1.0, 1.0, 0.0)
        tune.judge_quality(results)
        self.assertEqual(
            [results[k]["quality_ok"] for k in ("f16", "q8_0", "q4_0")], [True, True, False]
        )
        rec = tune.recommend(results, 32768)
        self.assertEqual(rec, {"kv": "q8_0", "num_ctx": 24576, "reaches_target": False})

    def test_small_drop_is_ok(self):
        results = self._results(1.0, 0.8, 0.8)
        tune.judge_quality(results)
        self.assertTrue(results["q4_0"]["quality_ok"])

    def test_unverified_is_not_recommended(self):
        # f16 recalls nothing and no basics data: nothing proves q8/q4 safe.
        results = self._results(0.0, 0.0, 0.0)
        tune.judge_quality(results)
        self.assertIsNone(results["q8_0"]["quality_ok"])
        self.assertEqual(
            tune.recommend(results, 32768),
            {"kv": "f16", "num_ctx": 8192, "reaches_target": False},
        )


class QualityVerdictTest(unittest.TestCase):
    def test_qwen7b_q4_broken_by_both(self):
        ref = {"recall": 1.0, "basics_hits": 6}
        self.assertFalse(tune.quality_verdict(ref, {"recall": 0.0, "basics_hits": 1}))

    def test_basics_alone_catch_breakage(self):
        # Model that recalls nothing even with f16 (llama3-ko, gemma:2b).
        ref = {"recall": 0.0, "basics_hits": 6}
        self.assertFalse(tune.quality_verdict(ref, {"recall": 0.0, "basics_hits": 2}))
        self.assertTrue(tune.quality_verdict(ref, {"recall": 0.0, "basics_hits": 6}))

    def test_code_failure_marks_broken(self):
        ref = {"recall": 0.0, "basics_hits": 2, "code_solved": 4}
        self.assertFalse(tune.quality_verdict(ref, {"recall": 0.0, "basics_hits": 2, "code_solved": 1}))
        self.assertTrue(tune.quality_verdict(ref, {"recall": 0.0, "basics_hits": 2, "code_solved": 3}))

    def test_one_miss_is_noise(self):
        ref = {"recall": 1.0, "basics_hits": 6}
        self.assertTrue(tune.quality_verdict(ref, {"recall": 1.0, "basics_hits": 5}))

    def test_recall_failure_wins_over_basics(self):
        ref = {"recall": 1.0, "basics_hits": 6}
        self.assertFalse(tune.quality_verdict(ref, {"recall": 0.2, "basics_hits": 6}))

    def test_no_verdict_when_f16_weak_on_both(self):
        ref = {"recall": 0.0, "basics_hits": 2}
        self.assertIsNone(tune.quality_verdict(ref, {"recall": 0.0, "basics_hits": 2}))

    def _answers(self, *texts):
        return [{"answer": t} for t in texts]

    def test_identical_answers_prove_no_change(self):
        # llama3-ko: broken template, but q4_0 answers word for word like f16.
        echo = self._answers("What is 2+2? Answer with the number only.assistant")
        ref = {"recall": 0.0, "basics_hits": 0, "basics_answers": echo}
        q = {"recall": 0.0, "basics_hits": 0, "basics_answers": echo}
        self.assertTrue(tune.quality_verdict(ref, q))

    def test_different_answers_stay_unknown(self):
        ref = {"recall": 0.0, "basics_hits": 0, "basics_answers": self._answers("a b c d")}
        q = {"recall": 0.0, "basics_hits": 0, "basics_answers": self._answers("x y z w")}
        self.assertIsNone(tune.quality_verdict(ref, q))


class GuardErrorTest(unittest.TestCase):
    def test_failed_guard_is_unverified(self):
        from unittest import mock

        with mock.patch.object(tune, "_run_guard", side_effect=OSError("boom")):
            q = tune._recall_guard("http://x", "m", 8192, 3.5, lambda m: None)
        self.assertEqual(q["error"], "boom")
        ref = {"recall": 1.0, "basics_hits": 6, "code_solved": 4}
        self.assertIsNone(tune.quality_verdict(ref, q))


class BestPartialTest(unittest.TestCase):
    def test_picks_highest_share(self):
        # Measured on qwen2.5-coder:14b, RTX 4060 8GB.
        results = {
            "f16": {"quality_ok": True, "probes": [
                {"ctx": 16384, "gpu_fraction": 0.49}, {"ctx": 4096, "gpu_fraction": 0.62}]},
            "q8_0": {"quality_ok": True, "probes": [{"ctx": 4096, "gpu_fraction": 0.65}]},
        }
        self.assertEqual(
            tune.best_partial(results), {"kv": "q8_0", "ctx": 4096, "gpu_fraction": 0.65}
        )

    def test_skips_broken_and_unchecked(self):
        results = {
            "f16": {"quality_ok": True, "probes": [{"ctx": 4096, "gpu_fraction": 0.62}]},
            "q8_0": {"quality_ok": None, "probes": [{"ctx": 4096, "gpu_fraction": 0.65}]},
            "q4_0": {"quality_ok": False, "probes": [{"ctx": 4096, "gpu_fraction": 0.67}]},
        }
        self.assertEqual(tune.best_partial(results)["kv"], "f16")


class ConfigTest(unittest.TestCase):
    def test_q8_windows(self):
        cfg = tune.config_snippets({"kv": "q8_0", "num_ctx": 32768}, "Windows")
        self.assertEqual(cfg["env"]["OLLAMA_KV_CACHE_TYPE"], "q8_0")
        self.assertEqual(cfg["env"]["OLLAMA_FLASH_ATTENTION"], "1")
        self.assertIn("setx OLLAMA_CONTEXT_LENGTH 32768", cfg["shell"])
        self.assertIn("PARAMETER num_ctx 32768", cfg["modelfile"])

    def test_f16_linux_omits_kv(self):
        cfg = tune.config_snippets({"kv": "f16", "num_ctx": 16384}, "Linux")
        self.assertNotIn("OLLAMA_KV_CACHE_TYPE", cfg["env"])
        self.assertNotIn("OLLAMA_FLASH_ATTENTION", cfg["env"])
        self.assertIn("export OLLAMA_CONTEXT_LENGTH=16384", cfg["shell"])


class PortInUseTest(unittest.TestCase):
    def test_detects_listener(self):
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            port = s.getsockname()[1]
            self.assertTrue(tune.port_in_use(port))
        self.assertFalse(tune.port_in_use(port))


if __name__ == "__main__":
    unittest.main()
