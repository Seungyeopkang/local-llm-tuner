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


class RecommendTest(unittest.TestCase):
    def test_prefers_precision_when_target_reached(self):
        results = {
            "f16": {"max_ctx": 24576},
            "q8_0": {"max_ctx": 32768},
            "q4_0": {"max_ctx": 32768},
        }
        rec = tune.recommend(results, 32768)
        self.assertEqual(rec, {"kv": "q8_0", "num_ctx": 32768, "reaches_target": True})

    def test_falls_back_to_largest(self):
        results = {
            "f16": {"max_ctx": 8192},
            "q8_0": {"max_ctx": 16384},
            "q4_0": {"max_ctx": 24576},
        }
        rec = tune.recommend(results, 65536)
        self.assertEqual(rec, {"kv": "q4_0", "num_ctx": 24576, "reaches_target": False})

    def test_tie_goes_to_precision(self):
        results = {"q8_0": {"max_ctx": 16384}, "q4_0": {"max_ctx": 16384}}
        self.assertEqual(tune.recommend(results, 65536)["kv"], "q8_0")

    def test_nothing_fits(self):
        self.assertIsNone(tune.recommend({"f16": {"max_ctx": None}}, 32768))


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
