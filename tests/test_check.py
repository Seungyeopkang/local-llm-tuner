import unittest

from local_llm_tuner import check


def levels(findings):
    return [f["level"] for f in findings]


class EvaluateTest(unittest.TestCase):
    def test_default_4k_fails(self):
        f = check.evaluate(4096, 1.0, 32768, 32768)
        self.assertEqual(levels(f), [check.FAIL, check.OK])
        self.assertIn("4096", f[0]["msg"])

    def test_good_setup(self):
        self.assertEqual(levels(check.evaluate(32768, 1.0, 32768, 32768)), [check.OK, check.OK])

    def test_min_ctx_capped_at_model_max(self):
        # gemma:2b tops out at 8192; asking for 32K would be impossible.
        self.assertEqual(levels(check.evaluate(8192, 1.0, 32768, 8192)), [check.OK, check.OK])

    def test_cpu_offload_warns(self):
        f = check.evaluate(32768, 0.91, 32768, 32768)
        self.assertEqual(levels(f), [check.OK, check.WARN])
        self.assertIn("91%", f[1]["msg"])

    def test_unknown_values(self):
        self.assertEqual(levels(check.evaluate(None, None, 32768, None)), [check.WARN, check.WARN])


class OtherModelsTest(unittest.TestCase):
    def test_warns_when_sharing_vram(self):
        f = check.evaluate(32768, 1.0, 32768, 32768, ["gemma:2b"])
        self.assertEqual(levels(f), [check.OK, check.OK, check.WARN])
        self.assertIn("gemma:2b", f[2]["msg"])


if __name__ == "__main__":
    unittest.main()
