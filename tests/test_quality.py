import unittest

from local_llm_tuner import quality


class NeedlesTest(unittest.TestCase):
    def test_deterministic_and_unique(self):
        a = quality.make_needles(10)
        self.assertEqual(a, quality.make_needles(10))
        self.assertEqual(len({n["token"] for n in a}), 10)
        self.assertEqual(len({n["service"] for n in a}), 10)

    def test_haystack_contains_all_in_order(self):
        needles = quality.make_needles(5)
        hay = quality.build_haystack(4000, needles, 4.0)
        positions = [hay.index(n["token"]) for n in needles]
        self.assertEqual(positions, sorted(positions))
        self.assertGreater(positions[0], 0)
        self.assertLess(positions[-1], len(hay))
        # Spread out: first needle in the first fifth, last in the last fifth.
        self.assertLess(positions[0], len(hay) * 0.2)
        self.assertGreater(positions[-1], len(hay) * 0.8)


class ScoringTest(unittest.TestCase):
    def test_hit_is_case_insensitive_substring(self):
        self.assertTrue(quality.needle_hit("The token is abcd-0042.", "ABCD-0042"))
        self.assertFalse(quality.needle_hit("ABCD-0043", "ABCD-0042"))

    def test_similarity(self):
        self.assertEqual(quality.similarity("a b c", "a b c"), 1.0)
        self.assertEqual(quality.similarity("a b c", "x y z"), 0.0)
        self.assertAlmostEqual(quality.similarity("a b c d", "a b c e"), 0.75)


class CompareTest(unittest.TestCase):
    def test_agreement_against_f16(self):
        n = len(quality.OPEN_QUESTIONS)
        results = {
            "f16": {"open_answers": ["a b"] * n, "open_repeat": ["a b"] * n},
            "q4_0": {"open_answers": ["a c"] * n},
        }
        quality.compare(results)
        self.assertEqual(results["f16"]["agreement_with_f16"], 1.0)
        self.assertEqual(results["f16"]["exact_with_f16"], n)
        self.assertEqual(results["q4_0"]["agreement_with_f16"], 0.5)
        self.assertEqual(results["q4_0"]["exact_with_f16"], 0)


if __name__ == "__main__":
    unittest.main()
