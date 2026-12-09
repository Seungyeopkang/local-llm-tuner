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


class BasicsTest(unittest.TestCase):
    def pattern(self, i):
        return quality.BASICS[i][1]

    def test_observed_answers(self):
        # qwen2.5-coder:7b, f16 vs q4_0 KV (measured).
        self.assertTrue(quality.basics_hit("4", self.pattern(0)))
        self.assertFalse(quality.basics_hit("Two thousand two two.", self.pattern(0)))
        self.assertTrue(quality.basics_hit("s[::-1]", self.pattern(4)))
        self.assertTrue(quality.basics_hit("```python\nreversed(s)\n```", self.pattern(4)))
        self.assertFalse(quality.basics_hit("Certainly", self.pattern(4)))

    def test_word_boundaries(self):
        self.assertFalse(quality.basics_hit("14", self.pattern(0)))
        self.assertTrue(quality.basics_hit("Paris.", self.pattern(2)))
        self.assertTrue(quality.basics_hit("`def`", self.pattern(3)))
        self.assertFalse(quality.basics_hit("define", self.pattern(3)))
        self.assertTrue(quality.basics_hit("Seven", self.pattern(5)))


class CodeTaskTest(unittest.TestCase):
    def task(self, name):
        return next(t for t in quality.CODE_TASKS if t["name"] == name)

    def test_extract_fenced_block(self):
        ans = "Sure!\n```python\ndef f():\n    return 1\n```\nDone."
        self.assertEqual(quality.extract_code(ans), "def f():\n    return 1\n")
        self.assertEqual(quality.extract_code("def f(): pass"), "def f(): pass")
        # Cut off by the token limit before the closing fence.
        self.assertEqual(
            quality.extract_code("```python\ndef f():\n    return 1"), "def f():\n    return 1"
        )

    def test_correct_solution_passes_all(self):
        code = (
            "def is_palindrome(s):\n"
            "    t = [c.lower() for c in s if c.isalnum()]\n"
            "    return t == t[::-1]\n"
        )
        r = quality.run_code_task(code, self.task("is_palindrome"))
        self.assertEqual((r["passed"], r["total"], r["error"]), (4, 4, None))

    def test_wrong_solution_partial(self):
        code = "def merge_sorted(a, b):\n    return a + b\n"
        r = quality.run_code_task(code, self.task("merge_sorted"))
        self.assertLess(r["passed"], r["total"])

    def test_garbage_and_missing_function(self):
        # What qwen2.5-coder:7b produced with q4_0 KV.
        r = quality.run_code_task("):\n):\n", self.task("fizzbuzz"))
        self.assertEqual(r["passed"], 0)
        self.assertTrue(r["error"])
        r = quality.run_code_task("x = 1", self.task("fizzbuzz"))
        self.assertEqual(r["error"], "function fizzbuzz not defined")

    def test_infinite_loop_times_out(self):
        code = "def count_words(text):\n    while True:\n        pass\n"
        r = quality.run_code_task(code, self.task("count_words"), timeout=2)
        self.assertEqual(r["error"], "timeout")

    def test_reference_solutions_pass(self):
        # The test cases themselves must be right.
        refs = {
            "merge_sorted": "def merge_sorted(a, b):\n    return sorted(a + b)\n",
            "count_words": (
                "def count_words(text):\n    d = {}\n"
                "    for w in text.lower().split():\n        d[w] = d.get(w, 0) + 1\n"
                "    return d\n"
            ),
            "fizzbuzz": (
                "def fizzbuzz(n):\n    out = []\n    for i in range(1, n + 1):\n"
                "        s = ('Fizz' if i % 3 == 0 else '') + ('Buzz' if i % 5 == 0 else '')\n"
                "        out.append(s or str(i))\n    return out\n"
            ),
        }
        for name, code in refs.items():
            r = quality.run_code_task(code, self.task(name))
            self.assertEqual(r["passed"], r["total"], name)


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


class AskErrorTest(unittest.TestCase):
    def test_server_abort_is_a_failed_answer(self):
        import io
        import urllib.error
        from unittest import mock

        body = io.BytesIO(b'{"error":"prediction aborted, token repeat limit reached"}')
        err = urllib.error.HTTPError("http://x/api/chat", 500, "Internal Server Error", {}, body)
        with mock.patch.object(quality.bench, "_post_json", side_effect=err):
            ans = quality._ask("http://x", "m", "s", "q", 4096, 10)
        self.assertIn("token repeat limit", ans)
        self.assertFalse(quality.basics_hit(ans, quality.BASICS[0][1]))


if __name__ == "__main__":
    unittest.main()
