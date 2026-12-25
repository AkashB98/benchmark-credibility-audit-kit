import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from benchmark_audit import (InsufficientAgentsError, audit_benchmark,
                             check_leakage, generate_benchmark,
                             generate_sound_benchmark, item_stats)
from benchmark_audit.leakage import jaccard, ngrams, normalize
from benchmark_audit.metrics import pearson, saturation


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = generate_benchmark()
        cls.sound = generate_sound_benchmark()

    def test_item_and_agent_counts(self):
        self.assertEqual(len(self.bench["items"]), 100)
        self.assertGreaterEqual(len(self.bench["agents"]), 60)

    def test_deterministic_generation(self):
        again = generate_benchmark()
        self.assertEqual(again["matrix"], self.bench["matrix"])
        self.assertEqual(again["corpus"], self.bench["corpus"])

    def test_matrix_shape_and_binary(self):
        self.assertEqual(len(self.bench["matrix"]), 65)
        for row in self.bench["matrix"]:
            self.assertEqual(len(row), 100)
            self.assertTrue(set(row) <= {0, 1})

    def test_agent_profiles_are_scripted_labels(self):
        profiles = {a["profile"] for a in self.bench["agents"]}
        self.assertTrue(profiles <= {"expert", "competent", "developing", "novice"})
        self.assertGreater(len(profiles), 1)

    def test_planted_counts(self):
        self.assertEqual(len(self.bench["planted_broken_ids"]), 15)
        self.assertEqual(len(self.bench["planted_leaked_ids"]), 7)


class TestMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = generate_benchmark()
        cls.stats = item_stats(cls.bench["matrix"])

    def test_difficulty_bounds_and_definition(self):
        for s in self.stats:
            self.assertTrue(0.0 <= s["difficulty"] <= 1.0)
            self.assertAlmostEqual(s["difficulty"], 1.0 - s["p_correct"], places=5)

    def test_discrimination_refused_too_few_agents(self):
        with self.assertRaises(InsufficientAgentsError):
            item_stats(self.bench["matrix"][:29])
        # Exactly at the minimum is judged, not refused.
        self.assertEqual(len(item_stats(self.bench["matrix"][:30])), 100)

    def test_constant_items_have_undefined_discrimination(self):
        for idx in (83, 88, 93, 97, 99):
            self.assertIsNone(self.stats[idx]["discrimination"])
            self.assertEqual(self.stats[idx]["variance"], 0.0)

    def test_miskeyed_items_have_negative_discrimination(self):
        for idx in (3, 11, 19, 27, 35):
            self.assertLess(self.stats[idx]["discrimination"], 0.0)

    def test_pearson_perfect_correlation(self):
        self.assertAlmostEqual(pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertIsNone(pearson([1, 1, 1], [1, 2, 3]))

    def test_saturation_on_ceiling_matrix(self):
        matrix = [[1] * 10 for _ in range(40)]
        self.assertTrue(saturation(matrix, item_stats(matrix))["saturated"])

    def test_no_saturation_on_main_benchmark(self):
        result = saturation(self.bench["matrix"], self.stats)
        self.assertFalse(result["saturated"])


class TestLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = generate_benchmark()
        cls.sound = generate_sound_benchmark()

    def test_normalize_and_ngrams(self):
        self.assertEqual(normalize("Hello, WORLD!"), "hello world")
        self.assertEqual(len(ngrams("a b c d e f", n=5)), 2)

    def test_jaccard(self):
        self.assertEqual(jaccard({"a", "b"}, {"a", "b"}), 1.0)
        self.assertEqual(jaccard({"a"}, {"b"}), 0.0)

    def test_exact_and_ngram_leaks_detected(self):
        results = {r["item_id"]: r for r in check_leakage(self.bench["items"], self.bench["corpus"])}
        for item_id in self.bench["planted_leaked_ids"][:4]:
            self.assertTrue(results[item_id]["leaked"])
            self.assertEqual(results[item_id]["method"], "exact")
        for item_id in self.bench["planted_leaked_ids"][4:]:
            self.assertTrue(results[item_id]["leaked"])
            self.assertEqual(results[item_id]["method"], "ngram")

    def test_no_other_items_flagged(self):
        results = check_leakage(self.bench["items"], self.bench["corpus"])
        flagged = {r["item_id"] for r in results if r["leaked"]}
        self.assertEqual(flagged, set(self.bench["planted_leaked_ids"]))

    def test_hard_negatives_do_not_flag_sound_items(self):
        results = check_leakage(self.sound["items"], self.sound["corpus"])
        self.assertFalse(any(r["leaked"] for r in results))

    def test_paraphrase_is_not_detected_and_not_claimed(self):
        # A fully reworded version of an item shares no 5-grams: not flagged.
        # This is a documented scope limit, not a detection claim.
        item = {"id": "item-x", "prompt": "Completely different wording about "
                                          "an unrelated arithmetic puzzle entirely"}
        corpus = [{"id": "doc-1", "text": self.bench["items"][0]["prompt"]}]
        result = check_leakage([item], corpus)[0]
        self.assertFalse(result["leaked"])


class TestAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = generate_benchmark()
        cls.sound = generate_sound_benchmark()
        cls.main = audit_benchmark(cls.bench["items"], cls.bench["matrix"],
                                   cls.bench["corpus"],
                                   [a["id"] for a in cls.bench["agents"]])
        cls.sound_audit = audit_benchmark(cls.sound["items"], cls.sound["matrix"],
                                          cls.sound["corpus"],
                                          [a["id"] for a in cls.sound["agents"]])

    def test_all_planted_broken_detected(self):
        self.assertTrue(set(self.bench["planted_broken_ids"])
                        <= set(self.main["broken_item_ids"]))

    def test_false_flag_rate_low(self):
        good = {i["id"] for i in self.bench["items"]} - set(self.bench["planted_broken_ids"])
        false_flags = set(self.main["broken_item_ids"]) - set(self.bench["planted_broken_ids"])
        self.assertLessEqual(len(false_flags) / len(good), 0.10)

    def test_main_verdict_fail_and_ranking_refused(self):
        self.assertEqual(self.main["verdict"], "FAIL")
        self.assertTrue(self.main["ranking_refused"])
        self.assertIsNone(self.main["agent_ranking"])

    def test_sound_control_passes_gate(self):
        self.assertEqual(self.sound_audit["verdict"], "PASS")
        self.assertFalse(self.sound_audit["ranking_refused"])
        self.assertEqual(len(self.sound_audit["agent_ranking"]), 65)

    def test_miss_rate_published(self):
        self.assertEqual(self.main["discrimination_miss_rate"], 0.05)
        self.assertEqual(self.sound_audit["discrimination_miss_rate"], 0.0)

    def test_small_sample_audit_refused(self):
        small = audit_benchmark(self.bench["items"][:20],
                                [r[:20] for r in self.bench["matrix"][:10]],
                                self.bench["corpus"])
        self.assertEqual(small["verdict"], "REFUSED")
        self.assertEqual(small["discrimination_miss_rate"], 1.0)
        self.assertIsNone(small["agent_ranking"])

    def test_slice_coverage(self):
        self.assertEqual(self.main["slice_coverage"],
                         {"coding": 25, "knowledge": 25, "math": 25, "reasoning": 25})


if __name__ == "__main__":
    unittest.main()
