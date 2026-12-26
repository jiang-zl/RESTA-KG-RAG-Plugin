import unittest

from examples.quickstart import make_pool
from resta import prepare
from resta.evaluation.baselines import budget_controls, ranking_controls
from resta.evaluation.metrics import Reply, compare, evidence_metrics, label, measure, scan


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.pool = make_pool()
        self.plan = prepare("q", self.pool, count_tokens=len)

    def test_normalization_and_empty_predictions(self):
        self.assertEqual(measure([" A  ", "Ａ"], ["a"])["EM"], 1)
        self.assertAlmostEqual(measure(["A"], ["a", "b"])["F1"], 2 / 3)
        self.assertEqual(measure([], ["a"])["F1"], 0)
        with self.assertRaises(ValueError):
            measure(["a"], [])

    def test_paths_and_precision(self):
        a, b, c = self.pool.triples
        data = evidence_metrics([a, c, b], ["Harbor"], {"Harbor": [[a, c]]})
        self.assertEqual(data["answer_recall"], 1)
        self.assertEqual(data["path_coverage"], 1)
        self.assertAlmostEqual(data["evidence_precision"], 2 / 3)
        self.assertIsNone(evidence_metrics([a], ["Ren"])["path_coverage"])

    def test_sweep_uses_post_anchor_context(self):
        seen = []

        def generate(text):
            seen.append(text)
            return ["Harbor"] if "birthplace" in text else []

        curve = scan(self.plan, ["Harbor"], generate)
        self.assertEqual(seen, ["\n".join(self.plan.render(k)) for k in self.plan.grid()])
        self.assertEqual(label(curve), 3)
        self.assertEqual(label({10: 1.0, 3: 1.0}), 3)
        self.assertIsNone(label({1: 0.0, 3: 0.0}))

    def test_matched_comparisons(self):
        result = compare(
            self.plan, [], lambda *_: 2, ["Harbor"], lambda t: Reply(("Harbor",), 7, 0.1)
        )
        self.assertEqual(set(result), {"host", "anchor", "anchor_acp"})
        self.assertEqual(result["anchor_acp"]["used_k"], 2)
        self.assertEqual(result["host"]["answer_tokens"], 7)

    def test_extra_tokens_only_counted_once(self):
        rows = compare(
            self.plan,
            [],
            lambda *_: 2,
            ["Harbor"],
            lambda t: Reply(("Harbor",), 7, 0.1),
            extra_tokens={"anchor": 4, "anchor_acp": 5},
        )
        self.assertEqual([r["online_tokens"] for r in rows.values()], [7, 11, 12])

    def test_matched_rank_controls(self):
        rows = ranking_controls(
            "director",
            self.pool,
            count_tokens=len,
            cross_encoder=lambda q, docs: [0.6, 0.7, 0.9],
            cap=30,
        )
        self.assertEqual({len(v) for v in rows.values()}, {1})
        self.assertNotEqual(rows["BM25"], rows["Cross-Encoder"])

    def test_matched_budget_controls(self):
        rows = budget_controls(self.plan, 2.0, fixed=1, ratio=0.5, mass=1.0)
        self.assertEqual(rows["ACP"], self.plan.render(2))
        self.assertEqual(rows["Ratio-K"], rows["ACP"])
        self.assertEqual(len(rows["Fixed-K"]), 1)
