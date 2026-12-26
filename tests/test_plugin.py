import math
import unittest

from examples.quickstart import make_pool
from resta import (
    Anchor,
    Optimizer,
    Pool,
    Profile,
    expand_lines,
    prepare,
    preset,
    select,
    triple,
)
from resta.impl.context import Format


class AnchorTests(unittest.TestCase):
    def test_bridge_moves_without_adding_candidates(self):
        p = make_pool()
        ranked = Anchor().rerank(p)
        self.assertEqual(ranked.indices, (0, 2, 1))
        self.assertLess(ranked.scores[1], ranked.scores[0])
        self.assertTrue(p.triples[1].startswith("<Nova>"))
        self.assertEqual(Anchor(anchors=0).rerank(p).indices, (0, 1, 2))
        self.assertEqual(Anchor().rerank(Pool(p.triples, p.scores, {})).indices, (0, 1, 2))

    def test_empty_and_tied(self):
        p = make_pool()
        self.assertEqual(Anchor().rerank(Pool([], [])).indices, ())
        self.assertEqual(Anchor().rerank(Pool(p.triples, [1, 1, 1])).indices, (0, 1, 2))

    def test_invalid_input(self):
        p = make_pool()
        for data in [
            (["bad"], [1]),
            (p.triples, [1]),
            (p.triples, [1, math.nan, 0]),
            ([p.triples[0]] * 2, [1, 2]),
            (["<a><b><>"], [0.1]),
        ]:
            with self.assertRaises(ValueError):
                Pool(*data)
        with self.assertRaises(ValueError):
            Pool(p.triples, p.scores, probabilities=[0.8, 0.9, 0.1])
        with self.assertRaises(ValueError):
            Pool(p.triples, p.scores, paths=[[0, -1, 1, 2]])

    def test_expansion_is_opt_in_and_deduplicated(self):
        p = make_pool()
        neighbors = [
            ("Ren", "birthplace", "Bay"),
            ("Ren", "birthplace", "Valley"),
            ("Ren", "unknown", "Beach"),
        ]
        extra = p.expand(
            lambda _: neighbors, lambda facts: [0.6] * len(facts), anchors=1, per_relation=1
        )
        self.assertEqual(len(extra.triples), 4)
        self.assertEqual(extra.triples[:3], p.triples)
        self.assertEqual(extra.scores[-1], 0.6)

    def test_pruned_probabilities_do_not_override_host(self):
        p = make_pool()
        native = Pool(p.triples, p.scores, probabilities=[0.99, 0.9, 0.01])
        self.assertEqual(Anchor().rerank(native).indices, (0, 1, 2))

    def test_whole_paths_share_one_edge(self):
        a, b, c = make_pool().triples
        pool = Pool.from_paths([[a, c], [a, b]], {a: 0.9, b: 0.1, c: 0.8})
        profile = Profile(kind="path")
        plan = prepare("q", pool, count_tokens=len, profile=profile)
        self.assertEqual(plan.ends, (2, 3))
        self.assertEqual(plan.snap(0.9), 2)
        self.assertEqual(plan.fixed(1), 0)
        self.assertEqual(plan.grid(), [2, 3])
        self.assertEqual(plan.native, (a, c, a, b))
        self.assertEqual(plan.facts, (a, c, b))
        with self.assertRaises(ValueError):
            plan.render(1)
        small = prepare("q", pool, count_tokens=len, profile=profile, cap=len(a))
        self.assertEqual(small.n, 0)
        self.assertEqual(small.grid(), [])

    def test_cap_includes_newlines(self):
        p = make_pool()
        plan = prepare("q", p, count_tokens=len, cap=len(p.triples[0]) + len(p.triples[2]))
        self.assertEqual(plan.n, 1)
        self.assertEqual(plan.snap(999), 1)
        with self.assertRaises(ValueError):
            plan.snap(float("inf"))

    def test_no_fixed_grid_at_inference(self):
        p = Pool([triple("A", "r", str(i)) for i in range(211)], [0.7] * 211)
        result = Optimizer(lambda vector, plan: 7.2, len, cap=10000)("q", [], p)
        self.assertEqual(result.used_k, 8)
        self.assertEqual(result.predicted_k, 8)
        self.assertEqual(prepare("q", p, count_tokens=len, cap=10000).n, 200)

    def test_empty_pool_skips_predictor(self):
        call = Optimizer(lambda *_: self.fail("predictor called"), len)
        self.assertEqual(call("", [], Pool([], [])).text, "")

    def test_compaction_is_reversible_and_strictly_shorter(self):
        fmt = Format(len)
        for group in (
            [triple("Alpha" * 8, "relation", str(i)) for i in range(9)],
            [triple(str(i), "relation", "Omega" * 8) for i in range(9)],
        ):
            out = fmt.compact(group)
            self.assertLess(fmt.size(out), fmt.size(group))
            self.assertEqual(expand_lines(out), tuple(group))
        unsafe = (triple("Alpha" * 40, "r", "x | y"), triple("Alpha" * 40, "r", "z"))
        self.assertEqual(fmt.compact(unsafe), unsafe)
        self.assertEqual(fmt.compact(make_pool().triples), make_pool().triples)

    def test_host_abstention_keeps_the_prediction_visible(self):
        p = make_pool()
        p = Pool(p.triples, p.scores, probabilities=[0.85, 0.8, 0.2])
        plan = prepare("", p, count_tokens=len, profile=preset("webqsp", "SubgraphRAG"))
        result = select(plan, 1)
        self.assertEqual(result.route, "host")
        self.assertEqual(result.predicted_k, 1)
        self.assertEqual(result.used_k, 3)
        self.assertEqual(select(plan, 1, guard=False).used_k, 1)

    def test_path_fallback_is_lossless(self):
        a, b, c = make_pool().triples
        p = Pool.from_paths([[a, c], [a, b]], {a: 0.9, b: 0.1, c: 0.8})
        plan = prepare("q", p, count_tokens=len, topics=["Ren"], profile=preset("webqsp", "RoG"))
        self.assertEqual(select(plan, 1).route, "host")
        self.assertEqual(select(plan, 1).triples, plan.native)
