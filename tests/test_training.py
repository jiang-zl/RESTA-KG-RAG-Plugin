import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from examples.quickstart import make_pool
from resta import prepare
from resta.evaluation.metrics import Reply


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "install resta[acp]")
class TrainingTests(unittest.TestCase):
    def setUp(self):
        import torch

        torch.set_num_threads(1)
        self.pool = make_pool()
        self.plan = prepare("q", self.pool, topics=["Orion"], count_tokens=len)

    def test_proxy_and_masks(self):
        from resta.impl.prune.acp import DIM, features
        from resta.impl.prune.training import support_budget

        a, _, c = self.pool.triples
        self.assertEqual(support_budget(self.plan, paths={"Harbor": [[a, c]]}), 2)
        self.assertEqual(support_budget(self.plan, answers=["Harbor"]), 2)
        self.assertIsNone(support_budget(self.plan, answers=["missing"]))
        f = features(self.plan)
        self.assertEqual(f.shape, (DIM,))
        self.assertEqual(f[-6:].sum(), 1)
        self.assertEqual(f[1400:1600].sum(), 3)

    def test_supervised_fit_seed_and_roundtrip(self):
        from resta.impl.prune.acp import ACP
        from resta.impl.prune.training import Example, fit

        q = [0.1, 0.2]
        data = [Example(q, self.plan, 2)]
        model = fit(data, epochs=1, seeds=(17,))
        self.assertEqual(model(q, self.plan), fit(data, epochs=1, seeds=(17,))(q, self.plan))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "weights"
            model.save(path)
            reloaded = ACP.load(path, seeds=(17,))
            self.assertEqual(model(q, self.plan), reloaded(q, self.plan))
            with self.assertRaises(ValueError):
                reloaded([1.0], self.plan)
            with self.assertRaises(FileExistsError):
                model.save(path)
        with self.assertRaises(ValueError):
            fit([Example(q, self.plan, None)])

    def test_local_driver(self):
        from examples.reproduce import evaluate, rows, train

        class Local:
            count_tokens = staticmethod(len)

            @staticmethod
            def generate(messages):
                ok = "birthplace" in messages[1]["content"]
                return Reply(("Harbor",) if ok else (), 9, 0.01)

        record = dict(
            vector=[0.1, 0.3],
            question="Where?",
            topics=["Orion"],
            answers=["Harbor"],
            pool=dict(
                triples=self.pool.triples,
                scores=self.pool.scores,
                relation_scores=dict(self.pool.relation_scores),
            ),
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.jsonl"
            path.write_text(json.dumps(dict(record, split="train")), encoding="utf8")
            weights = Path(d) / "model"
            with self.assertRaises(ValueError):
                list(rows(path, "test"))
            train(rows(path, "train"), Local, weights, pretrain_epochs=1, epochs=1)
            path.write_text(json.dumps(dict(record, split="test")), encoding="utf8")
            out = list(evaluate(rows(path, "test"), Local, weights))
            self.assertEqual(len(out), 3)
            self.assertEqual(out[0]["answer_tokens"], 9)
