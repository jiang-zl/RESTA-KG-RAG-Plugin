"""Executable examples of the supported retrieval contracts."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from resta import RESTA, Optimizer, Pool, triple
from resta.adapters import adapt
from resta.evaluation import make_record


class Scores:
    def pool(self, question, triples, **fields):
        return [0.7], Pool(triples, [0.9 - i / 100 for i in range(len(triples))], **fields)


def bind(name, host, **kw):
    return RESTA.register(name, host, encoder=Scores(), acp=lambda v, p: 1, count_tokens=len, **kw)


class AdapterTests(unittest.TestCase):
    def test_lightrag_one_retrieval_including_details(self):
        row = {"src_id": "A", "tgt_id": "B", "keywords": "directed", "description": "ignored"}
        data = {"status": "success", "data": {"relationships": [row, row]}}
        host = SimpleNamespace(query_data=Mock(return_value=data), query=Mock())
        generate = Mock(return_value="B")
        app = bind("LightRAG", host, options={"param": "p"}, generate=generate)
        answer, info = app.query("q", details=True)
        host.query_data.assert_called_once_with("q", param="p")
        host.query.assert_not_called()
        generate.assert_called_once_with("q", "<A><directed><B>")
        self.assertEqual((answer, info.used_k, info.tokens), ("B", 1, len(info.text)))
        self.assertEqual(app.inspect("q"), info)
        self.assertEqual(generate.call_count, 1)

    def test_empty_and_failed_retrieval(self):
        app = bind("lightrag", lambda q: {"relationships": []})
        self.assertEqual(app.inspect("q").used_k, 0)
        with self.assertRaisesRegex(ValueError, "generate"):
            app.query("q")
        generate = Mock()
        with self.assertRaisesRegex(RuntimeError, "retrieval"):
            bind("lightrag", lambda q: {"status": "failure"}, generate=generate).query("q")
        generate.assert_not_called()

    def test_graphrag_native_and_empty(self):
        frame = Mock()
        frame.to_dict.return_value = [
            dict(source="a", target="b", description="starred\n in", in_context=True),
            dict(source="a", target="c", description="other", in_context=False),
        ]
        output = SimpleNamespace(context_records={"relationships": frame})
        host = SimpleNamespace(build_context=Mock(return_value=output))
        app = bind("GraphRAG", host, options={"top_k_relationships": 8})
        self.assertEqual(app.inspect("ask").text, "<a><starred in><b>")
        host.build_context.assert_called_once_with(query="ask", top_k_relationships=8)
        frame.to_dict.assert_called_once_with(orient="records")
        output.context_records = {"entities": []}
        self.assertEqual(app.inspect("empty").text, "")

    def test_paper_retrievers(self):
        text = "<a><r><b>"
        light = SimpleNamespace(retrieve_candidates=Mock(return_value=([text, text], {"r": 0.5})))
        a = adapt("lightrag", light, encoder=Scores())
        _, p = a.retrieve("q")
        self.assertEqual(p.triples, (text,))
        self.assertEqual(p.relation_scores, {"r": 0.5})
        light.retrieve_candidates.assert_called_once_with("q", top_k_entity=5, top_k_relation=10)
        graph = SimpleNamespace(retrieve_knowledge=lambda q: text + "\n")
        self.assertEqual(bind("graphrag", graph).inspect("q").text, text)

    def test_paths_keep_grounded_units(self):
        a, b, c = ("a", "r", "b"), ("b", "s", "c"), ("b", "s", "d")
        app = bind("RoG", lambda q: [[a, b], [a, c]])
        vector, p = app.adapter.retrieve("q")
        self.assertEqual(p.paths, ((0, 1), (0, 2)))
        self.assertEqual(app.inspect("q").triples, (triple(*a), triple(*b)))
        self.assertEqual(vector, [0.7])
        with self.assertRaises(ValueError):
            bind("rog", lambda q: [["r", "s"]]).inspect("q")
        with self.assertRaises(ValueError):
            bind("rog", lambda q: {"predicted_paths": [["r", "s"]]}).inspect("q")

    def test_subgraphrag_preserves_ties_probabilities_and_schema(self):
        rows = [("a", "r", "b", 0.3), ("a", "r", "c", 0.8), ("a", "r", "b", 0.8)]
        app = bind("SubgraphRAG", lambda q: {"scored_triples": rows}, dataset="webqsp")
        vector, p = app.adapter.retrieve("q")
        self.assertEqual(p.triples, ("<a><r><c>", "<a><r><b>"))
        self.assertEqual(p.probabilities, (0.8, 0.8))
        self.assertNotEqual(p.probabilities, p.scores)
        row = make_record(
            "q", vector, p, answers=["a"], split="train", dataset="webqsp", host="SubgraphRAG"
        )
        self.assertEqual(Pool(**json.loads(json.dumps(row))["pool"]), p)
        with self.assertRaises(ValueError):
            bind("subgraphrag", lambda q: [("a", "b", "c", 1.1)]).inspect("q")

    def test_no_global_registry_and_no_query_only_host(self):
        with self.assertRaises(ValueError):
            bind("other", object())
        with self.assertRaises(ValueError):
            bind("RoG", lambda q: [], dataset="metaqa_1hop")
        with self.assertRaises(TypeError):
            bind("lightrag", SimpleNamespace(query=lambda q: "answer")).inspect("q")
        a = bind("rog", lambda q: [[("a", "r", "b")]])
        b = bind("rog", lambda q: [])
        self.assertEqual((a.inspect("q").used_k, b.inspect("q").used_k), (1, 0))

    def test_private_adapter(self):
        class Local:
            def retrieve(self, question):
                return [0.1], Pool(["<a><r><b>"], [0.8])

        rag = RESTA(Local(), Optimizer(lambda v, p: p.n, len), lambda q, t: t)
        self.assertEqual(rag.query("q"), "<a><r><b>")


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_prefer_native_async(self):
        async def edges(q):
            return {"data": {"relationships": [dict(src_id="a", tgt_id="b", description="r")]}}

        async def generate(q, t):
            return q + t

        host = SimpleNamespace(aquery_data=edges, query_data=Mock(side_effect=AssertionError))
        app = bind("lightrag", host, generate=generate)
        answer, info = await app.aquery("q", details=True)
        self.assertEqual(answer, "q" + info.text)
        host.query_data.assert_not_called()
        with self.assertRaisesRegex(TypeError, "aquery"):
            bind("lightrag", edges).inspect("q")

    async def test_sync_host_in_async_server(self):
        app = bind("rog", lambda q: [[("x", "r", "y")]], generate=lambda q, text: text)
        self.assertEqual(await app.aquery("q"), "<x><r><y>")
