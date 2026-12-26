"""Public registration for custom Python and HTTP retrievers."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import resta
from examples.http_service import demo_service
from examples.quickstart import QUESTION, DemoEncoder, answer, demo_budget, make_pool
from resta.adapters import HTTPService, adapt


def register(host, **kwargs):
    return resta.register(
        "generic", host, encoder=DemoEncoder(), acp=demo_budget, count_tokens=len, **kwargs
    )


class GenericTests(unittest.TestCase):
    def test_inline_never_fetches_or_generates(self):
        host = SimpleNamespace(retrieve=Mock(side_effect=AssertionError))
        gen = Mock(side_effect=AssertionError)
        rows = make_pool().triples
        one = register(host, generate=gen).optimize(QUESTION, rows)
        standalone = resta.register(encoder=DemoEncoder(), acp=demo_budget, count_tokens=len)
        self.assertEqual(one, standalone.optimize(QUESTION, rows))
        # Without relation hints the demo budget reaches the last fact.
        self.assertEqual(one.triples, rows)
        scored = {"triples": rows, "relation_scores": dict(make_pool().relation_scores)}
        weighted = standalone.optimize(QUESTION, scored)
        self.assertEqual(weighted.triples, (rows[0], rows[2]))
        self.assertEqual(weighted, register(lambda question: scored).inspect(QUESTION))
        with self.assertRaisesRegex(ValueError, "optimize"):
            standalone.inspect(QUESTION)
        with self.assertRaises(ValueError):
            standalone.optimize(QUESTION, [{"page_content": "no graph"}])
        host.retrieve.assert_not_called()
        gen.assert_not_called()

    def test_existing_sdk_and_http_alias(self):
        engine = SimpleNamespace(search=lambda q: make_pool().triples)
        rag = resta.register(
            host=engine.search,
            encoder=DemoEncoder(),
            acp=demo_budget,
            count_tokens=len,
            generate=answer,
        )
        self.assertEqual(rag.query(QUESTION), "Harbor")
        self.assertIs(resta.HTTPService, HTTPService)

    def test_python_host_with_three_record_formats(self):
        records = [
            ["Orion", "director", "Ren"],
            {"head": "Nova", "relation": "genre", "tail": "Western"},
            "<Ren><birthplace><Harbor>",
            ("Orion", "director", "Ren"),
        ]
        obj = SimpleNamespace(retrieve=Mock(return_value=records), query=Mock())
        app = register(obj, options={"limit": 4}, generate=answer)
        _, pool = app.adapter.retrieve(QUESTION)
        obj.retrieve.assert_called_once_with(QUESTION, limit=4)
        self.assertEqual(pool.triples, make_pool().triples)
        self.assertEqual(app.query(QUESTION), "Harbor")
        obj.query.assert_not_called()

    def test_custom_retrieval_function_and_data_export(self):
        config = dict(
            triples=make_pool().triples, relation_scores=dict(make_pool().relation_scores)
        )
        adapter = adapt("generic", lambda question: config, encoder=DemoEncoder())
        _, pool = adapter.retrieve(QUESTION)
        self.assertEqual(pool, make_pool())
        app = register(lambda q: [])
        self.assertEqual(app.inspect(QUESTION).used_k, 0)

    def test_unsupported_inputs_stop_before_answer(self):
        generator = Mock()
        with self.assertRaisesRegex(TypeError, "retrieve"):
            register(SimpleNamespace(query=lambda q: "Harbor"))
        for raw in [
            "Harbor",
            {"answer": "Harbor"},
            [{"text": "document"}],
            ["chunk"],
            ["unstructured text"],
        ]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                register(lambda q, raw=raw: raw, generate=generator).query(QUESTION)
        generator.assert_not_called()
        with self.assertRaisesRegex(ValueError, "dataset"):
            register(lambda q: [], dataset="webqsp")

    def test_two_remote_calls_with_optimized_context(self):
        with demo_service() as (url, calls):
            service = HTTPService(url)
            app = register(service, generate=service.generate)
            value, info = app.query(QUESTION, details=True)
            self.assertEqual(value, "Harbor")
            self.assertEqual(info.used_k, 2)
            self.assertNotIn("Nova", info.text)
            self.assertEqual(
                calls,
                [
                    ("/retrieve", {"question": QUESTION}),
                    ("/generate", {"question": QUESTION, "context": info.text}),
                ],
            )

    def test_retrieval_only_service_and_local_generation(self):
        with demo_service() as (url, calls):
            service = HTTPService(url, generate_path="/not-available")
            app = register(service, generate=answer)
            self.assertEqual(app.query(QUESTION), "Harbor")
            self.assertEqual(calls, [("/retrieve", {"question": QUESTION})])
            self.assertEqual(register(service).inspect(QUESTION).used_k, 2)
            self.assertEqual([path for path, _ in calls], ["/retrieve", "/retrieve"])

    def test_failed_http_retrieval_stops_before_generation(self):
        with demo_service() as (url, calls):
            service = HTTPService(url, retrieve_path="/missing")
            with self.assertRaisesRegex(RuntimeError, "404"):
                register(service, generate=service.generate).query(QUESTION)
            self.assertEqual(len(calls), 1)

    def test_invalid_http_config(self):
        for url in ["example.org", "file:///tmp/foo", "https://example.org/?foo=bar"]:
            with self.assertRaises(ValueError):
                HTTPService(url)


class GenericAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_object(self):
        async def search(question):
            return make_pool().triples

        async def generate(question, context):
            return answer(question, context)

        host = SimpleNamespace(aretrieve=search)
        self.assertEqual(await register(host, generate=generate).aquery(QUESTION), "Harbor")
