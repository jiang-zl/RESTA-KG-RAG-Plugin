"""HKUDS LightRAG structured retrieval and the paper's flat candidate interface."""

from collections.abc import Mapping

from .base import HostAdapter, fact, relationship


class LightRAG(HostAdapter):
    name = "LightRAG"

    def binding(self, question, *, asynchronous=False):
        names = ("aquery_data", "query_data") if asynchronous else ("query_data", "aquery_data")
        for name in names:
            fn = getattr(self.host, name, None)
            if callable(fn):
                return fn, (question,), self.options
        if callable(getattr(self.host, "retrieve_candidates", None)):
            options = {"top_k_entity": 5, "top_k_relation": 10, **self.options}
            return self.host.retrieve_candidates, (question,), options
        return super().binding(question, asynchronous=asynchronous)

    def parse(self, question, raw):
        if isinstance(raw, Mapping):
            if raw.get("status", "success") != "success":
                raise RuntimeError("LightRAG retrieval failed")
            rows = raw.get("data", raw)["relationships"]
            facts = [relationship(r, "src_id", "tgt_id", "keywords", "description") for r in rows]
            scores = None
        elif isinstance(raw, tuple) and len(raw) == 2:
            rows, scores = raw
            facts = [fact(row) for row in rows]
        else:
            raise ValueError("Expected query_data output or (triples, relation_scores)")
        return self.encoder.pool(question, tuple(dict.fromkeys(facts)), relation_scores=scores)
