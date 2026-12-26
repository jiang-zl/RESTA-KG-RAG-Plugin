"""Minimal integration for Python retrievers and JSON services."""

from collections.abc import Iterable, Mapping

from .base import HostAdapter, fact


class Generic(HostAdapter):
    """Accept a retrieval callback or an object exposing retrieve/aretrieve."""

    name = "generic"

    def __init__(self, host, *, encoder, options=None):
        super().__init__(host, encoder=encoder, options=options)
        if host is not None and not (
            callable(host)
            or any(callable(getattr(host, key, None)) for key in ("retrieve", "aretrieve"))
        ):
            raise TypeError(
                "Expose retrieve(question), aretrieve(question) or pass a retrieval function"
            )

    def binding(self, question, *, asynchronous=False):
        names = ("aretrieve", "retrieve") if asynchronous else ("retrieve", "aretrieve")
        for key in names:
            fn = getattr(self.host, key, None)
            if callable(fn):
                return fn, (question,), self.options
        return super().binding(question, asynchronous=asynchronous)

    def parse(self, question, raw):
        relation_scores = None
        if isinstance(raw, Mapping):
            if "triples" not in raw:
                raise ValueError("Expected a 'triples' array before answer generation")
            relation_scores = raw.get("relation_scores")
            if relation_scores is not None and not isinstance(relation_scores, Mapping):
                raise ValueError("relation_scores must map relation names to numeric scores")
            raw = raw["triples"]
        if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes, Mapping)):
            raise ValueError(
                "Return a sequence of triples, not a generated answer or document text"
            )
        facts = {}
        for row in raw:
            if isinstance(row, Mapping):
                if not {"head", "relation", "tail"} <= row.keys():
                    raise ValueError("A triple record needs head, relation and tail")
                row = (row["head"], row["relation"], row["tail"])
            facts[fact(row)] = None
        return self.encoder.pool(question, tuple(facts), relation_scores=relation_scores)
