"""Microsoft GraphRAG Local Search and the paper's line-based graph retriever."""

from collections.abc import Mapping

from .base import HostAdapter, fact, relationship


class GraphRAG(HostAdapter):
    name = "GraphRAG"

    def binding(self, question, *, asynchronous=False):
        if callable(getattr(self.host, "build_context", None)):
            return self.host.build_context, (), {**self.options, "query": question}
        if callable(getattr(self.host, "retrieve_knowledge", None)):
            return self.host.retrieve_knowledge, (question,), self.options
        return super().binding(question, asynchronous=asynchronous)

    def parse(self, question, raw):
        scores = None
        if isinstance(raw, str):
            facts = [fact(line) for line in raw.splitlines() if line.strip()]
        elif isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], Mapping):
            facts = [fact(row) for row in raw[0]]
            scores = raw[1]
        else:
            records = getattr(raw, "context_records", raw)
            if not isinstance(records, Mapping):
                raise ValueError("Expected a Local Search context builder result")
            if records and not {"relationships", "entities"} & records.keys():
                raise ValueError("No Local Search relationship records in this result")
            rows = records.get("relationships", [])
            if hasattr(rows, "to_dict"):
                rows = rows.to_dict(orient="records")
            facts = [
                relationship(row, "source", "target", "relation", "description")
                for row in rows
                if row.get("in_context", True)
            ]
        return self.encoder.pool(question, tuple(dict.fromkeys(facts)), relation_scores=scores)
