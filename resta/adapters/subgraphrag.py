"""SubgraphRAG per-question scored triples. Receive records, never load arbitrary artifacts."""

from collections.abc import Mapping

from .base import HostAdapter, fact


class SubgraphRAG(HostAdapter):
    name = "SubgraphRAG"

    def parse(self, question, raw):
        rows = raw["scored_triples"] if isinstance(raw, Mapping) else raw
        scored = []
        for h, r, t, value in rows:
            number = float(value)
            if not 0 <= number <= 1:
                raise ValueError("Expected edge probabilities in [0, 1]")
            scored.append((fact((h, r, t)), number))
        # Stable native order for ties, including duplicated edges with different scores.
        scores = {}
        for key, number in sorted(scored, key=lambda pair: -pair[1]):
            scores.setdefault(key, number)
            if len(scores) == 100:
                break
        return self.encoder.pool(question, tuple(scores), probabilities=tuple(scores.values()))
