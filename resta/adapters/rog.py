"""RoG grounded paths. Relation-only plans do not identify evidence."""

from collections.abc import Mapping

from .base import HostAdapter, fact


class RoG(HostAdapter):
    name = "RoG"
    kind = "path"

    def parse(self, question, raw):
        if isinstance(raw, Mapping):
            if "paths" not in raw:
                raise ValueError("Provide retrieved paths, not predicted relation sequences")
            raw = raw["paths"]
        index, paths = {}, []
        for chain in raw:
            if isinstance(chain, (str, bytes, Mapping)):
                raise ValueError("Each path must be a sequence of grounded triples")
            path = []
            for edge in chain:
                line = fact(edge)
                path.append(index.setdefault(line, len(index)))
            if not path:
                raise ValueError("Empty path. Use [] for no retrieved paths")
            paths.append(tuple(path))
        return self.encoder.pool(question, tuple(index), paths=tuple(paths))
