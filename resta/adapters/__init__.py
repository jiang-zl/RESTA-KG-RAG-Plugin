"""Use adapt() to collect candidates before an ACP model is available."""

from .generic import Generic
from .graphrag import GraphRAG
from .http import HTTPService
from .lightrag import LightRAG
from .rog import RoG
from .subgraphrag import SubgraphRAG

__all__ = ["adapt", "Generic", "HTTPService", "LightRAG", "GraphRAG", "RoG", "SubgraphRAG"]

_BUILTINS = {cls.name.lower(): cls for cls in (Generic, LightRAG, GraphRAG, RoG, SubgraphRAG)}


def adapt(name: str, host, *, encoder, options=None):
    if name.lower() not in _BUILTINS:
        raise ValueError(f"Unknown adapter {name!r}. Choose {', '.join(_BUILTINS)}")
    return _BUILTINS[name.lower()](host, encoder=encoder, options=options)
