"""RESTA public API. Neural dependencies are loaded only when requested."""

from .adapters import HTTPService
from .api import RESTA
from .encoding import Encoder, token_counter
from .impl.context import Prepared, expand_lines, prepare
from .impl.optimizer import Optimizer, select
from .impl.rerank.anchor import Anchor, Ranking
from .interfaces import Adapter, BudgetPredictor, Result
from .schema import Pool, Profile, preset, triple

register = RESTA.register

__all__ = [
    "register",
    "HTTPService",
    "RESTA",
    "Adapter",
    "Encoder",
    "token_counter",
    "BudgetPredictor",
    "Result",
    "Optimizer",
    "Anchor",
    "Ranking",
    "Prepared",
    "prepare",
    "select",
    "Pool",
    "Profile",
    "preset",
    "triple",
    "expand_lines",
]
