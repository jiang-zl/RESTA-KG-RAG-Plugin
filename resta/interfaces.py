"""Small contracts for integrations. No framework SDK imports."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from .schema import Pool

if TYPE_CHECKING:
    from .impl.context import Prepared


class Adapter(Protocol):
    """Return the question vector and a scored pool in host order."""

    def retrieve(self, question: str) -> tuple[Sequence[float], Pool]: ...


class BudgetPredictor(Protocol):
    """Predict a prefix length after reranking."""

    def __call__(self, vector: Sequence[float], plan: Prepared) -> float: ...


@dataclass(frozen=True)
class Result:
    """Evidence used by the answer model. Tokens refer to the evidence text only."""

    raw_k: float
    predicted_k: int
    route: str
    reason: str
    triples: tuple[str, ...]
    lines: tuple[str, ...]
    tokens: int

    @property
    def used_k(self) -> int:
        return len(self.triples)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)
