"""Compose reranking, ACP prediction and evidence selection."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from resta.impl.context import Prepared, expand_lines, prepare
from resta.impl.prune.routing import route
from resta.impl.rerank.anchor import Anchor
from resta.interfaces import BudgetPredictor, Result
from resta.schema import Pool, Profile, TokenCounter


def select(plan: Prepared, value: float, *, guard: bool = True) -> Result:
    k = plan.snap(value)
    if guard:
        branch, reason, raw, lines = route(plan, k)
    else:
        branch, reason, raw, lines = "acp", "neural", plan.facts[:k], plan.render(k)
    tokens = plan.fmt.size(lines)
    if tokens > plan.fmt.cap or expand_lines(lines) != raw:
        raise ValueError("Invalid evidence presentation")
    return Result(value, k, branch, reason, raw, lines, tokens)


@dataclass(frozen=True)
class Optimizer:
    predictor: BudgetPredictor
    count_tokens: TokenCounter
    profile: Profile = field(default_factory=Profile)
    anchor: Anchor = field(default_factory=Anchor)
    cap: int = 2048
    guard: bool = True

    def prepare(self, question: str, pool: Pool, *, topics=()) -> Prepared:
        return prepare(
            question,
            pool,
            topics=topics,
            count_tokens=self.count_tokens,
            profile=self.profile,
            anchor=self.anchor,
            cap=self.cap,
        )

    def __call__(self, question: str, vector: Sequence[float], pool: Pool, *, topics=()) -> Result:
        plan = self.prepare(question, pool, topics=topics)
        value = float(self.predictor(vector, plan)) if plan.n else 0.0
        return select(plan, value, guard=self.guard)
