"""Register a retriever once and query the returned handle."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from os import PathLike

from .adapters import adapt
from .adapters.base import call_async, call_sync
from .impl.optimizer import Optimizer
from .interfaces import Adapter, BudgetPredictor, Result
from .schema import Profile, TokenCounter, preset


@dataclass(frozen=True)
class RESTA:
    """A binding scoped to one host. There is no process-wide registry."""

    adapter: Adapter
    optimizer: Optimizer
    generate: Callable | None = None

    @classmethod
    def register(
        cls,
        name: str = "generic",
        host=None,
        *,
        encoder,
        acp: BudgetPredictor | str | PathLike,
        count_tokens: TokenCounter,
        generate: Callable | None = None,
        dataset: str | None = None,
        options: dict | None = None,
        cap: int = 2048,
    ) -> RESTA:
        """Bind a framework or a generic retriever, with a checkpoint directory or loaded predictor."""
        adapter = adapt(name, host, encoder=encoder, options=options)
        if dataset and adapter.name == "generic":
            raise ValueError("Omit dataset for a generic host. Train ACP on your own candidates.")
        profile = preset(dataset, adapter.name) if dataset else Profile(kind=adapter.kind)
        if isinstance(acp, (str, PathLike)):
            from .impl.prune.acp import ACP

            acp = ACP.load(acp)
        if not callable(acp) or not callable(count_tokens):
            raise TypeError("Provide an ACP predictor or directory and a token counter")
        if generate is not None and not callable(generate):
            raise TypeError("generate must accept (question, evidence_text)")
        return cls(adapter, Optimizer(acp, count_tokens, profile=profile, cap=cap), generate)

    def optimize(self, question: str, candidates, *, topics=()) -> Result:
        """Optimize an existing graph result without calling the retriever or generator."""
        parse = getattr(self.adapter, "parse", None)
        if not callable(parse):
            raise TypeError("For inline use, implement adapter.parse(question, candidates)")
        vector, pool = parse(question, candidates)
        return self.optimizer(question, vector, pool, topics=topics)

    def inspect(self, question: str, *, topics=()) -> Result:
        """Retrieve and optimize without asking the answer model."""
        vector, pool = call_sync(self.adapter.retrieve, question)
        return self.optimizer(question, vector, pool, topics=topics)

    async def ainspect(self, question: str, *, topics=()) -> Result:
        fetch = getattr(self.adapter, "aretrieve", self.adapter.retrieve)
        vector, pool = await call_async(fetch, question)
        return await asyncio.to_thread(self.optimizer, question, vector, pool, topics=topics)

    def query(self, question: str, *, topics=(), details: bool = False):
        """Pass only the selected context to generate. Return its answer or (answer, Result)."""
        if self.generate is None:
            raise ValueError("Set generate= at registration or use inspect()")
        evidence = self.inspect(question, topics=topics)
        answer = call_sync(self.generate, question, evidence.text)
        return (answer, evidence) if details else answer

    async def aquery(self, question: str, *, topics=(), details: bool = False):
        if self.generate is None:
            raise ValueError("Set generate= at registration or use ainspect()")
        evidence = await self.ainspect(question, topics=topics)
        answer = await call_async(self.generate, question, evidence.text)
        return (answer, evidence) if details else answer
