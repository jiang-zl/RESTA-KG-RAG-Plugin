"""Common adapter mechanics. Parse only retrieval output and never run a host answer call."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping

from ..schema import parts, triple


def call_sync(fn, *args, **kwargs):
    value = fn(*args, **kwargs)
    if inspect.isawaitable(value):
        if inspect.iscoroutine(value):
            value.close()
        raise TypeError("Async callback supplied. Use aquery() or ainspect().")
    return value


async def call_async(fn, *args, **kwargs):
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    value = await asyncio.to_thread(fn, *args, **kwargs)
    return await value if inspect.isawaitable(value) else value


def fact(row) -> str:
    if isinstance(row, str):
        parts(row)
        return row
    if not isinstance(row, (list, tuple)) or len(row) != 3:
        raise ValueError("Expected three fields per grounded triple")
    return triple(*row)


def relationship(row, source, target, *columns):
    """Keep entity identifiers stable and flatten line breaks in free text."""
    if not isinstance(row, Mapping):
        raise ValueError("Expected a relationship record")
    for key in columns:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return triple(row[source], " ".join(value.split()), row[target])
    raise ValueError("Missing relation label or description")


class HostAdapter:
    """Framework-specific subclasses choose a retrieval function and parse its result."""

    name: str
    kind = "edge"

    def __init__(self, host, *, encoder, options=None):
        if not callable(getattr(encoder, "pool", None)):
            raise TypeError("Expected an encoder with pool(question, triples, **fields)")
        self.host = host
        self.encoder = encoder
        self.options = dict(options or {})

    def binding(self, question, *, asynchronous=False):
        if self.host is None:
            raise ValueError("No retriever registered. Use optimize(question, candidates)")
        if not callable(self.host):
            raise TypeError(f"{self.name} needs a retrieval callback taking one question")
        return self.host, (question,), self.options

    def parse(self, question, raw):
        raise NotImplementedError

    def retrieve(self, question):
        fn, args, kwargs = self.binding(question)
        return self.parse(question, call_sync(fn, *args, **kwargs))

    async def aretrieve(self, question):
        fn, args, kwargs = self.binding(question, asynchronous=True)
        raw = await call_async(fn, *args, **kwargs)
        return await asyncio.to_thread(self.parse, question, raw)
