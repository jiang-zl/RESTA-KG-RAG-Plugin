"""Paired controls for single-edge candidate pools."""

import re
from bisect import bisect_left
from collections import Counter
from itertools import accumulate
from math import ceil, isfinite, log1p
from statistics import mean

from resta.impl.context import Format, Prepared
from resta.impl.rerank.anchor import Anchor
from resta.schema import Pool, parts


def _text(t):
    h, r, b = parts(t)
    return " ".join([h, re.sub(r"[._/]+", " ", r), b])


def _bm25(question, docs, k1=1.2, b=0.75):
    """Each question's candidate pool is its own corpus."""

    def words(s):
        return Counter(re.findall(r"[^\W_]+", s.casefold()))

    if not docs:
        return []
    q = words(question)
    ts = list(map(words, docs))
    df = Counter(word for t in ts for word in q if word in t)
    idf = {w: log1p((len(ts) - df[w] + 0.5) / (df[w] + 0.5)) for w in q}
    avg = mean(sum(t.values()) for t in ts) or 1
    scores = []
    for t in ts:
        norm = k1 * (1 - b + b * sum(t.values()) / avg)
        scores.append(
            sum(cnt * idf[w] * (k1 + 1) * t[w] / (t[w] + norm) for w, cnt in q.items() if w in t)
        )
    return scores


def ranking_controls(
    question: str, pool: Pool, *, count_tokens, cross_encoder, topics=(), k=20, cap=2048
):
    """cross_encoder(question, documents) returns one score per candidate in input order."""
    if pool.paths is not None or k < 1:
        raise ValueError("Use a flat pool and a positive fixed budget")
    docs = list(map(_text, pool.triples))

    def rank(scores):
        if len(scores) != len(docs) or not all(map(isfinite, scores)):
            raise ValueError("Invalid relevance scores")
        return sorted(range(len(scores)), key=lambda i: -scores[i])

    orders = {
        "Anchor": Anchor().rerank(pool, topics).indices,
        "BM25": rank(_bm25(question, docs)),
        "Cross-Encoder": rank(list(cross_encoder(question, docs)) if docs else []),
    }
    if pool.probabilities is not None:
        orders["native"] = range(len(docs))
    fmt = Format(count_tokens, cap)
    # If any arm hits the hard token cap, reduce the fact count for every arm.
    k = min(k, len(docs))
    while True:
        out = {key: tuple(pool.triples[i] for i in ids[:k]) for key, ids in orders.items()}
        if all(fmt.size(lines) <= cap for lines in out.values()):
            return out
        k -= 1


def budget_controls(plan: Prepared, prediction: float, *, fixed: int, ratio: float, mass: float):
    """All arms share the same post-Anchor order and serializer. No routing."""
    if plan.profile.kind == "path" or fixed < 1 or not (0 < ratio <= 1 and 0 < mass <= 1):
        raise ValueError("Invalid flat-pool budget controls")

    def fraction(p):
        return min(plan.n, ceil(p * plan.n - 1e-12))

    low = min(plan.scores, default=0.0)
    cumulative = list(accumulate(max(0.0, s - low) for s in plan.scores))
    k = fraction(mass)
    if cumulative and cumulative[-1] > 1e-12:
        k = bisect_left(cumulative, cumulative[-1] * mass) + 1
    cuts = {
        "Fixed-K": min(fixed, plan.n),
        "Ratio-K": fraction(ratio),
        "Score-K": k,
        "ACP": plan.snap(prediction),
    }
    return {key: plan.render(n) for key, n in cuts.items()}
