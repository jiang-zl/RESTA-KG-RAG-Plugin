"""Whole-path truncation, deduplication and reversible display formatting."""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass, field
from numbers import Integral

from resta.impl.rerank.anchor import Anchor
from resta.impl.rerank.ordering import arrange
from resta.schema import MAX_K, Pool, Profile, TokenCounter, parts, triple

LEGEND = "Each row is subject <relation> object. A vertical bar lists values on one side."
SEP = " | "
GRID = (1, 3, 5, 10, 20, 35, 50, 65, 80, 95, 110, 130, 150, 175, 200)


def expand_lines(lines) -> tuple[str, ...]:
    """Decode the *display* only. No graph lookup takes place."""
    if not lines or lines[0] != LEGEND:
        return tuple(lines)
    out = []
    for line in lines[1:]:
        a, rest = line.split(" <", 1)
        r, b = rest.split("> ", 1)
        if SEP in a and SEP in b:
            raise ValueError("Ambiguous relation list")
        out.extend(triple(h, r, t) for h in a.split(SEP) for t in b.split(SEP))
    return tuple(out)


@dataclass(frozen=True)
class Format:
    count_tokens: TokenCounter
    cap: int = 2048

    def __post_init__(self):
        if not isinstance(self.cap, int) or self.cap <= 0 or self.size(()) != 0:
            raise ValueError("Use a positive cap and a tokenizer without special tokens")

    def size(self, lines) -> int:
        n = self.count_tokens("\n".join(lines))
        if not isinstance(n, Integral) or n < 0:
            raise ValueError("Token count must be a nonnegative integer")
        return int(n)

    def compact(self, raw) -> tuple[str, ...]:
        """Only group contiguous runs. Preserve the exact ordered sequence on decoding."""
        raw = tuple(raw)
        rows = [parts(e) for e in raw]
        if any(x != x.strip() or any(c in x for c in "<>|") for row in rows for x in row):
            return raw
        buf = [LEGEND]
        i = 0
        while i < len(rows):
            h, r, t = rows[i]
            j = k = i + 1
            limit = min(i + 5, len(rows))
            while j < limit and rows[j][:2] == [h, r]:
                j += 1
            while k < limit and rows[k][1:] == [r, t]:
                k += 1
            if j > i + 1:
                t = SEP.join(v[2] for v in rows[i:j])
                i = j
            else:
                h = SEP.join(v[0] for v in rows[i:k])
                i = k
            buf.append(f"{h} <{r}> {t}")
        if len(buf) - 1 >= len(raw) or self.size(buf) >= self.size(raw):
            return raw
        if expand_lines(buf) != raw:
            raise ValueError("Irreversible evidence format")
        return tuple(buf)


@dataclass(frozen=True)
class Prepared:
    profile: Profile
    facts: tuple[str, ...]
    scores: tuple[float, ...]
    ends: tuple[int, ...]
    roots: frozenset[str]
    native: tuple[str, ...]
    fmt: Format = field(repr=False)

    @property
    def n(self):
        return len(self.facts)

    def snap(self, value: float) -> int:
        if not math.isfinite(value):
            raise ValueError("Nonfinite ACP output")
        if not self.n:
            return 0
        return self.ends[bisect_left(self.ends, min(self.n, max(1, math.ceil(value))))]

    def fixed(self, k: int) -> int:
        """A hard baseline limit rounds down, unlike a neural target."""
        return max((end for end in self.ends if end <= k), default=0)

    def grid(self) -> list[int]:
        return sorted({self.snap(k) for k in GRID}) if self.n else []

    def render(self, k: int, *, merge: bool = True) -> tuple[str, ...]:
        if k != 0 and k not in self.ends:
            raise ValueError("Incomplete path or unavailable prefix")
        prefix = self.facts[:k]
        return self.fmt.compact(prefix) if merge else prefix


def native_prefix(pool, fmt):
    """Host order, including repeated path edges. Only the path host has no fixed K."""
    out = []
    paths = (
        pool.paths if pool.paths is not None else ((i,) for i in range(min(20, len(pool.triples))))
    )
    for path in paths:
        candidate = out + [pool.triples[i] for i in path]
        if fmt.size(candidate) > fmt.cap:
            break
        out = candidate
    return tuple(out)


_DEFAULT_PROFILE = Profile()
_DEFAULT_ANCHOR = Anchor()


def prepare(
    question: str,
    pool: Pool,
    *,
    count_tokens: TokenCounter,
    topics=(),
    profile=_DEFAULT_PROFILE,
    anchor=_DEFAULT_ANCHOR,
    cap: int = 2048,
) -> Prepared:
    """The only preparation path, shared by offline labeling and online serving."""
    if (pool.paths is not None) != (profile.kind == "path"):
        raise ValueError("Use a path profile for a pool of paths")
    if (
        profile.domain in ("webqsp", "cwq")
        and profile.kind == "edge"
        and pool.probabilities is None
    ):
        raise ValueError("SubgraphRAG requires its original probabilities")
    if isinstance(topics, str):
        raise TypeError("Pass an iterable of entity names, not one string")
    topics = tuple(topics)
    fmt = Format(count_tokens, cap)
    ranking = anchor.rerank(pool, topics)
    pos = {j: i for i, j in enumerate(ranking.indices)}
    if pool.paths is not None:
        ids = sorted(pool.paths, key=lambda u: max(pos[i] for i in u))
    else:
        ids = [(i,) for i in ranking.indices]
    units = [[pool.triples[i] for i in u] for u in ids]
    values = [ranking.scores[pos[i]] for u in ids for i in u]
    units, values, roots = arrange(profile, question, topics, units, values)
    seen = set()
    raw, scores, ends = [], [], []
    offset = 0
    for unit in units:
        before = len(raw)
        for fact in unit:
            if fact not in seen:
                raw.append(fact)
                scores.append(values[offset])
                seen.add(fact)
            offset += 1
        if len(raw) > MAX_K:
            break
        if len(raw) > before:
            ends.append(len(raw))
    # Check complete prefixes before merging. A cap can leave zero admissible paths.
    if ends and fmt.size(raw[: ends[-1]]) > cap:
        lo, hi = 0, len(ends)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if fmt.size(raw[: ends[mid - 1]]) <= cap:
                lo = mid
            else:
                hi = mid
        ends = ends[:lo]
    n = ends[-1] if ends else 0
    return Prepared(
        profile,
        tuple(raw[:n]),
        tuple(scores[:n]),
        tuple(ends),
        roots,
        native_prefix(pool, fmt),
        fmt,
    )
