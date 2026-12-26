"""Topology-aware ordering before ACP. All moves preserve complete host units."""

import re
from collections import defaultdict

from resta.schema import parts

_ANON = re.compile(r"[mg]\.[A-Za-z0-9_]+")


def explicit(question, units):
    """Longest normalized whole-word span among retrieved endpoints. No lookup of QA labels."""

    def clean(v):
        return " ".join(v.casefold().split())

    q = " " + re.sub(r"\s+", " ", clean(question).strip("?!.")) + " "
    labels = {a for u in units for e in u for a in parts(e)[::2] if len(a.strip()) >= 2}
    hits = [a for a in labels if (" " + clean(a) + " ") in q]
    if not hits:
        return set()
    return {a for a in hits if len(clean(a)) == max(len(clean(y)) for y in hits)}


def grounded(units, roots):
    """Keep the current order within the 1- and 2-step topical neighborhood combined."""
    near = set()
    for u in units:
        for edge in u:
            h, _, t = parts(edge)
            if h in roots:
                near.add(t)
            if t in roots:
                near.add(h)
    reach = roots | near
    return sorted(
        range(len(units)),
        key=lambda i: not any(v in reach for edge in units[i] for v in parts(edge)[::2]),
    )


def paired(units, roots):
    """Promotion only when two question entities independently attach to the
    same neighbor by the same relation in the same direction. Do not split paths.
    """
    original = list(range(len(units)))
    if len(roots) < 2:
        return original
    links = defaultdict(dict)
    for i, u in enumerate(units):
        if len(u) != 1:
            continue
        h, r, t = parts(u[0])
        for j, (a, b) in enumerate(((h, t), (t, h))):
            if a in roots and b not in roots and b:
                links[(r, j, b)].setdefault(a, i)
    proposals = [sorted(v.values())[:2] for v in links.values() if len(v) >= 2]
    if proposals:
        a, b = min(proposals, key=lambda t: (sum(t), t))
        original.insert(a + 1, original.pop(b))
    return original


def support_order(units, roots):
    """Check strongest complete topic to named endpoint via a single unnamed node."""
    anon = is_id
    starts = defaultdict(list)
    ends = defaultdict(list)
    for i, u in enumerate(units):
        for fact in u:
            h, _, t = parts(fact)
            for v, w in [(h, t), (t, h)]:
                if anon(w) and not anon(v):
                    if v in roots:
                        starts[w].append((i, v))
                    else:
                        ends[w].append((i, v))
    proposals = []
    for w, records in starts.items():
        for a, _ in records[:1]:
            for b, _ in ends[w][:1]:
                if (len(units[a]) == 1 and len(units[b]) == 1) or a == b:
                    proposals.append((max(a, b), a + b, a, b))
    order = list(range(len(units)))
    if not proposals:
        return order
    _, _, a, b = min(proposals)
    if min(a, b) >= 10:
        return order
    if a != b:
        order.insert(min(a, b) + 1, order.pop(max(a, b)))
    else:
        order.insert(0, order.pop(a))
    return order


def is_id(s):
    return bool(_ANON.fullmatch(s))


def mentions(question, units):
    # A name matching the case of a span in the query is preferable to
    # matching a generic lower-case tag such as "actors".
    q = " " + " ".join(question.split()).strip("?.") + " "
    labels = {t for u in units for e in u for t in parts(e)[::2]}
    named = [
        t for t in labels if len(t) > 1 and any(ch.isupper() for ch in t) and (" " + t + " ") in q
    ]
    if named:
        return {v for v in named if len(v) == max(map(len, named))}
    return explicit(question, units)


def joins(units, roots):
    starts = defaultdict(list)
    ends = defaultdict(list)
    for j, u in enumerate(units):
        for e in u:
            h, r, t = parts(e)
            for i, (src, dst) in enumerate(((h, t), (t, h))):
                if is_id(dst) and not is_id(src):
                    if src in roots:
                        starts[dst].append((j, src, r, i))
                    else:
                        ends[dst].append((j, src, r, i))
    return starts, ends


def family_order(units, roots, paths):
    """Pair named destinations with the *same* question-linked intermediate.
    For a path require both edges inside the path. For a scored subgraph
    retain original source order and admit at most one partner per source.
    """
    starts, ends = joins(units, roots)
    indices = list(range(len(units)))
    if paths:
        signatures = {}
        for m, ss in starts.items():
            for i, src, a, da in ss:
                if len(units[i]) != 2:
                    continue
                for j, _dest, b, db in ends[m]:
                    if j == i:
                        signatures[i] = (src, a, da, b, db)
        if not signatures or min(signatures) >= 10:
            return support_order(units, roots)
        first = signatures[min(signatures)]
        return sorted(indices, key=lambda i: signatures.get(i) != first)

    moves = {}
    taken = set()
    for m, ss in starts.items():
        if not ends[m]:
            continue
        i, src, a, da = min(ss)
        if i >= 10:
            continue
        j, _, _, _ = min(ends[m])
        if j <= i or j in taken:
            continue
        moves[i] = j
        taken.add(j)
    order = []
    for j in indices:
        if j in taken:
            continue
        order.append(j)
        if j in moves:
            order.append(moves[j])
    return order


def arrange(profile, question, topics, units, values):
    """Permute the scores alongside the facts even when a path repeats an edge."""
    chunks = []
    offset = 0
    for unit in units:
        chunks.append(values[offset : offset + len(unit)])
        offset += len(unit)
    if offset != len(values):
        raise ValueError("Mismatched path scores")

    def reorder(ids):
        if sorted(ids) != list(range(len(units))):
            raise ValueError("Changed evidence pool")
        return [units[i] for i in ids], [chunks[i] for i in ids]

    roots = set(topics)
    if profile.domain == "metaqa":
        roots = mentions(question, units)
        units, chunks = reorder(grounded(units, roots))
    elif profile.domain in ("webqsp", "cwq"):
        units, chunks = reorder(paired(units, roots))
        units, chunks = reorder(family_order(units, roots, profile.kind == "path"))
    return units, [x for chunk in chunks for x in chunk], frozenset(roots)
