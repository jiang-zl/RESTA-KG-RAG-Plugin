"""Optional host safeguards. No query IDs, labels or generation feedback."""

from collections import defaultdict
from itertools import combinations

from resta.impl.context import Prepared
from resta.impl.rerank.ordering import is_id
from resta.schema import parts


def topology(edges, topics):
    present = set()
    touched = defaultdict(set)
    destinations = defaultdict(set)
    for e in edges:
        h, _, t = parts(e)
        for a, b in ((h, t), (t, h)):
            if a in topics:
                present.add(a)
                touched[b].add(a)
            if is_id(a) and not is_id(b) and b not in topics:
                destinations[a].add(b)
    witnesses = {(m, a, b) for m, s in touched.items() for a, b in combinations(sorted(s), 2)}
    return present, touched, destinations, witnesses


def risks(base, chosen, topics):
    old, links, ends, joins = topology(base, topics)
    present, links2, ends2, joins2 = topology(chosen, topics)
    alerts = []
    if old - present:
        alerts.append("topic")
    if joins - joins2:
        alerts.append("intersection")
    if any(ends[m] & ends2[m] and sources - links2[m] for m, sources in links.items() if is_id(m)):
        alerts.append("disconnected")
    return "+".join(alerts)


def groups(edges):
    result = defaultdict(set)
    for e in edges:
        result[parts(e)[1]].add(e)
    return result


def bridges(edges, topics):
    _, links, ends, _ = topology(edges, topics)
    leaves = {(m, b) for m in ends for b in ends[m]}
    full = {(a, m, b) for m, b in leaves if is_id(m) for a in links[m]}
    return leaves, full


def endpoints(edges, topics):
    return {s for e in edges for s in parts(e)[::2] if s not in topics and not is_id(s)}


def mixed(edges, topics):
    return len(groups(edges)) > 1 and all(set(parts(t)[::2]) & topics for t in edges)


def edge_risk(original, chosen, roots, fmt, shown):
    reason = risks(original, chosen, roots)
    if reason:
        return reason
    if fmt.size(shown) > fmt.size(original):
        return "edge-cost"
    before, after = groups(original), groups(chosen)
    old, new = endpoints(original, roots), endpoints(chosen, roots)
    leaves, paths = bridges(original, roots)
    leaves2, paths2 = bridges(chosen, roots)
    split = any(before[k] & after[k] and before[k] - after[k] for k in before.keys() & after.keys())
    if before.keys() - after.keys() and split and not (leaves <= leaves2 and paths < paths2):
        return "edge-partial-list"
    if any(b in old - new for _, _, b in paths):
        return "edge-missing-terminal"
    if old - new and not (new - old or paths2 - paths):
        return "edge-incomplete-enumeration" if split else "only-loss"
    if original and before[parts(original[0])[1]] - set(chosen):
        return "primary-relation-lost"
    if mixed(original, roots) and not paths2 - paths and set(chosen) != set(original):
        return "mixed-direct"
    if set(chosen) == set(original) and fmt.size(shown) >= fmt.size(original):
        return "order-only"
    return ""


def route(plan: Prepared, k: int):
    """Accept an unchanged ACP prefix or use the original host's own budget."""
    fmt = plan.fmt
    native = plan.native
    unique = tuple(dict.fromkeys(native))
    chosen = plan.facts[:k]
    shown = plan.render(k)
    proposed = ("acp", "neural", chosen, shown)

    def original(reason):
        return "host", reason, native, native

    if plan.profile.domain not in ("webqsp", "cwq"):
        return proposed
    roots = plan.roots
    web = plan.profile.domain == "webqsp"
    if plan.profile.kind == "edge":
        if not web:
            reason = risks(unique, chosen, roots)
            return original(reason) if reason else proposed
        reason = edge_risk(native, chosen, roots, fmt, shown)
        if reason:
            packed = fmt.compact(unique)
            if fmt.size(packed) < fmt.size(native) and 100 * fmt.size(packed) <= 80 * fmt.size(
                native
            ):
                return "host_merge", reason, unique, packed
            return original(reason)
        if not set(native) <= set(chosen):
            return original("lost-facts")
        return proposed

    if set(chosen) == set(unique) and mixed(unique, roots):
        return original("direct-mixed")
    packed = fmt.compact(unique)
    c0, c1 = fmt.size(packed), fmt.size(shown)
    reason = ""
    if c0 < c1:
        reason = "native-shorter"
    elif set(chosen) < set(unique) and c1 * len(unique) > c0 * len(chosen):
        reason = "lower-density"
    if reason:
        proposal = ("host_merge", reason, unique, packed)
    else:
        proposal = proposed
    if web:
        _, _, raw, lines = proposal
        if mixed(native, roots) or groups(native).keys() - groups(raw).keys():
            return original("path-scope")
        if set(raw) == set(native) and fmt.size(lines) >= fmt.size(native):
            return original("order-only")
        if reason and len(groups(native)) > 1:
            return original("mixed-path")
    return proposal
