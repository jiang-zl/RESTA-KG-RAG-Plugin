"""Train one ACP ensemble per domain. Only pass records from the training split."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from resta.evaluation.metrics import names, normalize
from resta.impl.context import Prepared
from resta.impl.prune.acp import ACP, BudgetNet, features
from resta.schema import QUANTILES, SEEDS, parts


@dataclass(frozen=True)
class Example:
    vector: Sequence[float]
    plan: Prepared
    target: int | None = None
    auxiliary: int | None = None

    def __post_init__(self):
        for k in (self.target, self.auxiliary):
            if k is not None and k not in self.plan.ends:
                raise ValueError("Training labels must be complete prefixes")


def support_budget(plan: Prepared, *, paths=None, answers=None) -> int | None:
    """Optional training-only proxy. Use per-answer paths OR topic-to-answer reachability."""
    if (paths is None) == (answers is None):
        raise ValueError("Supply either paths by answer or a collection of answers")
    if paths is not None:
        pos = {t: j for j, t in enumerate(plan.facts, 1)}
        ends = []
        for alternatives in paths.values():
            valid = [
                max(pos[t] for t in path)
                for path in alternatives
                if path and all(t in pos for t in path)
            ]
            if valid:
                ends.append(plan.snap(min(valid)))
        return max(ends, default=None)
    roots = names(plan.roots)
    targets = names(answers)
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    last = None
    i = 0
    for k in plan.ends:
        for t in plan.facts[i:k]:
            a, _, b = parts(t)
            ra, rb = find(normalize(a)), find(normalize(b))
            parent[ra] = rb
        i = k
        source = {find(v) for v in roots & parent.keys()}
        found = {v for v in targets & parent.keys() if find(v) in source}
        if found:
            targets -= found
            last = k
    return last


def _loss(net, q, z, n, indices, labels):
    pred = net(q[indices], z[indices], n[indices]).clamp(min=1).log()
    diff = labels[indices, None].clamp(min=1).log() - pred
    levels = pred.new_tensor(QUANTILES)
    return torch.maximum(levels * diff, (levels - 1) * diff).mean()


def fit(examples, *, seeds=SEEDS, pretrain_epochs=24, epochs=20) -> ACP:
    """Fit supervised budgets, optionally with auxiliary pretraining and replay."""
    samples = [x for x in examples if x.plan.n > 1 and (x.target or x.auxiliary)]
    if not samples or len({x.plan.profile.domain for x in samples}) != 1:
        raise ValueError("Supply training examples from one domain")
    if not any(x.target for x in samples):
        raise ValueError("No positive scan labels with multiple candidates")
    if epochs < 1 or pretrain_epochs < 0:
        raise ValueError("Invalid epoch count")
    q = torch.tensor(np.stack([np.asarray(x.vector) for x in samples]), dtype=torch.float32)
    if q.ndim != 2 or not q.shape[1] or not torch.isfinite(q).all():
        raise ValueError("Question vectors must be nonempty, finite and aligned")
    z = torch.from_numpy(np.stack([features(x.plan) for x in samples]))
    n = torch.tensor([x.plan.n for x in samples], dtype=torch.float32)
    aux = torch.tensor([x.auxiliary or 0 for x in samples], dtype=torch.float32)
    labels = torch.tensor([x.target or 0 for x in samples], dtype=torch.float32)
    aidx, ridx = torch.where(aux > 0)[0], torch.where(labels > 0)[0]
    use_aux = bool(len(aidx) and pretrain_epochs)
    models = {}
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            torch.random.default_generator.manual_seed(seed)
            net = BudgetNet(q.shape[1])
            if use_aux:
                opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.01)
                for _ in range(pretrain_epochs):
                    for batch in aidx[torch.randperm(len(aidx))].split(128):
                        loss = _loss(net, q, z, n, batch, aux)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                # Preserve the question branch learned from the larger proxy set.
                torch.random.default_generator.manual_seed(seed)
                tuned = BudgetNet(q.shape[1])
                tuned.load_state_dict(net.state_dict())
                net = tuned
                net.query_encoder.requires_grad_(False)
            opt = torch.optim.AdamW(net.parameters(), lr=0.00045, weight_decay=0.01)
            for _ in range(epochs):
                for batch in ridx[torch.randperm(len(ridx))].split(24):
                    # Draw replay indices before dropout to preserve seeded training.
                    if use_aux:
                        subset = aidx[torch.randint(len(aidx), (96,))]
                    loss = _loss(net, q, z, n, batch, labels)
                    if use_aux:
                        loss = loss + 0.35 * _loss(net, q, z, n, subset, aux)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            models[seed] = net.eval()
    return ACP(models)
