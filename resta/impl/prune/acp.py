"""Two-branch ACP predictor. The serving core does not import torch until requested."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn

from resta.impl.context import Prepared
from resta.schema import KINDS, MAX_K, QUANTILES, SEEDS, parts

CHANNELS = 9
DIM = CHANNELS * MAX_K + len(KINDS)


def features(plan: Prepared) -> np.ndarray:
    """The channel order and the six host indicators are part of the checkpoint ABI."""
    z = np.zeros((CHANNELS, MAX_K), dtype=np.float32)
    if plan.n:
        s = np.asarray(plan.scores, dtype=np.float32)
        z[0, : plan.n] = 0.25 + 0.75 * (s - s.min()) / max(1e-5, float(s.max() - s.min()))
    links = defaultdict(set)
    rows = list(map(parts, plan.facts))
    for h, _, t in rows:
        if h in plan.roots:
            links[t].add(h)
        if t in plan.roots:
            links[h].add(t)
    seen = set()
    for i, (h, r, t) in enumerate(rows):
        z[1, i] = int(h in plan.roots or t in plan.roots)
        z[2, i] = min(2, len(links[h] | links[t])) * 0.5
        z[3, i] = int(r not in seen)
        z[4, i] = min(1.0, (plan.fmt.size([plan.facts[i]]) + 1) / 32.0)
        z[5, i] = float(i and (rows[i - 1][:2] == [h, r] or rows[i - 1][1:] == [r, t]))
        z[6, i] = float(i and rows[i - 1][1] == r)
        z[7, i] = 1.0
        seen.add(r)
    for k in plan.ends:
        z[8, k - 1] = 1.0
    host = np.array([plan.profile.kind == label for label in KINDS], dtype=np.float32)
    if not np.isfinite(z).all() or host.sum() != 1:
        raise ValueError("Invalid model inputs")
    return np.concatenate((z.ravel(), host))


class BudgetNet(nn.Module):
    """Two encoders and a shared prediction head."""

    def __init__(self, embedding_dim=1024):
        super().__init__()
        # Expand the scalar regressor in the reference initialization order.
        # Creating the two original projections first preserves the seeded weights.
        self.score_encoder = nn.Sequential(
            nn.Linear(MAX_K, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU()
        )
        self.query_encoder = nn.Sequential(
            nn.Linear(embedding_dim, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU()
        )
        self.fusion_layer = nn.Sequential(
            nn.Linear(96, 256), nn.ReLU(), nn.Dropout(0.08), nn.Linear(256, 1), nn.Sigmoid()
        )
        self.score_encoder[0] = nn.Linear(DIM, 64)
        self.fusion_layer[3] = nn.Linear(256, len(QUANTILES))

    def forward(self, q, z, n):
        combined = torch.cat((self.score_encoder(z), self.query_encoder(q)), 1)
        ratio = self.fusion_layer(combined)
        return torch.exp(ratio * torch.log(n.clamp(min=1)[:, None])).minimum(n[:, None])


class ACP:
    """CPU inference. Each member votes for a continuous prefix length."""

    def __init__(self, models: dict[int, BudgetNet]):
        self.models = {s: model.cpu().eval() for s, model in models.items()}
        widths = {model.query_encoder[0].in_features for model in self.models.values()}
        if len(widths) != 1:
            raise ValueError("Expected models with one shared question embedding dimension")
        self.dimension = widths.pop()

    @classmethod
    def load(cls, directory, *, seeds=SEEDS):
        models = {}
        for seed in seeds:
            path = Path(directory) / f"{int(seed)}.pth"
            state = torch.load(path, weights_only=True, map_location="cpu")
            net = BudgetNet(state["query_encoder.0.weight"].shape[1])
            net.load_state_dict(state, strict=True)
            models[seed] = net
        return cls(models)

    def save(self, directory):
        """Only write to a new directory. Never bundle weights in the package."""
        d = Path(directory)
        d.mkdir(exist_ok=False, parents=True)
        for seed, net in self.models.items():
            torch.save(net.state_dict(), d / f"{int(seed)}.pth")

    @torch.inference_mode()
    def votes(self, vector, plan: Prepared) -> tuple[float, ...]:
        if not plan.n:
            return (0.0,) * len(self.models)
        q = torch.as_tensor(vector, dtype=torch.float32, device="cpu")
        if q.shape != (self.dimension,) or not torch.isfinite(q).all():
            raise ValueError(f"Expected a finite question vector of length {self.dimension}")
        z = torch.from_numpy(features(plan))[None, :]
        n = torch.tensor([plan.n], dtype=torch.float32)
        policy = plan.profile
        head = QUANTILES.index(policy.quantile)
        out = []
        for model in self.models.values():
            # Monotone rearrangement of quantiles, followed by temperature scaling.
            value = float(np.sort(model(q[None, :], z, n).numpy(), axis=1)[0, head])
            if policy.temperature != 1.0:
                ln = math.log(max(plan.n, 2))
                ratio = min(1.0, max(0.0, math.log(max(value, 1.0)) / ln))
                a = ratio ** (1.0 / policy.temperature)
                b = (1.0 - ratio) ** (1.0 / policy.temperature)
                value = min(math.exp(ln * a / (a + b)), plan.n)
            out.append(value)
        return tuple(out)

    def __call__(self, vector, plan: Prepared) -> float:
        return mean(self.votes(vector, plan))
