"""Local JSONL bridge. Call only the user's explicitly provided generator module."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from statistics import mean

from resta import Pool, Profile, prepare, preset
from resta.evaluation.metrics import compare, label, messages, scan
from resta.impl.prune.acp import ACP
from resta.impl.prune.training import Example, fit, support_budget


def rows(path, split):
    """Preflight the whole split before the first generation request."""
    domain = None
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            rec = json.loads(line)
            if rec["split"] != split:
                raise ValueError(f"Expected a {split} split")
            if not rec.get("answers") or isinstance(rec["answers"], str):
                raise ValueError("Each row needs a nonempty list of reference answers")
            if not rec.get("question") or not rec.get("vector"):
                raise ValueError("Missing question or question vector")
            profile = config(rec)
            if domain is not None and profile.domain != domain:
                raise ValueError("Use a separate model directory per dataset")
            domain = profile.domain
    if domain is None:
        raise ValueError("Empty input")
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def config(rec):
    if "dataset" in rec or "host" in rec:
        return preset(rec["dataset"], rec["host"])
    return Profile(kind="path" if rec["pool"].get("paths") is not None else "edge")


def prepare_row(rec, backend):
    question = rec["question"]
    plan = prepare(
        question,
        Pool(**rec["pool"]),
        profile=config(rec),
        topics=rec.get("topics", ()),
        count_tokens=backend.count_tokens,
    )

    def generate(text):
        return backend.generate(messages(question, text))

    return plan, generate


def train(records, backend, directory, **options):
    if directory.exists():
        raise FileExistsError("Choose a new checkpoint directory")
    data = []
    for rec in records:
        plan, generate = prepare_row(rec, backend)
        if "gold_paths" in rec and rec["gold_paths"]:
            proxy = support_budget(plan, paths=rec["gold_paths"])
        else:
            proxy = support_budget(plan, answers=rec["answers"])
        curve = {}
        if rec.get("scan", True) and len(plan.ends) > 1:
            curve = scan(
                plan, rec["answers"], lambda text, callback=generate: callback(text).answers
            )
        data.append(Example(rec["vector"], plan, label(curve), proxy))
    model = fit(data, **options)
    model.save(directory)


def evaluate(records, backend, directory):
    model = ACP.load(directory)
    groups = defaultdict(list)
    for rec in records:
        plan, generate = prepare_row(rec, backend)
        metrics = compare(
            plan,
            rec["vector"],
            model,
            rec["answers"],
            generate,
            extra_tokens=rec.get("extra_tokens"),
        )
        for arm, values in metrics.items():
            key = (rec.get("dataset", "generic"), rec.get("host", plan.profile.kind), arm)
            groups[key].append(values)
    for (dataset, host, arm), items in groups.items():
        stats = {
            m: mean(x[m] for x in items)
            for m in (
                "F1",
                "EM",
                "evidence_tokens",
                "answer_tokens",
                "online_tokens",
                "answer_seconds",
                "used_k",
            )
        }
        yield dict(dataset=dataset, host=host, method=arm, n=len(items), **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument("input", type=Path, help="Private JSONL, one dataset per invocation")
    parser.add_argument("weights", type=Path)
    parser.add_argument(
        "--backend", required=True, help="Trusted Python module with count_tokens and generate"
    )
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    backend = import_module(args.backend)
    if args.stage == "train":
        train(rows(args.input, "train"), backend, args.weights)
    else:
        for summary in evaluate(rows(args.input, "test"), backend, args.weights):
            print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
