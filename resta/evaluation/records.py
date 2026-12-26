"""One JSON-compatible input per question. Attach references only after retrieval."""

from resta.schema import Pool, preset


def make_record(
    question: str,
    vector,
    pool: Pool,
    *,
    split,
    answers,
    topics=(),
    dataset=None,
    host=None,
    gold_paths=None,
):
    """Build one training or evaluation row from a frozen candidate pool."""
    if split not in ("train", "test"):
        raise ValueError("Expected train or test")
    if isinstance(answers, str) or isinstance(topics, str):
        raise TypeError("Expected lists of answers and topic entities")
    data = dict(
        split=split,
        question=question,
        vector=list(map(float, vector)),
        topics=list(topics),
        answers=list(answers),
        pool=dict(
            triples=pool.triples,
            scores=pool.scores,
            paths=pool.paths,
            probabilities=pool.probabilities,
            relation_scores=None if pool.relation_scores is None else dict(pool.relation_scores),
        ),
    )
    if not data["answers"]:
        raise ValueError("Missing reference answers")
    if dataset is not None or host is not None:
        preset(dataset, host)
        data.update(dataset=dataset, host=host)
    if gold_paths is not None:
        data["gold_paths"] = gold_paths
    return data
