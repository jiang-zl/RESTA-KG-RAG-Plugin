"""Executable, network-free example. The tiny predictor below is a test double for ACP."""

import resta
from resta import Pool, triple

QUESTION = "Where was the director of Orion born?"


def make_pool():
    facts = [
        triple("Orion", "director", "Ren"),
        triple("Nova", "genre", "Western"),
        triple("Ren", "birthplace", "Harbor"),
    ]
    return Pool(facts, [0.94, 0.8, 0.32], {"director": 0.9, "genre": 0.1, "birthplace": 0.8})


class DemoRetriever:
    def retrieve(self, question):
        pool = make_pool()
        return {"triples": pool.triples, "relation_scores": dict(pool.relation_scores)}


class DemoEncoder:
    def pool(self, question, triples, **fields):
        pool = make_pool()
        by_fact = dict(zip(pool.triples, pool.scores, strict=True))
        return [0.1, 0.4, 0.2], Pool(triples, [by_fact[t] for t in triples], **fields)


def answer(question, evidence):
    if "<Orion><director><Ren>" in evidence and "<Ren><birthplace><Harbor>" in evidence:
        return "Harbor"
    return "Unknown"


def demo_budget(vector, plan):
    """Stand-in for wiring only. Run examples.offline to train and load the real model."""
    return next((i for i, row in enumerate(plan.facts, 1) if "<birthplace>" in row), plan.n)


def main():
    rag = resta.register(
        "generic",
        DemoRetriever(),
        encoder=DemoEncoder(),
        acp=demo_budget,
        count_tokens=len,
        generate=answer,
    )
    response, evidence = rag.query(QUESTION, details=True)
    print("Synthetic demo (test predictor, character counter)")
    print(QUESTION, "->", response)
    print(f"Selected {evidence.used_k} of {len(make_pool().triples)} triples")
    print(evidence.text)


if __name__ == "__main__":
    main()
