"""Train, register and evaluate with synthetic evidence. Requires the acp extra."""

from pathlib import Path
from tempfile import TemporaryDirectory

import resta
from resta.adapters import adapt
from resta.evaluation import Reply, make_record

from .quickstart import QUESTION, DemoEncoder, DemoRetriever, answer
from .reproduce import evaluate, train


class Local:
    """The demo counts characters and has no billable answer calls."""

    count_tokens = staticmethod(len)

    @staticmethod
    def generate(messages):
        question, _, evidence = messages[-1]["content"].partition("\nEvidence:\n")
        value = answer(question, evidence)
        return Reply((value,) if value != "Unknown" else (), 0, 0.0)


def main():
    host, encoder = DemoRetriever(), DemoEncoder()
    adapter = adapt("generic", host, encoder=encoder)

    def row(question, split):
        vector, pool = adapter.retrieve(question)
        return make_record(
            question, vector, pool, split=split, answers=["Harbor"], topics=["Orion"]
        )

    with TemporaryDirectory() as temp:
        weights = Path(temp) / "acp"
        train(
            [row("Where was Orion's director born?", "train")],
            Local,
            weights,
            pretrain_epochs=1,
            epochs=1,
        )
        rag = resta.register(
            "generic",
            host,
            encoder=encoder,
            acp=weights,
            count_tokens=Local.count_tokens,
            generate=answer,
        )
        response, info = rag.query(QUESTION, topics=["Orion"], details=True)
        print("Synthetic pipeline check only. Counting characters, no API.")
        print(QUESTION, "->", response)
        print("ACP predicted", info.predicted_k, "used", info.used_k)
        print(info.text)
        rows = list(evaluate([row(QUESTION, "test")], Local, weights))
        print("Compared:", ", ".join(r["method"] for r in rows))
        if response != "Harbor" or len(rows) != 3:
            raise RuntimeError("The offline pipeline check failed")


if __name__ == "__main__":
    main()
