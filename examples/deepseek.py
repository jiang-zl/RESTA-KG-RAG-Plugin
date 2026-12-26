"""Opt-in DeepSeek example. Importing this module never sends a request."""

import json
import os
from functools import lru_cache
from time import perf_counter

from resta.encoding import token_counter
from resta.evaluation.metrics import Reply


@lru_cache(maxsize=1)
def _tokenizer():
    return token_counter(os.environ["RESTA_TOKENIZER"])


def count_tokens(text):
    return _tokenizer()(text)


@lru_cache(maxsize=1)
def _client():
    from openai import OpenAI

    return OpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com",
        max_retries=0,
        timeout=90,
    )


def generate(messages):
    model = os.environ["DEEPSEEK_MODEL"]
    client = _client()
    start = perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
        max_tokens=768,
        stream=False,
        extra_body={"thinking": {"type": "disabled"}},
        response_format={"type": "json_object"},
    )
    elapsed = perf_counter() - start
    if response.choices[0].finish_reason != "stop":
        raise RuntimeError("Incomplete response. Do not score a partial answer.")
    answers = json.loads(response.choices[0].message.content)["answers"]
    if not isinstance(answers, list) or any(type(a) not in (str, float, int) for a in answers):
        raise ValueError("Expected an array of answers")
    return Reply(
        tuple(str(v).strip() for v in answers if str(v).strip()),
        response.usage.total_tokens,
        elapsed,
    )
