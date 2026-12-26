# 复现与评测

复现从检索候选开始。先安装 `python -m pip install -e '.[acp]'`。宿主检索、数据和回答后端由复现者提供。

## 冻结候选

```python
import json
from resta.adapters import adapt
from resta.evaluation import make_record

adapter = adapt("rog", fetch, encoder=encoder)
vector, pool = adapter.retrieve(question)
row = make_record(
    question,
    vector,
    pool,
    split="train",
    answers=answers,
    topics=topics,
    dataset="webqsp",
    host="RoG",
)
print(json.dumps(row, ensure_ascii=False))
```

一题、一个宿主写一行。每个数据目录下准备 `train.jsonl` 和 `test.jsonl`，按原划分填写 `split`。仅在检索后附加标准答案。训练题和测试题分开，固定各组使用的候选和生成器。

- `metaqa/` 用 `metaqa_1hop` 或 `metaqa_2hop`，宿主为 `LightRAG`、`GraphRAG`。复现论文双跳设置时，先提供关系分数，再调用 `pool.expand(neighbors, score)` 扩展邻居。
- `webqsp/`、`cwq/` 的数据集名与目录同名，宿主为 `RoG`、`SubgraphRAG`。
- 自有 KG-RAG 使用 `adapt("generic", my_rag, encoder=encoder)`。调用 `make_record` 时省略 `dataset` 和 `host`，以通用配置训练并注册。

## 一键运行

`my_backend.py` 放在仓库外，将其目录加入 `PYTHONPATH`。实现 `count_tokens(text)` 和 `generate(messages)`。后者返回 `Reply(答案元组, 请求总Token数, 生成秒数)`。使用[示例](../examples/deepseek.py)需加装 `.[deepseek]` 并配置 `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL`、`RESTA_TOKENIZER`，运行时用 `examples.deepseek` 替换 `my_backend`。远程后端会发送问题与证据并产生费用。

```bash
# 单个数据集，先训练后评测
bash script/reproduce.sh run ../data/webqsp ../weights/webqsp my_backend
# 或分别训练并评测三个数据集
bash script/reproduce.sh all ../data ../new_weights my_backend
```

单数据集可将 `run` 换为 `train` 或 `evaluate`。训练在重排后扫描预算，取最高正 F1 对应的最小 K。`scan=false` 的训练行只参与辅助训练。权重写入新目录。在线注册时传入相同的 `dataset` 和对应权重目录。

## 读结果

输出按数据集和宿主汇总。`host` 使用原序证据，`anchor` 仅重排，`anchor_acp` 联合优化。对比 EM、F1、证据 Token、回答请求的总 Token 和耗时。`online_tokens` 只在提供 `extra_tokens` 时计入额外调用，`answer_seconds` 仅计回答请求。
