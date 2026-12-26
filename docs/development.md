# 开发指南

## 按一次请求读代码

```text
resta/
├── api.py             注册、查询、查看证据
├── interfaces.py      适配器、预算预测器与返回值
├── schema.py          候选池 Pool、配置 Profile
├── adapters/          通用适配、HTTP 客户端及四个框架
├── encoding.py        本地编码和 Token 计数
├── impl/
│   ├── optimizer.py   组合重排与裁剪
│   ├── rerank/        anchor.py 排序，ordering.py 组织证据
│   ├── context.py     路径边界、合并和长度限制
│   └── prune/         acp.py 预测，training.py 训练，routing.py 选择上下文
└── evaluation/        评测、对照策略和样本导出
```

先读 `RESTA.inspect`，再看 `Optimizer.prepare` 和 `select`。想单独研究重排，调用 `Anchor().rerank(pool)`。比较 `Result.predicted_k` 与 `used_k` 时，结合 `route` 和 `reason` 查看实际采用的证据。

## 选择扩展方式

常规接入使用 [通用注册入口](integration.md)。传输方式和证据格式相互独立。Python 函数、HTTP 或 RPC 客户端都可以提供三元组。宿主已有向量与语义分数时，可直接实现下述接口，返回问题向量和候选池。

## 复用已有向量

```python
from resta import RESTA, Optimizer, Pool


class MyAdapter:
    def retrieve(self, question):
        vector, triples, scores = search_with_scores(question)
        return vector, Pool(triples, scores)


rag = RESTA(MyAdapter(), Optimizer(predictor, count_tokens), answer)
```

三元组采用 `<头实体><关系><尾实体>` 格式，按原序去重，每条对应一个语义分数。问题向量须与 ACP 训练时的编码器一致。新预算模型只需实现 `predictor(vector, plan)`，返回建议保留条数。

修改后运行 `python -m unittest discover -s tests`。优先检查候选顺序、路径完整性、空结果和重复检索。
