# 工程接入

RESTA 处理生成前的图三元组。通用注册中的 `generic` 指兼容不同 KG-RAG 来源。纯文本 RAG、仅返回最终答案的服务无法直接使用。

正式接入先安装 `python -m pip install -e '.[acp,encoders,tokenizer]'`。准备本地 BGE-M3、回答模型分词器和同一编码器训练的 ACP 权重。没有权重时先看[复现指南](reproduction.md)。

## 自研或第三方 Python 系统

```python
import resta

settings = dict(
    encoder=resta.Encoder("../models/bge-m3"),
    acp="../weights/my_domain",
    count_tokens=resta.token_counter("../models/tokenizer.json"),
)
rag = resta.register("generic", my_rag, generate=my_rag.generate, **settings)
answer, info = rag.query(question, details=True)
```

`retrieve(question)` 返回一组三元组，每条可用 `(head, relation, tail)`、同名字段的字典或 `<头><关系><尾>`。`generate(question, context)` 直接使用外部证据。若宿主只有 `search` 和 `complete`，可以这样转换。

```python
def fetch(question):
    return [(e.source, e.label, e.target) for e in client.search(question)]


def answer(question, context):
    return client.complete(question=question, evidence=context)


rag = resta.register("generic", fetch, generate=answer, **settings)
```

异步检索可提供 `aretrieve`，通过 `await rag.aquery(question)` 调用。只需证据时可省略 `generate`，调用 `rag.inspect(question)` 或 `await rag.ainspect(question)`。

## 已有检索流程

```python
plugin = resta.register(**settings)
info = plugin.optimize(question, triples)
```

将 `info.text` 插入自己的生成提示。此调用只执行本地证据优化。混合检索系统可在这一步合并原有文档上下文。`info.tokens` 仅统计优化后的图证据。

## HTTP 服务

```python
service = resta.HTTPService(base_url, retrieve_path="/retrieve", generate_path="/generate")
rag = resta.register("generic", service, generate=service.generate, **settings)
answer, info = rag.query(question, details=True)
```

- **远端检索**　`POST /retrieve` 接收 `{"question":"…"}`，返回 `{"triples":[["头","关系","尾"]]}`。可附加 `relation_scores`，将关系名映射到匹配分数。省略时由锚点语义分数估计关系权重，排序和保留条数可能变化。
- **远端生成**　`POST /generate` 接收 `{"question":"…","context":"…"}`，直接基于上下文返回 `{"answer":"…"}`。若服务会强制重新检索，请改用自己的生成函数。
- **接口适配**　构造 `HTTPService` 时可传 `headers` 和 `timeout`。若 JSON 字段不同，用上面的 `fetch` 和 `answer` 包装现有 HTTP 客户端。只有最终答案的接口无法直接接入。

运行 `python -m examples.http_service` 可在本机验证两次请求及实际发给生成器的证据。

## 四种专用适配器

将注册时的前两个参数换成下表组合。`generate` 仍由应用指定，避免重复检索。


| 注册名 | 传入对象 | 接入位置 |
| --- | --- | --- |
| `lightrag` | [LightRAG](https://github.com/HKUDS/LightRAG/blob/main/lightrag/lightrag.py) 实例 | `query_data` 或 `aquery_data` 返回的关系。可传 `options={"param": param}` |
| `graphrag` | [Local Search](https://github.com/microsoft/graphrag/blob/main/packages/graphrag/graphrag/query/structured_search/local_search/mixed_context.py) 上下文构建器 | `build_context` 返回的 `context_records["relationships"]` |
| `rog` | `fetch(question)` | [图上检索](https://github.com/RManLuo/reasoning-on-graphs/blob/master/src/utils/graph_utils.py)得到的路径，如 `[[(h,r,m),(m,s,t)]]` |
| `subgraphrag` | `fetch(question)` | [检索结果](https://github.com/Graph-COM/SubgraphRAG/tree/main/retrieve)中的单题记录 `{"scored_triples": [(h,r,t,p)]}`，`p` 为概率 |

前两种接入只使用关系证据，亦支持论文代码的 `retrieve_candidates` 和 `retrieve_knowledge`。后两种由业务层按题取回路径或边分数。RoG 传入图上匹配的三元组序列，纯关系序列需先在图上展开。
