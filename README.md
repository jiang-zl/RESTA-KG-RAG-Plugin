# RESTA

**R**eranking and **E**vidence **S**election for **T**oken-Efficient **A**ugmentation

A KG-RAG plug-in that uses anchor-guided reranking and adaptive context pruning to reduce token usage while preserving answer quality.

RESTA 是面向 KG-RAG 的证据优化插件。Anchor 将关键推理证据前移，ACP 按问题选择保留的证据条数。原系统继续负责建库与检索。

```mermaid
flowchart LR
    Q[问题] --> H[宿主检索]
    subgraph RESTA
        A[框架适配] --> B[Anchor 重排] --> C[ACP 选择 Top-K]
    end
    H --> A
    C --> G[回答模型]
```

## 快速试用

在仓库根目录使用 Python 3.10+。两个示例均使用虚构事实和演示预测器，无需密钥。

```bash
python -m examples.quickstart       # 自定义 Python 检索器
python -m examples.http_service     # 临时启动本机 HTTP 服务，运行后自动关闭
```

## 支持范围

**RESTA 仅优化 KG-RAG 的图证据。** 接入不要求拥有宿主源码。自研代码、第三方 SDK、HTTP 或 RPC 服务均可通过函数接入，前提是能在生成前取得由头实体、关系和尾实体组成的候选三元组。

| 宿主开放的能力 | 可用方式 |
| --- | --- |
| 返回候选三元组，且生成接口直接使用外部上下文 | 检索和生成均用原服务，RESTA 在中间优化证据 |
| 只返回候选三元组 | 用 `rag.inspect()` 查看结果，或接自己的回答模型 |
| 混合检索同时返回图证据和文档 | 只传入图证据，文档仍由原系统处理 |
| 普通文本 RAG 只返回文档、文本片段或向量 | 不支持直接接入。RESTA 不负责从文本抽取知识图谱 |
| 黑盒接口只返回最终答案或回答后的引用 | 不支持干预本次生成，需开放生成前的检索结果 |

## 注册自己的系统

```python
import resta

rag = resta.register(
    "generic",
    my_rag,
    encoder=encoder,
    acp=weights_dir,
    count_tokens=count_tokens,
    generate=my_rag.generate,
)
answer, info = rag.query(question, details=True)
print(answer, info.used_k, info.tokens)
```

`my_rag.retrieve(question)` 返回候选三元组，`my_rag.generate(question, context)` 使用筛选后的证据回答。方法名不同时，可直接传入检索函数和生成函数。已有候选时调用 `rag.optimize(question, triples)`，跳过检索和生成。另有 `lightrag`、`graphrag`、`rog`、`subgraphrag` 四种专用适配器。

## HTTP 服务要开放哪些接口

以下为内置 `HTTPService` 使用的 JSON 协议。路径可配置，字段不同可用自定义函数转换。接口只需对 RESTA 可访问。

| 接口 | 何时需要 | 功能 |
| --- | --- | --- |
| `POST /retrieve` | 使用远端检索时必需 | 接收问题，按原检索顺序返回生成前的候选三元组 |
| `POST /generate` | 复用远端回答模型时必需 | 接收问题和外部证据，跳过重新检索，返回答案 |

```http
POST /retrieve
{"question":"电影 Orion 的导演出生在哪里？"}

200 OK
{"triples":[["Orion","导演","Ren"],["Ren","出生地","Harbor"]]}
```

```http
POST /generate
{"question":"电影 Orion 的导演出生在哪里？","context":"<Orion><导演><Ren>\n<Ren><出生地><Harbor>"}

200 OK
{"answer":"Harbor"}
```

将注册示例中的 `my_rag` 换成 `resta.HTTPService(base_url)` 即可。若只有检索接口，将 `generate` 指向自己的回答函数。详见[工程接入](docs/integration.md)和[可运行的 HTTP 示例](examples/http_service.py)。

## 项目文档

| 目的 | 入口 |
| --- | --- |
| 试用插件，跑通真实 ACP | [快速开始](docs/quickstart.md) |
| 接入 Python 对象、HTTP 服务或现有框架 | [工程接入](docs/integration.md) |
| 理解实现或扩展插件 | [开发指南](docs/development.md) |
| 自备候选，训练和评测 | [复现指南](docs/reproduction.md) · [一键脚本](script/reproduce.sh) |

本项目对应论文《联合回答质量与开销优化的知识图谱检索增强生成》。请将数据、权重、密钥和运行记录保存在仓库外。
