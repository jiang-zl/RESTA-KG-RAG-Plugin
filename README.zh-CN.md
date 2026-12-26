# RESTA

[English](README.md) · **简体中文**

**R**eranking and **E**vidence **S**election for **T**oken-Efficient **A**ugmentation

RESTA 是面向知识图谱检索增强生成（KG-RAG）的证据优化插件，目标是在保持回答质量的同时降低 Token 开销。

RESTA 接在图检索器与回答模型之间。**Anchor** 将可能补全推理路径的证据前移，**ACP** 根据每个问题预测需要保留的三元组数量。原系统继续负责建库、索引、检索和回答生成。

```mermaid
flowchart LR
    Q[问题] --> H[图检索器]
    subgraph RESTA
        A[框架适配] --> B[Anchor 重排] --> C[ACP 预算预测与裁剪]
    end
    H --> A
    C --> G[回答模型]
```

## 快速开始

在仓库根目录使用 Python 3.10 或更高版本。两个示例均使用虚构的三元组和演示预测器，无需 API 密钥。第二个示例会临时启动本机 HTTP 服务，运行后自动关闭。

```bash
python -m examples.quickstart
python -m examples.http_service
```

如需用合成样本训练并加载一个小型 ACP 模型，可运行下列离线示例。脚本使用临时目录，不调用外部模型。

```bash
python -m pip install -e '.[acp]'
bash script/reproduce.sh
```

## 支持范围

**RESTA 仅优化图证据。** 只要能在生成前取得候选三元组，就可以通过自研代码、第三方 SDK、HTTP 或 RPC 客户端接入，无需获取宿主源码。

| 宿主开放的能力 | 可用方式 |
| --- | --- |
| 返回候选三元组，且生成接口直接使用外部上下文 | 保留原有检索与生成服务，使用 `rag.query()` 提问。 |
| 只返回候选三元组 | 用 `rag.inspect()` 查看结果，或接入自己的回答模型。 |
| 混合检索同时返回图证据和文档 | 单独优化图证据，再由应用合并原有文档。 |
| 普通文本 RAG 只返回文档、文本片段或向量 | 无法直接接入。RESTA 不负责从文本抽取知识图谱。 |
| 黑盒接口只返回最终答案或回答后的引用 | 需先开放生成前的检索结果。 |

## 注册自己的系统

安装本地编码器、ACP 和 Token 计数所需的可选依赖。

```bash
python -m pip install -e '.[acp,encoders,tokenizer]'
```

请自行准备本地 BGE-M3 模型、回答模型的分词器和使用同一编码器训练的 ACP 权重。仓库不包含这些文件，训练输入见[复现指南](docs/reproduction.md)。

下例中的 `my_rag` 是已初始化的 KG-RAG 实例。请将示例路径换成本地路径。

```python
import resta

settings = dict(
    encoder=resta.Encoder("../models/bge-m3"),
    acp="../weights/my_domain",
    count_tokens=resta.token_counter("../models/tokenizer.json"),
)
rag = resta.register("generic", my_rag, generate=my_rag.generate, **settings)

question = "Where was the director of Orion born?"
answer, info = rag.query(question, details=True)
print(answer, info.used_k, info.tokens)
```

`my_rag.retrieve(question)` 按检索顺序返回三元组。`my_rag.generate(question, context)` 直接使用传入的证据回答，避免重新检索。方法名不同时，可以传入检索函数和生成函数。另有 `lightrag`、`graphrag`、`rog`、`subgraphrag` 四种专用适配器。

- 已有候选时，调用 `rag.optimize(question, triples)` 跳过检索和生成。
- 异步应用可调用 `await rag.aquery(question)` 或 `await rag.ainspect(question)`。
- `info.used_k` 是最终保留的三元组数量，`info.tokens` 仅统计优化后的图证据开销。

## HTTP 服务要开放哪些接口

远端检索必须提供 `POST /retrieve`，在生成前返回候选三元组。只有复用远端回答模型时才需要 `POST /generate`，该接口须接收外部证据并跳过重新检索。若只有检索接口，可将 `service.generate` 换成自己的回答函数。

```python
service = resta.HTTPService(base_url, retrieve_path="/retrieve", generate_path="/generate")
rag = resta.register("generic", service, generate=service.generate, **settings)
```

将 `base_url` 设为服务地址，`settings` 沿用上面的配置。内置客户端使用以下 JSON 协议。接口路径、请求头和超时均可配置。字段不同时，可以用 Python 函数包装现有客户端。

```http
POST /retrieve
{"question":"Where was the director of Orion born?"}

200 OK
{"triples":[["Orion","director","Ren"],["Ren","birthplace","Harbor"]]}

POST /generate
{"question":"Where was the director of Orion born?","context":"<Orion><director><Ren>\n<Ren><birthplace><Harbor>"}

200 OK
{"answer":"Harbor"}
```

完整调用流程见[可运行的 HTTP 示例](examples/http_service.py)。

## 项目文档与示例

| 任务 | 文档 | 代码 |
| --- | --- | --- |
| 试用插件 | [快速开始](docs/quickstart.md) | [Python 示例](examples/quickstart.py) |
| 接入 SDK 或 HTTP 服务 | [工程接入](docs/integration.md) | [适配器](resta/adapters/) |
| 理解实现或扩展插件 | [开发指南](docs/development.md) | [接口定义](resta/interfaces.py) |
| 训练 ACP、对比评测 | [复现指南](docs/reproduction.md) | [一键脚本](script/reproduce.sh) |

本项目对应论文《联合回答质量与开销优化的知识图谱检索增强生成》。复现从检索候选开始。请将数据、权重、密钥和实验记录保存在仓库外。
