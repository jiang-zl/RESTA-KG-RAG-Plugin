# RESTA

**English** · [简体中文](README.zh-CN.md)

**R**eranking and **E**vidence **S**election for **T**oken-Efficient **A**ugmentation

A KG-RAG plug-in that uses anchor-guided reranking and adaptive context pruning to reduce token usage while preserving answer quality.

RESTA sits between the retriever and the answer model in a knowledge graph retrieval-augmented generation (KG-RAG) system. **Anchor** moves evidence likely to complete a reasoning path toward the front. **ACP** predicts how many triples to keep for each question. Your application retains control of indexing, retrieval, and generation.

```mermaid
flowchart LR
    Q[Question] --> H[Graph retriever]
    subgraph RESTA
        A[Adapter] --> B[Anchor reranking] --> C[ACP budget selection]
    end
    H --> A
    C --> G[Answer model]
```

## Quick start

Run these commands from the repository root with Python 3.10 or later. Both examples use synthetic triples and a stand-in budget predictor. The second starts a temporary HTTP service on localhost. Neither requires an API key.

```bash
python -m examples.quickstart
python -m examples.http_service
```

To train and load a small ACP model on synthetic examples, run the offline demo. It uses a temporary directory and makes no calls to an external model.

```bash
python -m pip install -e '.[acp]'
bash script/reproduce.sh
```

## Supported systems

**RESTA optimizes graph evidence only.** You need access to candidate triples before generation. You can connect a Python object, a third-party SDK, or an HTTP or RPC client without access to the host's source code.

| What the host exposes | How to use RESTA |
| --- | --- |
| Graph retrieval and a generator that accepts external context | Keep both services and call `rag.query()`. |
| Candidate triples only | Use `rag.inspect()` or supply your own generator. |
| Graph evidence alongside text documents | Optimize the graph evidence separately and combine it with documents in your application. |
| Only text chunks, documents, or vectors | Direct integration is unsupported. RESTA does not extract a graph from text. |
| Only a final answer or citations returned after generation | The service must expose an earlier retrieval step. |

## Connect your retriever

Install the optional dependencies for the local encoder, ACP, and token counter.

```bash
python -m pip install -e '.[acp,encoders,tokenizer]'
```

Supply a local BGE-M3 model, the answer model's tokenizer, and ACP weights trained with the same encoder. These assets are not bundled. See the [reproduction guide](docs/reproduction.md) for training inputs.

In the example below, `my_rag` is your existing KG-RAG instance. Replace the example paths with your local paths.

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

`my_rag.retrieve(question)` returns triples in retrieval order. `my_rag.generate(question, context)` must use the supplied evidence without retrieving again. You can also pass bound functions or use the `lightrag`, `graphrag`, `rog`, and `subgraphrag` adapters.

- Already have candidates? Call `rag.optimize(question, triples)` to skip retrieval and generation.
- For async applications, use `await rag.aquery(question)` or `await rag.ainspect(question)`.
- `info.used_k` counts retained triples. `info.tokens` counts only the optimized graph context.

## Connect an HTTP service

`POST /retrieve` must return candidate triples before generation. `POST /generate` is needed only if the remote service will answer the question. It must accept external context and skip retrieval. For a retrieval-only service, replace `service.generate` with your own answer function.

```python
service = resta.HTTPService(base_url, retrieve_path="/retrieve", generate_path="/generate")
rag = resta.register("generic", service, generate=service.generate, **settings)
```

Set `base_url` to the service URL and reuse `settings` from the Python example. The built-in client uses the JSON contract below. Paths, headers, and timeout are configurable. Wrap your existing client in Python functions if the payloads differ.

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

See the [runnable HTTP example](examples/http_service.py).

## Guides and examples

The detailed guides are in Simplified Chinese.

| Task | Guide | Code |
| --- | --- | --- |
| Run the first query | [Quick start](docs/quickstart.md) | [Python example](examples/quickstart.py) |
| Connect an SDK or HTTP service | [Integration](docs/integration.md) | [Adapters](resta/adapters/) |
| Extend the optimizer | [Development](docs/development.md) | [Interfaces](resta/interfaces.py) |
| Train ACP and compare methods | [Reproduction](docs/reproduction.md) | [Run script](script/reproduce.sh) |

This repository accompanies the paper *联合回答质量与开销优化的知识图谱检索增强生成*. Reproduction starts from retrieved candidates. Keep datasets, model weights, API keys, and experiment logs outside the repository.
