# 快速开始

在仓库根目录使用 Python 3.10 或更高版本。示例使用虚构的小型知识图谱。运行时无需外网或密钥。

## 看懂一次请求

```bash
python -m examples.quickstart      # Python 对象
python -m examples.http_service    # 仅访问本机临时服务
```

问题是“电影 Orion 的导演出生在哪里”。检索器返回三条事实，其中一条是无关影片的类型。查看输出，确认排在前面的两条事实能连成 `Orion → Ren → Harbor`。此例用简化的预算函数展示调用过程。

## 跑通真实 ACP

```bash
python -m pip install -e '.[acp]'
bash script/reproduce.sh
```

脚本在临时目录中完成制标、训练、加载、问答和三组对照，退出后自动清理。演示用字符数代替 Token 数，仅验证流程。

## 选对调用方式

```python
answer = rag.query(question)
answer, info = rag.query(question, details=True)
info = rag.inspect(question)
```

三种写法任选其一。已有候选三元组时，可直接调用 `rag.optimize(question, triples)`，跳过检索和生成。`details=True` 一次返回答案与证据，避免重复检索。`inspect` 跳过回答模型，检索阶段仍可能调用原系统的关键词模型。

`info.text` 是送给生成器的证据，`info.used_k` 是实际保留的条数，`info.tokens` 统计证据文本长度。接入真实数据见[工程接入](integration.md)。
