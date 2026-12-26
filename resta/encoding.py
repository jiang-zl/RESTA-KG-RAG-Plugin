"""Optional local encoders. Loading is explicit, with no model downloads."""

from resta.schema import Pool


def token_counter(path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count


def _load(directory, device, *, cross=False):
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    cls = AutoModelForSequenceClassification if cross else AutoModel
    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    model = (
        cls.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    if cross and str(device).startswith("cuda"):
        model.half()
    return tokenizer, model


class Encoder:
    """Local BGE-M3 adapter: normalized CLS embeddings for questions and triples."""

    def __init__(self, directory, device="cpu"):
        self.device = device
        self.tokenizer, self.model = _load(directory, device)

    def encode(self, texts):
        import torch

        batches = []
        with torch.inference_mode():
            for start in range(0, len(texts), 64):
                batch = self.tokenizer(
                    list(texts[start : start + 64]),
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to(self.device)
                cls = self.model(**batch).last_hidden_state[:, 0].float()
                batches.append(torch.nn.functional.normalize(cls, dim=1))
        if not batches:
            return torch.empty((0, self.model.config.hidden_size), device=self.device)
        return torch.cat(batches, dim=0)

    def pool(self, question, triples, **kwargs):
        lines = tuple(triples)
        q = self.encode([question])[0]
        scores = (self.encode(lines) @ q).cpu().tolist()
        return q.cpu().tolist(), Pool(lines, scores, **kwargs)


class CrossEncoder:
    """Local single-logit scorer used by the paired ranking controls."""

    def __init__(self, directory, device="cpu"):
        self.device = device
        self.tokenizer, self.model = _load(directory, device, cross=True)
        if self.model.config.num_labels != 1:
            raise ValueError("Expected a single relevance logit")

    def __call__(self, question, documents):
        import torch

        scores = []
        with torch.inference_mode():
            for start in range(0, len(documents), 256):
                chunk = documents[start : start + 256]
                batch = self.tokenizer(
                    [question] * len(chunk),
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                scores.extend(self.model(**batch).logits[:, 0].float().cpu().tolist())
        return scores
