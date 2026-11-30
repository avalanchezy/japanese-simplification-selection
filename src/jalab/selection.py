"""Train-only R3 filtering adaptation; surface/embedding features are not gold."""
import json
import random
from collections import defaultdict
from functools import lru_cache
from math import hypot
from pathlib import Path
from statistics import mean

import numpy as np
from sacrebleu.metrics import BLEU

from .sari import tokenize_ja

LABSE_MODEL = "sentence-transformers/LaBSE"
LABSE_REVISION = "836121a0533e5664b21c7aacc5d22951f2b8b25b"


@lru_cache(maxsize=1)
def bleu_metric():
    return BLEU(tokenize="none", lowercase=False, smooth_method="exp",
                effective_order=True, max_ngram_order=4)


def sentence_bleu(source, reference):
    """BLEU(source hypothesis, [simple reference]) / 100; fixed Japanese tokens."""
    score = bleu_metric().sentence_score(" ".join(tokenize_ja(source)),
        [" ".join(tokenize_ja(reference))]).score / 100
    return min(1.0, max(0.0, score))  # Exact copies can exceed 1 by floating roundoff.


def quality_score(cosine, bleu):
    return hypot(1 - cosine, bleu)


def aggregate_groups(rows, pairs):
    by_id = defaultdict(list)
    for pair in pairs:
        by_id[pair["id"]].append(pair)
    groups = []
    for row in rows:
        values = by_id[row["id"]]
        if sorted(value["reference_index"] for value in values) != list(range(len(row["references"]))):
            raise ValueError(f"Missing or duplicate reference features: {row['id']}")
        groups.append({"id": row["id"], "group_id": row.get("group_id"),
                       "n_references": len(values),
                       **{name: mean(value[name] for value in values)
                          for name in ("cosine", "bleu", "joint")}})
    return groups


def select_rows(rows, groups, method, budget, *, seed=None):
    """Select whole reference groups, then restore original train-file order."""
    if not 0 < budget <= len(rows):
        raise ValueError("Budget must fit the source-group population")
    if method == "random":
        if seed is None:
            raise ValueError("Random selection requires an explicit seed")
        selected = set(random.Random(seed).sample(sorted(row["id"] for row in rows), budget))
    else:
        field = {"cos": "cosine", "bleu": "bleu", "joint": "joint"}[method]
        direction = -1 if method == "cos" else 1
        ranked = sorted(groups, key=lambda row: (direction * row[field], row["id"]))
        selected = {row["id"] for row in ranked[:budget]}
    return [row for row in rows if row["id"] in selected]


def project_labse_cls(hidden_states, dense):
    """Official LaBSE modules: last-layer CLS -> learned Dense+tanh -> L2."""
    import torch
    return torch.nn.functional.normalize(torch.tanh(dense(hidden_states[:, 0, :])), p=2, dim=1)


class LaBSEEncoder:
    """CPU-only implementation of the pinned saved SentenceTransformers modules."""

    def __init__(self, model_path, threads=4):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        model_path = Path(model_path)
        torch.set_num_threads(threads)
        self.max_length = json.loads((model_path / "sentence_bert_config.json").read_text())["max_seq_length"]
        pooling = json.loads((model_path / "1_Pooling/config.json").read_text())
        if not pooling["pooling_mode_cls_token"] or pooling["pooling_mode_mean_tokens"]:
            raise ValueError("Expected the official LaBSE CLS pooling configuration")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True,
                                              dtype=torch.float32).to("cpu").eval()
        config = json.loads((model_path / "2_Dense/config.json").read_text())
        self.dimension = config["out_features"]
        self.dense = torch.nn.Linear(config["in_features"], config["out_features"], bias=config["bias"])
        state = load_file(str(model_path / "2_Dense/model.safetensors"), device="cpu")
        self.dense.load_state_dict({key.removeprefix("linear."): value for key, value in state.items()})
        self.dense.eval()

    def token_lengths(self, texts):
        encoded = self.tokenizer([text.strip() for text in texts], padding=False,
                                 truncation=False, verbose=False)
        return [len(ids) for ids in encoded["input_ids"]]

    def encode(self, texts, batch_size=8, progress=None):
        import torch
        lengths = self.token_lengths(texts)
        order = sorted(range(len(texts)), key=lambda i: lengths[i])
        vectors = np.empty((len(texts), self.dimension), dtype=np.float32)
        with torch.inference_mode():
            for begin in range(0, len(order), batch_size):
                indices = order[begin:begin + batch_size]
                inputs = self.tokenizer([texts[i].strip() for i in indices], padding=True,
                    truncation="longest_first", max_length=self.max_length, return_tensors="pt")
                vectors[indices] = project_labse_cls(self.model(**inputs).last_hidden_state, self.dense).numpy()
                if progress:
                    progress(begin + len(indices), len(texts))
        return vectors, lengths


def make_pair_features(rows, texts, embeddings, lengths, max_length=256):
    indices = {text: i for i, text in enumerate(texts)}
    pairs = []
    for row in rows:
        left = indices[row["source"]]
        for reference_index, reference in enumerate(row["references"]):
            right = indices[reference]
            cosine = float(np.clip(np.dot(embeddings[left], embeddings[right]), -1, 1))
            bleu = sentence_bleu(row["source"], reference)
            pairs.append({"id": row["id"], "group_id": row.get("group_id"),
                "reference_index": reference_index, "cosine": cosine, "bleu": bleu,
                "joint": quality_score(cosine, bleu),
                "source_embedding_index": left, "reference_embedding_index": right,
                "source_tokens_labse": lengths[left], "reference_tokens_labse": lengths[right],
                "source_truncated": lengths[left] > max_length,
                "reference_truncated": lengths[right] > max_length})
    return pairs
