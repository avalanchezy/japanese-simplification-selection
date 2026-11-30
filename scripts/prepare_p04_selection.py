"""Prepare four whole-source-group subsets with fixed seed42, from TRAIN on CPU."""
import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jalab.data import load_jsonl, write_json, write_jsonl
from jalab.selection import (LABSE_MODEL, LABSE_REVISION, LaBSEEncoder,
    aggregate_groups, bleu_metric, make_pair_features, select_rows)

BUDGET = 1679
SEEDS = (42,)


def download_model(path):
    import ssl
    from urllib.request import urlopen
    import certifi
    from huggingface_hub import snapshot_download

    files = ["README.md", "config.json", "config_sentence_transformers.json", "modules.json",
             "sentence_bert_config.json", "special_tokens_map.json", "tokenizer.json",
             "tokenizer_config.json", "vocab.txt", "model.safetensors",
             "1_Pooling/config.json", "2_Dense/config.json", "2_Dense/model.safetensors"]
    snapshot_download(LABSE_MODEL, revision=LABSE_REVISION, local_dir=str(path),
                      token=False, allow_patterns=files, max_workers=2)
    url = "https://www.apache.org/licenses/LICENSE-2.0.txt"
    with urlopen(url, timeout=30, context=ssl.create_default_context(cafile=certifi.where())) as response:
        (path / "LICENSE").write_bytes(response.read())
    write_json(path / "source.json", {"model": LABSE_MODEL, "revision": LABSE_REVISION,
        "license": "apache-2.0", "license_declared_in":
        f"https://huggingface.co/{LABSE_MODEL}/blob/{LABSE_REVISION}/README.md",
        "license_text_url": url,
        "license_note": "Model card declares Apache-2.0; LICENSE text is from the canonical Apache URL."})


def answer_token_counts(rows):
    """CPU preflight counts using the plain-SFT answer + EOS convention."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "weights/Qwen2.5-1.5B-Instruct", local_files_only=True)
    counts = {}
    for row in rows:
        total = 0
        for reference in row["references"]:
            ids = tokenizer(reference, add_special_tokens=False, truncation=False)["input_ids"]
            total += len(ids) + int(not ids or ids[-1] != tokenizer.eos_token_id)
        counts[row["id"]] = total
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download the pinned public model first")
    parser.add_argument("--probe", action="store_true", help="Encode 64 real training texts; do not select subsets")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch-size and threads must be positive")
    source = ROOT / "data/processed/p04/segments/train.jsonl"
    rows = load_jsonl(source)
    if len(rows) != 3358 or len({row["id"] for row in rows}) != 3358:
        raise ValueError("This frozen protocol requires 3358 unique training source groups")
    texts = list(dict.fromkeys(text for row in rows for text in [row["source"], *row["references"]]))
    model_path = ROOT / "weights/LaBSE"
    output = ROOT / "runs/p04/selection"
    output.mkdir(parents=True, exist_ok=True)
    if args.download:
        download_model(model_path)
    started = time.perf_counter()
    encoder = LaBSEEncoder(model_path, threads=args.threads)
    load_seconds = time.perf_counter() - started
    encoded_texts = ([texts[i] for i in np.linspace(0, len(texts) - 1, min(64, len(texts)), dtype=int)]
                     if args.probe else texts)
    started = time.perf_counter()

    def progress(done, total):
        if done % 256 == 0 or done == total:
            print(f"CPU LaBSE {done}/{total} elapsed={time.perf_counter() - started:.1f}s", flush=True)

    embeddings, lengths = encoder.encode(encoded_texts, batch_size=args.batch_size, progress=progress)
    elapsed = time.perf_counter() - started
    norms = np.linalg.norm(embeddings, axis=1)
    metadata = {"created_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "cpu_probe" if args.probe else "full_train_features",
        "source_path": str(source.relative_to(ROOT)), "source_groups": len(rows),
        "reference_pairs": sum(len(row["references"]) for row in rows),
        "unique_train_texts": len(texts), "encoded_texts": len(encoded_texts),
        "device": "cpu", "dtype": "float32", "threads": args.threads, "batch_size": args.batch_size,
        "max_sequence_length": encoder.max_length, "embedding_shape": list(embeddings.shape),
        "norm_min": float(norms.min()), "norm_max": float(norms.max()),
        "all_finite": bool(np.isfinite(embeddings).all()),
        "texts_over_limit": sum(length > encoder.max_length for length in lengths),
        "maximum_untruncated_tokens": max(lengths), "model_load_seconds": load_seconds,
        "encoding_seconds": elapsed, "texts_per_second": len(encoded_texts) / elapsed,
        "model": json.loads((model_path / "source.json").read_text(encoding="utf-8")),
        "embedding_pipeline": "raw text.strip -> official tokenizer -> final CLS -> Dense+tanh -> L2",
        "versions": {name: version(name) for name in ("torch", "transformers", "safetensors", "sacrebleu", "fugashi", "unidic-lite")}}
    if args.probe:
        write_json(output / "cpu-probe.json", metadata)
        print(json.dumps(metadata, indent=2), flush=True)
        return
    pairs = make_pair_features(rows, texts, embeddings, lengths, encoder.max_length)
    groups = aggregate_groups(rows, pairs)
    write_jsonl(output / "pair-features.jsonl", pairs)
    write_jsonl(output / "group-features.jsonl", groups)
    np.save(output / "embeddings.npy", embeddings)
    write_jsonl(output / "embedding-index.jsonl", [{"index": i, "text": text} for i, text in enumerate(texts)])
    metadata.update(bleu_signature=str(bleu_metric().get_signature()),
        bleu_range="0 to 1; floating roundoff clipped at endpoints",
        bleu_direction="complex source as hypothesis; simple training reference as reference",
        bleu_normalization="NFKC; collapsed whitespace; fugashi surface; punctuation and case retained",
        aggregation="arithmetic mean of per-reference cosine, BLEU and Q separately; Q is computed before averaging",
        joint_formula="sqrt((1-cosine)^2 + sentence_bleu_0_to_1^2)",
        pair_features="runs/p04/selection/pair-features.jsonl",
        group_features="runs/p04/selection/group-features.jsonl",
        source_reference_pairs_over_limit=sum(pair["source_truncated"] or pair["reference_truncated"] for pair in pairs))
    write_json(output / "feature-metadata.json", metadata)
    del encoder
    answer_counts = answer_token_counts(rows)
    subset_root = ROOT / "data/processed/p04/selection"
    selections = [(f"random-s{seed}", "random", seed) for seed in SEEDS]
    selections += [(method, method, None) for method in ("cos", "bleu", "joint")]
    manifest = {"stage": "offline_subsets_ready_not_trained", "source_path": str(source.relative_to(ROOT)),
        "budget_source_groups": BUDGET, "budget_rule": "floor(3358/2)",
        "feature_metadata": "runs/p04/selection/feature-metadata.json",
        "tie_break": "source ID ascending for deterministic ranking; random samples sorted IDs using Python random.Random(seed)",
        "python_version": sys.version.split()[0],
        "saved_order": "original source train JSONL order; all references retained",
        "training_plan": {"epochs": 3, "batch_size": 16, "gradient_accumulation_steps": 1,
                          "match_optimizer_steps": False, "seeds": list(SEEDS)},
        "answer_token_count_definition": "Qwen tokenizer, add_special_tokens=False, append EOS unless already final; preflight counts, not observed training usage",
        "full_train": {"source_groups": len(rows), "reference_pairs": len(pairs),
                       "answer_tokens_per_epoch": sum(answer_counts.values()),
                       "planned_updates_3_epochs": 3 * math.ceil(len(pairs) / 16)},
        "subsets": {}}
    for name, method, seed in selections:
        chosen = select_rows(rows, groups, method, BUDGET, seed=seed)
        path = subset_root / f"train-{name}.jsonl"
        write_jsonl(path, chosen)
        n_pairs = sum(len(row["references"]) for row in chosen)
        manifest["subsets"][name] = {"path": str(path.relative_to(ROOT)), "method": method,
            "selection_seed": seed, "source_groups": len(chosen), "reference_pairs": n_pairs,
            "article_groups": len({row["group_id"] for row in chosen}),
            "answer_tokens_per_epoch": sum(answer_counts[row["id"]] for row in chosen),
            "planned_updates_3_epochs": 3 * math.ceil(n_pairs / 16),
            "selected_ids": [row["id"] for row in chosen]}
    write_json(subset_root / "selection-manifest.json", manifest)
    print(json.dumps({"stage": manifest["stage"], "subsets": {
        name: {key: value for key, value in subset.items() if key != "selected_ids"}
        for name, subset in manifest["subsets"].items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
