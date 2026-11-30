"""Independent full-finetuning and greedy inference baseline for Japanese T5."""

import json
import time
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, set_seed


class Seq2SeqOverlength(ValueError):
    def __init__(self, input_tokens, answer_tokens):
        super().__init__(f"Seq2seq example exceeds length limit: input={input_tokens}, answer={answer_tokens}")
        self.input_tokens = input_tokens
        self.answer_tokens = answer_tokens


def _encode_text(tokenizer, text):
    ids = tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
    if not ids or ids[-1] != tokenizer.eos_token_id:
        ids.append(tokenizer.eos_token_id)
    return ids


def encode_seq2seq_example(tokenizer, source, answer, max_source_length,
                           max_target_length, input_prefix=""):
    if not answer.strip():
        raise ValueError("Training answer must not be empty")
    inputs = _encode_text(tokenizer, input_prefix + source)
    labels = _encode_text(tokenizer, answer)
    if len(inputs) > max_source_length or len(labels) > max_target_length:
        raise Seq2SeqOverlength(len(inputs), len(labels))
    return {"input_ids": inputs, "labels": labels}


def prepare_seq2seq_examples(path, tokenizer, max_source_length, max_target_length,
                             input_prefix="", max_samples=None):
    """Expand every reference; sample limits count source rows, never references."""
    examples = []
    counts = dict(source_rows=0, references=0, skipped_overlength=0, retained_sources=0,
                  examples=0, input_tokens=0, answer_tokens=0, excluded_examples=[])
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            if max_samples is not None and counts["source_rows"] >= max_samples:
                break
            row = json.loads(line)
            counts["source_rows"] += 1
            if not isinstance(row["references"], list) or not row["references"]:
                raise ValueError(f"Expected nonempty references list in {path}")
            kept = 0
            for reference_index, answer in enumerate(row["references"]):
                counts["references"] += 1
                try:
                    example = encode_seq2seq_example(tokenizer, row["source"], answer,
                        max_source_length, max_target_length, input_prefix)
                except Seq2SeqOverlength as error:
                    counts["skipped_overlength"] += 1
                    counts["excluded_examples"].append(dict(
                        id=row.get("id", counts["source_rows"]), reference_index=reference_index,
                        input_tokens=error.input_tokens, answer_tokens=error.answer_tokens))
                    continue
                examples.append(example)
                kept += 1
                counts["input_tokens"] += len(example["input_ids"])
                counts["answer_tokens"] += len(example["labels"])
            counts["retained_sources"] += bool(kept)
    counts["examples"] = len(examples)
    if not examples:
        raise ValueError(f"No usable examples in {path}: {counts}")
    return examples, counts


class Seq2SeqCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, rows):
        input_length = max(len(row["input_ids"]) for row in rows)
        target_length = max(len(row["labels"]) for row in rows)
        batch = dict(input_ids=[], attention_mask=[], labels=[], decoder_attention_mask=[])
        for row in rows:
            ni, nt = len(row["input_ids"]), len(row["labels"])
            batch["input_ids"].append(row["input_ids"] + [self.pad_token_id] * (input_length - ni))
            batch["attention_mask"].append([1] * ni + [0] * (input_length - ni))
            batch["labels"].append(row["labels"] + [-100] * (target_length - nt))
            # Position zero is the decoder start token, even though T5 uses pad_id.
            batch["decoder_attention_mask"].append([1] * nt + [0] * (target_length - nt))
        return {name: torch.tensor(value, dtype=torch.long) for name, value in batch.items()}


def _autocast(device, amp_dtype):
    # Parameters and AdamW state stay float32; CUDA may use BF16 activations.
    return (torch.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda" and amp_dtype == "bfloat16" else nullcontext())


def evaluate_seq2seq(model, loader, device, amp_dtype=None):
    model.eval()
    nll = tokens_seen = examples_seen = 0
    with torch.no_grad():
        for batch in loader:
            tokens = int((batch["labels"] != -100).sum())
            examples_seen += batch["input_ids"].shape[0]
            batch = {name: value.to(device) for name, value in batch.items()}
            with _autocast(device, amp_dtype):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite seq2seq dev loss")
            nll += float(loss) * tokens
            tokens_seen += tokens
    return dict(dev_loss=nll / tokens_seen, dev_answer_tokens=tokens_seen,
                dev_seen_examples=examples_seen)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def train_seq2seq_from_config(config_path):
    start = time.perf_counter()
    defaults = dict(model_name="megagonlabs/t5-base-japanese-web", device="cuda",
                    revision=None, source_model_revision=None, cache_dir=None, seed=42,
                    num_epochs=3, batch_size=4, gradient_accumulation_steps=4,
                    learning_rate=1e-4, weight_decay=0.01, max_grad_norm=1.0,
                    max_source_length=1024, max_target_length=256, input_prefix="",
                    gradient_checkpointing=True, amp_dtype="bfloat16",
                    max_train_samples=None, log_every=10)
    config = {**defaults, **json.loads(Path(config_path).read_text(encoding="utf-8"))}
    output = Path(config["output_dir"])
    if output.exists():
        raise FileExistsError(output)
    for name in ("num_epochs", "batch_size", "gradient_accumulation_steps", "max_source_length",
                 "max_target_length", "log_every"):
        if config[name] < 1:
            raise ValueError(f"{name} must be positive")
    if config["amp_dtype"] not in (None, "bfloat16"):
        raise ValueError("amp_dtype must be null or bfloat16")
    set_seed(config["seed"])
    device = torch.device(config["device"])
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=False,
        revision=config["revision"], cache_dir=config["cache_dir"])
    model = AutoModelForSeq2SeqLM.from_pretrained(config["model_name"], dtype=torch.float32,
        revision=config["revision"], cache_dir=config["cache_dir"]).to(device)
    model.config.use_cache = False
    if config["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    train_examples, train_counts = prepare_seq2seq_examples(config["train_file"], tokenizer,
        config["max_source_length"], config["max_target_length"], config["input_prefix"],
        config["max_train_samples"])
    dev_examples, dev_counts = prepare_seq2seq_examples(config["dev_file"], tokenizer,
        config["max_source_length"], config["max_target_length"], config["input_prefix"])
    collator = Seq2SeqCollator(tokenizer.pad_token_id)
    loader = DataLoader(train_examples, batch_size=config["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(config["seed"]), collate_fn=collator)
    dev_loader = DataLoader(dev_examples, batch_size=config["batch_size"], collate_fn=collator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    output.mkdir(parents=True)
    _write_json(output / "training_config.json", config)
    _write_json(output / "data_counts.json", {"train": train_counts, "dev": dev_counts})
    print(json.dumps({"train_data": train_counts, "dev_data": dev_counts}), flush=True)
    epochs, best = [], None
    total_steps = total_micro_batches = total_tokens = total_examples = 0
    total_nll = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with ((output / "training_log.jsonl").open("w", encoding="utf-8") as log,
          (output / "epoch_log.jsonl").open("w", encoding="utf-8") as epoch_log):
        for epoch in range(1, config["num_epochs"] + 1):
            epoch_start = time.perf_counter()
            model.train()
            iterator = iter(loader)
            steps = micro_batches = tokens_seen = examples_seen = 0
            nll = 0.0
            while batches := list(islice(iterator, config["gradient_accumulation_steps"])):
                group_tokens = sum(int((batch["labels"] != -100).sum()) for batch in batches)
                optimizer.zero_grad(set_to_none=True)
                step_nll = 0.0
                for batch in batches:
                    tokens = int((batch["labels"] != -100).sum())
                    examples_seen += batch["input_ids"].shape[0]
                    batch = {name: value.to(device) for name, value in batch.items()}
                    with _autocast(device, config["amp_dtype"]):
                        loss = model(**batch).loss
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite seq2seq loss at step {total_steps + 1}")
                    (loss * (tokens / group_tokens)).backward()
                    step_nll += float(loss.detach()) * tokens
                    micro_batches += 1
                if config["max_grad_norm"] is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
                optimizer.step()
                steps += 1
                total_steps += 1
                tokens_seen += group_tokens
                nll += step_nll
                record = dict(epoch=epoch, optimizer_step=total_steps,
                              answer_tokens=group_tokens, loss=step_nll / group_tokens)
                log.write(json.dumps(record) + "\n")
                log.flush()
                if total_steps % config["log_every"] == 0:
                    print(json.dumps(record), flush=True)
            dev = evaluate_seq2seq(model, dev_loader, device, config["amp_dtype"])
            checkpoint = output / f"epoch-{epoch}"
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
            _write_json(checkpoint / "training_config.json", config)
            record = dict(epoch=epoch, optimizer_steps=steps, micro_batches=micro_batches,
                train_seen_examples=examples_seen, train_answer_tokens=tokens_seen,
                train_loss=nll / tokens_seen, **dev, checkpoint_path=str(checkpoint),
                elapsed_seconds=time.perf_counter() - epoch_start)
            epochs.append(record)
            if best is None or dev["dev_loss"] < best["dev_loss"]:
                best = record
            epoch_log.write(json.dumps(record) + "\n")
            epoch_log.flush()
            print(json.dumps(record), flush=True)
            total_micro_batches += micro_batches
            total_tokens += tokens_seen
            total_examples += examples_seen
            total_nll += nll
    result = dict(config=config, epochs=epochs, best_epoch=best["epoch"],
        best_dev_loss=best["dev_loss"], best_checkpoint_path=best["checkpoint_path"],
        final_checkpoint_path=epochs[-1]["checkpoint_path"], dev_loss=epochs[-1]["dev_loss"],
        train_loss=total_nll / total_tokens, optimizer_steps=total_steps,
        micro_batches=total_micro_batches, train_seen_examples=total_examples,
        train_answer_tokens=total_tokens, train_data=train_counts, dev_data=dev_counts,
        total_parameters=sum(p.numel() for p in model.parameters()),
        resolved_revision=getattr(model.config, "_commit_hash", None) or config["revision"]
                          or config["source_model_revision"],
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        total_seconds=time.perf_counter() - start)
    _write_json(output / "training_result.json", result)
    return result


class Seq2SeqGenerator:
    def __init__(self, model_name, device="cuda", max_source_length=None,
                 max_new_tokens=256, input_prefix=None, revision=None, cache_dir=None):
        self.device = torch.device(device)
        saved_config = Path(model_name) / "training_config.json"
        config = json.loads(saved_config.read_text(encoding="utf-8")) if saved_config.is_file() else {}
        self.max_source_length = max_source_length or config.get("max_source_length", 1024)
        self.input_prefix = config.get("input_prefix", "") if input_prefix is None else input_prefix
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False,
                                                       revision=revision, cache_dir=cache_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.float32,
                                                          revision=revision, cache_dir=cache_dir).to(self.device)
        self.model.eval()
        self.model.config.use_cache = True

    def generate_batch(self, sources):
        if not sources:
            return []
        inputs = [_encode_text(self.tokenizer, self.input_prefix + source) for source in sources]
        if any(len(ids) > self.max_source_length for ids in inputs):
            raise ValueError(f"Input exceeds max_source_length={self.max_source_length}; not truncated")
        length = max(map(len, inputs))
        batch = {
            "input_ids": torch.tensor([ids + [self.tokenizer.pad_token_id] * (length - len(ids))
                                        for ids in inputs], device=self.device),
            "attention_mask": torch.tensor([[1] * len(ids) + [0] * (length - len(ids))
                                             for ids in inputs], device=self.device),
        }
        with torch.inference_mode():
            generated = self.model.generate(**batch, max_new_tokens=self.max_new_tokens,
                                             do_sample=False, num_beams=1, use_cache=True)
        records = []
        for ids, output in zip(inputs, generated.tolist()):
            new_ids = output[1:]  # T5's decoder-start token is not generated text.
            eos = self.tokenizer.eos_token_id in new_ids
            if eos:
                new_ids = new_ids[:new_ids.index(self.tokenizer.eos_token_id) + 1]
            records.append(dict(text=self.tokenizer.decode(new_ids, skip_special_tokens=True),
                                input_tokens=len(ids), new_tokens=len(new_ids),
                                finish_reason="eos" if eos else "length"))
        return records
