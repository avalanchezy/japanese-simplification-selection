"""Small, explicit answer-only LoRA training loop for train/dev JSONL files."""

import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import set_seed

from .hf_backend import context_length, encode_prompt, load_model, load_tokenizer
from .simplify import build_prompt


class OverlengthExample(ValueError):
    """The entire prompt and answer must fit; neither is truncated."""


def encode_supervised_example(tokenizer, prompt, answer, max_length):
    if not answer.strip():
        raise ValueError("Training answer must not be empty")
    prompt_ids = encode_prompt(tokenizer, prompt)
    answer_ids = tokenizer(answer, add_special_tokens=False, truncation=False)["input_ids"]
    if not answer_ids:
        raise ValueError("Training answer must contain tokens")
    if answer_ids[-1] != tokenizer.eos_token_id:
        answer_ids.append(tokenizer.eos_token_id)
    input_ids = prompt_ids + answer_ids
    if len(input_ids) > max_length:
        raise OverlengthExample(f"Example length {len(input_ids)} exceeds max_length={max_length}")
    return {"input_ids": input_ids,
            "labels": [-100] * len(prompt_ids) + answer_ids}


class AnswerCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, rows):
        def padded(prefix=""):
            input_key, label_key = prefix + "input_ids", prefix + "labels"
            length = max(len(row[input_key]) for row in rows)
            input_ids, labels, masks = [], [], []
            for row in rows:
                padding = length - len(row[input_key])
                input_ids.append(row[input_key] + [self.pad_token_id] * padding)
                labels.append(row[label_key] + [-100] * padding)
                masks.append([1] * len(row[input_key]) + [0] * padding)
            return {
                input_key: torch.tensor(input_ids, dtype=torch.long),
                label_key: torch.tensor(labels, dtype=torch.long),
                prefix + "attention_mask": torch.tensor(masks, dtype=torch.long),
            }

        batch = padded()
        if "negative_input_ids" in rows[0]:
            batch.update(padded("negative_"))
            batch["contrastive_active"] = torch.tensor(
                [row["contrastive_active"] for row in rows], dtype=torch.bool
            )
        return batch


def _prompt_for_row(row, variant):
    return build_prompt(row, variant)


def prepare_examples(path, tokenizer, variant, max_length, max_samples=None,
                     contrastive=False):
    """Limits count source rows; all references from a selected row stay together."""
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive")
    examples = []
    counts = dict(source_rows=0, references=0, skipped_overlength=0,
                  retained_sources=0, examples=0, input_tokens=0, answer_tokens=0,
                  contrastive_examples=0, contrastive_active_examples=0)
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            if max_samples is not None and counts["source_rows"] >= max_samples:
                break
            row = json.loads(line)
            counts["source_rows"] += 1
            prompt = (_prompt_for_row(row, variant)
                      if variant not in ("access", "length") else None)
            if not isinstance(row["references"], list) or not row["references"]:
                raise ValueError(f"Expected nonempty references list in {path}")
            kept = 0
            for answer in row["references"]:
                counts["references"] += 1
                if variant == "access":
                    from .controls import build_controlled_prompt, reference_controls
                    prompt = build_controlled_prompt(row["source"],
                        **reference_controls(row["source"], answer))
                elif variant == "length":
                    from .controls import build_length_controlled_prompt, reference_length_control
                    prompt = build_length_controlled_prompt(row["source"],
                        length_ratio=reference_length_control(row["source"], answer))
                try:
                    example = encode_supervised_example(tokenizer, prompt, answer, max_length)
                    if contrastive:
                        negative = encode_supervised_example(
                            tokenizer, prompt, row["negative_answer"], max_length
                        )
                        example.update({
                            "negative_input_ids": negative["input_ids"],
                            "negative_labels": negative["labels"],
                            "contrastive_active": bool(row["contrastive_active"]),
                        })
                except OverlengthExample:
                    counts["skipped_overlength"] += 1
                    continue
                examples.append(example)
                kept += 1
                counts["input_tokens"] += len(example["input_ids"])
                counts["answer_tokens"] += sum(token != -100 for token in example["labels"][1:])
                if contrastive:
                    counts["contrastive_examples"] += 1
                    counts["contrastive_active_examples"] += example["contrastive_active"]
            counts["retained_sources"] += bool(kept)
    counts["examples"] = len(examples)
    if not examples:
        raise ValueError(f"No usable examples in {path}: {counts}")
    return examples, counts


def _answer_tokens(batch):
    # Causal-LM loss shifts labels one place; count exactly those supervised targets.
    return int((batch["labels"][:, 1:] != -100).sum())


def _accumulation_groups(loader, accumulation, max_steps=None):
    """Finite epochs keep their short tail; legacy step runs may repeat the loader."""
    iterator = iter(loader)
    step = 0
    while max_steps is None or step < max_steps:
        batches = []
        for _ in range(accumulation):
            try:
                batch = next(iterator)
            except StopIteration:
                if max_steps is None:
                    break
                iterator = iter(loader)
                batch = next(iterator)
            batches.append(batch)
        if not batches:
            break
        yield batches
        step += 1


def _supervised_loss(model, batch, answer_only_logits=False):
    batch = {name: batch[name] for name in ("input_ids", "labels", "attention_mask")}
    if not answer_only_logits:
        return model(**batch).loss
    # Position i predicts labels[i + 1]. Qwen2 accepts shared position indices
    # before lm_head; the transformer still processes the complete input.
    targets = batch["labels"][:, 1:]
    positions = (targets != -100).any(dim=0).nonzero(as_tuple=True)[0]
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                   logits_to_keep=positions).logits
    targets = targets[:, positions]
    valid = targets != -100
    return torch.nn.functional.cross_entropy(logits[valid].float(), targets[valid])


def _per_example_nll(model, batch, answer_only_logits=False, prefix=""):
    input_ids = batch[prefix + "input_ids"]
    attention_mask = batch[prefix + "attention_mask"]
    targets = batch[prefix + "labels"][:, 1:]
    if answer_only_logits:
        positions = (targets != -100).any(dim=0).nonzero(as_tuple=True)[0]
        logits = model(input_ids=input_ids, attention_mask=attention_mask,
                       logits_to_keep=positions).logits
        targets = targets[:, positions]
    else:
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1]
    valid = targets != -100
    token_loss = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1),
        ignore_index=-100, reduction="none",
    ).reshape(targets.shape)
    counts = valid.sum(dim=1)
    return (token_loss * valid).sum(dim=1) / counts, counts


def _evaluate_dev(model, loader, device, answer_only_logits=False):
    model.eval()
    nll = tokens_seen = examples_seen = 0
    with torch.no_grad():
        for batch in loader:
            tokens = _answer_tokens(batch)
            examples_seen += batch["input_ids"].shape[0]
            batch = {name: value.to(device) for name, value in batch.items()}
            loss = _supervised_loss(model, batch, answer_only_logits)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite dev loss")
            nll += float(loss) * tokens
            tokens_seen += tokens
    return dict(dev_loss=nll / tokens_seen, dev_answer_tokens=tokens_seen,
                dev_seen_examples=examples_seen)


def train_from_config(config_path):
    start = time.perf_counter()
    defaults = dict(device="cuda", dtype=None, variant="plain", seed=42,
                    max_length=1024, max_steps=20, batch_size=1,
                    gradient_accumulation_steps=1, learning_rate=2e-4,
                    lora_r=8, lora_alpha=16, gradient_checkpointing=False,
                    revision=None, source_model_revision=None, cache_dir=None,
                    max_train_samples=None, max_dev_samples=None,
                    num_epochs=None, max_grad_norm=None, log_every=10,
                    answer_only_logits=False, contrastive_weight=0.0,
                    contrastive_margin=0.2)
    config = {**defaults, **json.loads(Path(config_path).read_text(encoding="utf-8"))}
    output = Path(config["output_dir"])
    if output.exists():
        raise FileExistsError(f"Experiment output directory already exists: {output}")
    epoch_mode = config["num_epochs"] is not None
    duration_key = "num_epochs" if epoch_mode else "max_steps"
    for name in ("max_length", duration_key, "batch_size", "gradient_accumulation_steps",
                 "lora_r", "log_every"):
        if config[name] < 1:
            raise ValueError(f"{name} must be positive")
    if config["max_grad_norm"] is not None and config["max_grad_norm"] <= 0:
        raise ValueError("max_grad_norm must be positive")
    if epoch_mode:
        # Epoch checkpoint selection always uses the complete usable dev set.
        config["max_dev_samples"] = None
    set_seed(config["seed"])
    device = torch.device(config["device"])
    if config["dtype"] is None:
        config["dtype"] = "bfloat16" if device.type == "cuda" else "float32"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    tokenizer = load_tokenizer(config["model_name"], config["revision"], config["cache_dir"])
    model = load_model(config["model_name"], device, config["dtype"],
                       config["revision"], config["cache_dir"])
    if config["max_length"] > context_length(model, tokenizer):
        raise ValueError("max_length exceeds model context; choose an explicit smaller max_length")
    train_examples, train_counts = prepare_examples(
        config["train_file"], tokenizer, config["variant"], config["max_length"],
        config["max_train_samples"], contrastive=config["contrastive_weight"] > 0,
    )
    dev_examples, dev_counts = prepare_examples(
        config["dev_file"], tokenizer, config["variant"], config["max_length"],
        config["max_dev_samples"],
    )
    resolved_revision = (getattr(model.config, "_commit_hash", None) or config["revision"]
                         or config["source_model_revision"])
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=config["lora_r"], lora_alpha=config["lora_alpha"],
        target_modules="all-linear", lora_dropout=0.0, revision=resolved_revision,
    ))
    model.config.use_cache = False
    if config["gradient_checkpointing"]:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"], weight_decay=0.0)
    collator = AnswerCollator(tokenizer.pad_token_id)
    train_loader = DataLoader(train_examples, batch_size=config["batch_size"], shuffle=True,
                              generator=torch.Generator().manual_seed(config["seed"]),
                              collate_fn=collator)
    dev_loader = DataLoader(dev_examples, batch_size=config["batch_size"], collate_fn=collator)
    output.mkdir(parents=True, exist_ok=False)
    (output / "training_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({"train_data": train_counts, "dev_data": dev_counts}), flush=True)
    setup_seconds = time.perf_counter() - start
    micro_batches = optimizer_steps = train_tokens = train_seen_examples = 0
    train_nll = 0.0
    training_seconds = dev_seconds = 0.0
    epochs, best = [], None
    num_rounds = config["num_epochs"] if epoch_mode else 1
    with ((output / "training_log.jsonl").open("w", encoding="utf-8") as log,
          (output / "epoch_log.jsonl").open("w", encoding="utf-8") as epoch_log):
        for epoch in range(1, num_rounds + 1):
            training_start = time.perf_counter()
            model.train()
            epoch_steps = epoch_micro_batches = epoch_tokens = epoch_seen_examples = 0
            epoch_nll = 0.0
            groups = _accumulation_groups(
                train_loader, config["gradient_accumulation_steps"],
                None if epoch_mode else config["max_steps"],
            )
            for batches in groups:
                step_tokens = sum(_answer_tokens(batch) for batch in batches)
                optimizer.zero_grad(set_to_none=True)
                step_nll = 0.0
                for batch in batches:
                    tokens = _answer_tokens(batch)
                    epoch_seen_examples += batch["input_ids"].shape[0]
                    batch = {name: value.to(device) for name, value in batch.items()}
                    if config["contrastive_weight"] > 0:
                        raise ValueError("Contrastive training mode is not part of this release")
                    base = _supervised_loss(model, batch, config["answer_only_logits"])
                    loss = base * (tokens / step_tokens)
                    positive_nll = float(base.detach()) * tokens
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite training loss at step {optimizer_steps + 1}")
                    loss.backward()
                    step_nll += positive_nll
                    micro_batches += 1
                    epoch_micro_batches += 1
                if config["max_grad_norm"] is not None:
                    torch.nn.utils.clip_grad_norm_(trainable, config["max_grad_norm"])
                optimizer.step()
                optimizer_steps += 1
                epoch_steps += 1
                epoch_tokens += step_tokens
                epoch_nll += step_nll
                record = dict(optimizer_step=optimizer_steps, micro_batches=micro_batches,
                              answer_tokens=step_tokens, loss=step_nll / step_tokens)
                if epoch_mode:
                    record["epoch"] = epoch
                log.write(json.dumps(record) + "\n")
                log.flush()
                if optimizer_steps % config["log_every"] == 0:
                    print(json.dumps(record), flush=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            epoch_training_seconds = time.perf_counter() - training_start
            training_seconds += epoch_training_seconds
            train_tokens += epoch_tokens
            train_seen_examples += epoch_seen_examples
            train_nll += epoch_nll
            dev_start = time.perf_counter()
            dev_result = _evaluate_dev(model, dev_loader, device, config["answer_only_logits"])
            epoch_dev_seconds = time.perf_counter() - dev_start
            dev_seconds += epoch_dev_seconds
            if epoch_mode:
                checkpoint = output / f"epoch-{epoch}"
                model.save_pretrained(checkpoint, safe_serialization=True)
                tokenizer.save_pretrained(checkpoint)
                epoch_record = dict(
                    epoch=epoch, optimizer_steps=epoch_steps, micro_batches=epoch_micro_batches,
                    train_seen_examples=epoch_seen_examples, train_answer_tokens=epoch_tokens,
                    train_loss=epoch_nll / epoch_tokens, **dev_result,
                    training_seconds=epoch_training_seconds, dev_seconds=epoch_dev_seconds,
                    adapter_path=str(checkpoint),
                )
                epochs.append(epoch_record)
                if best is None or epoch_record["dev_loss"] < best["dev_loss"]:
                    best = epoch_record
                epoch_log.write(json.dumps(epoch_record) + "\n")
                epoch_log.flush()
                print(json.dumps(epoch_record), flush=True)
    # Preserve the historical adapter location. This is the final model, whereas
    # best_adapter_path below is selected only from full-dev epoch measurements.
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    result = dict(
        optimizer_steps=optimizer_steps, micro_batches=micro_batches,
        train_loss=train_nll / train_tokens, **dev_result,
        train_answer_tokens=train_tokens,
        train_seen_examples=train_seen_examples, train_data=train_counts, dev_data=dev_counts,
        trainable_parameters=sum(p.numel() for p in trainable),
        total_parameters=sum(p.numel() for p in model.parameters()),
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
        setup_seconds=setup_seconds, training_seconds=training_seconds,
        dev_seconds=dev_seconds, total_seconds=time.perf_counter() - start,
        resolved_revision=resolved_revision,
        source_model_revision=config["source_model_revision"] or resolved_revision,
        epochs=epochs, best_epoch=best["epoch"] if best else None,
        best_dev_loss=best["dev_loss"] if best else dev_result["dev_loss"],
        best_adapter_path=best["adapter_path"] if best else str(output),
        final_epoch=config["num_epochs"], final_adapter_path=str(output), config=config,
    )
    (output / "training_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return result
