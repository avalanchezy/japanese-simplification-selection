"""Hugging Face causal-LM inference, shared prompt encoding, and LoRA reload."""

import time
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


def encode_prompt(tokenizer, prompt):
    """Use exactly the same assistant prefix for generation and supervision."""
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True,
        )
    return tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]


def resolve_dtype(dtype, device):
    if dtype is None:
        dtype = "bfloat16" if torch.device(device).type == "cuda" else "float32"
    return {"bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]


def load_tokenizer(model_name, revision=None, cache_dir=None):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, cache_dir=cache_dir,
    )
    if tokenizer.eos_token_id is None:
        raise ValueError("A causal LM tokenizer with an EOS token is required")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_name, device, dtype=None, revision=None, cache_dir=None):
    return AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, cache_dir=cache_dir,
        dtype=resolve_dtype(dtype, device),
    ).to(device)


def context_length(model, tokenizer):
    return min(model.config.max_position_embeddings, tokenizer.model_max_length)


class HFGenerator:
    def __init__(self, model_name, adapter_path=None, device="cuda", dtype=None,
                 max_new_tokens=128, temperature=0, revision=None, cache_dir=None):
        if max_new_tokens < 1 or temperature < 0:
            raise ValueError("max_new_tokens must be positive and temperature nonnegative")
        start = time.perf_counter()
        self.model_name = str(model_name)
        source_file = Path(model_name) / 'source.json'
        self.model_source = json.loads(source_file.read_text(encoding='utf-8')) if source_file.is_file() else None
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        if adapter_path:
            from peft import PeftConfig
            revision = revision or PeftConfig.from_pretrained(adapter_path).revision
        self.revision = revision
        self.tokenizer = load_tokenizer(
            adapter_path or model_name,
            revision=None if adapter_path else revision, cache_dir=cache_dir,
        )
        self.model = load_model(model_name, device, dtype, revision, cache_dir)
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self.context_length = context_length(self.model, self.tokenizer)
        self.load_seconds = time.perf_counter() - start
        self.generation_calls = 0
        self.generated_sequences = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.generation_seconds = 0.0

    def generate(self, prompt, n=1, seed=42):
        if n < 1:
            raise ValueError("n must be positive")
        ids = encode_prompt(self.tokenizer, prompt)
        if not ids or len(ids) + self.max_new_tokens > self.context_length:
            raise ValueError(
                f"Prompt ({len(ids)}) plus max_new_tokens ({self.max_new_tokens}) "
                f"exceeds model context ({self.context_length}), or prompt is empty"
            )
        inputs = torch.tensor([ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(inputs)
        # A fresh config avoids inheriting sampling settings during greedy decoding.
        generation = GenerationConfig(
            max_new_tokens=self.max_new_tokens, do_sample=self.temperature > 0,
            eos_token_id=self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
            **({"temperature": self.temperature} if self.temperature > 0 else {}),
        )
        torch.manual_seed(seed)
        start = time.perf_counter()
        texts = []
        with torch.inference_mode():
            for _ in range(n):
                output = self.model.generate(
                    input_ids=inputs, attention_mask=attention_mask,
                    generation_config=generation,
                )[0, len(ids):]
                texts.append(self.tokenizer.decode(output, skip_special_tokens=True))
                self.output_tokens += output.numel()
        self.generation_seconds += time.perf_counter() - start
        self.generation_calls += 1
        self.generated_sequences += n
        self.input_tokens += len(ids) * n
        return texts

    def generate_batch(self, prompts, seed=42):
        """Left-padded decoding, returning token counts and actual stop reasons."""
        if not prompts:
            return []
        encoded = [encode_prompt(self.tokenizer, prompt) for prompt in prompts]
        if any(not ids or len(ids) + self.max_new_tokens > self.context_length for ids in encoded):
            raise ValueError('Batch prompt exceeds model context or is empty')
        width = max(map(len, encoded))
        padded = [[self.tokenizer.pad_token_id] * (width - len(ids)) + ids for ids in encoded]
        masks = [[0] * (width - len(ids)) + [1] * len(ids) for ids in encoded]
        inputs = torch.tensor(padded, dtype=torch.long, device=self.device)
        attention_mask = torch.tensor(masks, dtype=torch.long, device=self.device)
        eos = self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos)
        generation = GenerationConfig(
            max_new_tokens=self.max_new_tokens, do_sample=self.temperature > 0,
            eos_token_id=eos, pad_token_id=self.tokenizer.pad_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
            **({'temperature': self.temperature} if self.temperature > 0 else {}),
        )
        torch.manual_seed(seed)
        start = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(input_ids=inputs, attention_mask=attention_mask,
                                            generation_config=generation)[:, width:]
        results = []
        for ids, output in zip(encoded, generated.tolist()):
            stop = next((i for i, token in enumerate(output) if token in eos_ids), None)
            tokens = output if stop is None else output[:stop + 1]
            results.append({'text': self.tokenizer.decode(tokens, skip_special_tokens=True),
                            'prompt_tokens': len(ids), 'new_tokens': len(tokens),
                            'finish_reason': 'length' if stop is None else 'eos'})
        self.generation_seconds += time.perf_counter() - start
        self.generation_calls += 1
        self.generated_sequences += len(prompts)
        self.input_tokens += sum(map(len, encoded))
        self.output_tokens += sum(r['new_tokens'] for r in results)
        return results

    def metadata(self):
        return {
            "model_name": self.model_name, "adapter_path": self.adapter_path,
            "model_source": self.model_source,
            "requested_revision": self.revision,
            "resolved_revision": getattr(self.model.config, "_commit_hash", None),
            "device": str(self.device), "dtype": str(next(self.model.parameters()).dtype),
            "total_parameters": sum(p.numel() for p in self.model.parameters()),
            "context_length": self.context_length, "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature, "generation_calls": self.generation_calls,
            "generated_sequences": self.generated_sequences,
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "load_seconds": self.load_seconds,
            "generation_seconds": self.generation_seconds,
        }
