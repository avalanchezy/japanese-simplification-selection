"""CPU Japanese NLI scoring of source -> candidate, not a fidelity gold label."""

from collections import Counter
from pathlib import Path
import time


LABELS = ('entailment', 'contradiction', 'neutral')


def label_mapping(config):
    mapping = {int(key): str(value).lower() for key, value in config.id2label.items()}
    if set(mapping) != {0, 1, 2} or set(mapping.values()) != set(LABELS):
        raise ValueError('NLI config must explicitly identify the three label indices')
    return mapping


def score_pairs(pairs, tokenizer, model, *, batch_size=8, max_length=512, progress=None):
    """Score unique raw sentence pairs once, retaining every request and length.

    The caller supplies an eval-mode CPU FP32 model. Joint length includes model
    special tokens. No truncation is used, including for unscorable pairs.
    """
    import torch

    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    mapping = label_mapping(model.config)
    started = time.perf_counter()
    unique = list(dict.fromkeys(pairs))
    indices = {pair: index for index, pair in enumerate(unique)}
    encoded, results = [], []
    for index, (premise, hypothesis) in enumerate(unique):
        inputs = tokenizer(premise, hypothesis, truncation=False,
                           add_special_tokens=True, verbose=False)
        length = len(inputs['input_ids'])
        status = ('empty_premise' if not premise.strip() else
                  'empty_hypothesis' if not hypothesis.strip() else
                  'overlength' if length > max_length else 'scored')
        encoded.append(inputs)
        results.append(dict(pair_index=index, joint_tokens=length, status=status, scores=None))
    tokenize_seconds = time.perf_counter() - started
    order = sorted((i for i, result in enumerate(results) if result['status'] == 'scored'),
                   key=lambda i: results[i]['joint_tokens'])
    inference_started = time.perf_counter()
    batches = 0
    with torch.inference_mode():
        for begin in range(0, len(order), batch_size):
            selected = order[begin:begin + batch_size]
            inputs = tokenizer.pad([encoded[i] for i in selected], padding=True, return_tensors='pt')
            probabilities = torch.softmax(model(**inputs).logits.float(), dim=-1).cpu().tolist()
            for index, values in zip(selected, probabilities):
                results[index]['scores'] = {mapping[i]: float(values[i]) for i in range(3)}
            batches += 1
            if progress:
                progress(begin + len(selected), len(order))
    inference_seconds = time.perf_counter() - inference_started
    requested = [dict(results[indices[pair]], scores=(dict(results[indices[pair]]['scores'])
                 if results[indices[pair]]['scores'] is not None else None)) for pair in pairs]
    statistics = dict(pair_requests=len(pairs), unique_pairs=len(unique),
        reused_pair_requests=len(pairs) - len(unique), unique_scored_pairs=len(order),
        unique_unavailable_counts=dict(Counter(r['status'] for r in results if r['scores'] is None)),
        model_forward_batches=batches, tokenize_seconds=tokenize_seconds,
        inference_seconds=inference_seconds, total_seconds=time.perf_counter() - started)
    return requested, statistics


class JapaneseNLIScorer:
    """The saved three-class checkpoint, loaded locally on CPU in FP32/eval."""

    def __init__(self, model_path, threads=4):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        started = time.perf_counter()
        torch.set_num_threads(threads)
        self.tokenizer = AutoTokenizer.from_pretrained(Path(model_path), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            Path(model_path), local_files_only=True, dtype=torch.float32).to('cpu').eval()
        self.label_mapping = label_mapping(self.model.config)
        self.max_length = 512
        if self.model.config.max_position_embeddings < self.max_length:
            raise ValueError('The checkpoint cannot support the fixed 512-token pair limit')
        self.load_seconds = time.perf_counter() - started

    def score_pairs(self, pairs, batch_size=8, progress=None):
        return score_pairs(pairs, self.tokenizer, self.model, batch_size=batch_size,
                           max_length=self.max_length, progress=progress)


def select_pool(pools, pair_results):
    """Select by max entailment, exact tie -> low ID; unavailable -> original 0."""
    if sum(len(row['candidates']) for row in pools) != len(pair_results):
        raise ValueError('Each candidate must have one NLI result in pool order')
    outputs, details, offset = [], [], 0
    for row in pools:
        candidates = row['candidates']
        results = pair_results[offset:offset + len(candidates)]
        offset += len(candidates)
        valid = [i for i, result in enumerate(results) if result['scores'] is not None]
        if valid:
            selected = min(valid, key=lambda i: (-results[i]['scores']['entailment'], candidates[i]['candidate_id']))
        else:
            selected = next(i for i, candidate in enumerate(candidates) if candidate['candidate_id'] == 0)
        candidate, result = candidates[selected], results[selected]
        identity = {key: row[key] for key in ('id', 'group_id', 'source')}
        outputs.append(dict(identity, prediction=candidate['prediction'], variant='nli_entailment',
            selected_candidate_id=candidate['candidate_id'], nli_scores=result['scores'],
            selection_reason='maximum_entailment' if valid else 'all_nli_unavailable_keep_candidate0',
            fallback=not bool(valid), finish_reason=candidate.get('finish_reason'),
            new_tokens=candidate.get('new_tokens')))
        details.extend(dict(identity, candidate_id=candidate['candidate_id'], prediction=candidate['prediction'],
                            finish_reason=candidate.get('finish_reason'), **result)
                       for candidate, result in zip(candidates, results))
    return outputs, details
