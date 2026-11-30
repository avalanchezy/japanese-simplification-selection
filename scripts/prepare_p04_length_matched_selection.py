"""Frozen seed42 TRAIN-only length-matched random control; CPU tokenization only."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jalab.data import load_jsonl, normalize, write_json, write_jsonl

TRAIN = 'data/processed/p04/segments/train.jsonl'
JOINT = 'data/processed/p04/selection/train-joint.jsonl'
SUBSET = 'data/processed/p04/selection/train-lengthmatch-s42.jsonl'
OUTPUT = 'runs/p04/lengthmatch-selection'
CONFIG = 'configs/p04-selection-lengthmatch-s42.json'
JOINT_CONFIG = 'configs/p04-selection-joint-s42.json'
QUANTILES = (0, .25, .5, .75, 1)


def make_features(rows):
    features = []
    for row in rows:
        source_length = len(normalize(row['source']))
        lengths = [len(normalize(ref)) for ref in row['references']]
        if source_length == 0 or not lengths:
            raise ValueError(f"Nonempty source and original references required: {row['id']}")
        mean_length = sum(lengths) / len(lengths)
        features.append(dict(id=row['id'], group_id=row['group_id'],
            source_length=source_length, reference_lengths=lengths,
            n_references=len(lengths), mean_reference_length=mean_length,
            mean_ratio=mean_length / source_length))
    edges = {
        'source_length': np.quantile([f['source_length'] for f in features], [.25, .5, .75], method='linear').tolist(),
        'mean_ratio': np.quantile([f['mean_ratio'] for f in features], [.25, .5, .75], method='linear').tolist()}
    for feature in features:
        feature['source_length_bin'] = int(np.searchsorted(edges['source_length'], feature['source_length'], side='right'))
        feature['mean_ratio_bin'] = int(np.searchsorted(edges['mean_ratio'], feature['mean_ratio'], side='right'))
    return features, edges


def stratum(feature):
    return feature['n_references'], feature['source_length_bin'], feature['mean_ratio_bin']


def build_selection(rows, joint_rows):
    by_id = {row['id']: row for row in rows}
    joint_ids = {row['id'] for row in joint_rows}
    if len(by_id) != len(rows) or len(joint_ids) != len(joint_rows):
        raise ValueError('Training and Joint source IDs must each be unique')
    if any(by_id.get(row['id']) != row for row in joint_rows):
        raise ValueError('Joint must retain complete original training rows and references')
    features, edges = make_features(rows)
    populations = defaultdict(list)
    quotas = Counter()
    for feature in features:
        key = stratum(feature)
        populations[key].append(feature['id'])
        if feature['id'] in joint_ids:
            quotas[key] += 1
    rng = random.Random(42)
    selected_ids = set()
    strata = []
    for key in sorted(populations):
        ids = sorted(populations[key])
        selected = rng.sample(ids, quotas[key]) if quotas[key] else []
        selected_ids.update(selected)
        strata.append(dict(n_references=key[0], source_length_bin=key[1], mean_ratio_bin=key[2],
                           population=len(ids), joint=quotas[key], selected=len(selected)))
    for feature in features:
        feature['joint_selected'] = feature['id'] in joint_ids
        feature['lengthmatch_selected'] = feature['id'] in selected_ids
    return dict(rows=[row for row in rows if row['id'] in selected_ids],
                features=features, edges=edges, strata=strata)


def describe(values):
    return dict(mean=float(np.mean(values)), quantiles=dict(zip(
        ('p0', 'p25', 'p50', 'p75', 'p100'),
        np.quantile(values, QUANTILES, method='linear').tolist())))


def population_summary(features, answer_counts, batch_size=16, epochs=3):
    pairs = [(f['source_length'], length, length / f['source_length'])
             for f in features for length in f['reference_lengths']]
    return dict(source_groups=len(features), reference_pairs=len(pairs),
        article_groups=len({f['group_id'] for f in features}),
        answer_tokens_per_epoch=sum(answer_counts[f['id']] for f in features),
        planned_answer_tokens_all_epochs=epochs * sum(answer_counts[f['id']] for f in features),
        planned_updates_all_epochs=epochs * math.ceil(len(pairs) / batch_size),
        group_weighted=dict(source_length=describe([f['source_length'] for f in features]),
            reference_length=describe([f['mean_reference_length'] for f in features]),
            ratio=describe([f['mean_ratio'] for f in features])),
        pair_weighted={name: describe([p[i] for p in pairs])
                       for i, name in enumerate(('source_length', 'reference_length', 'ratio'))})


def distribution_difference(control, joint):
    return {weight: {name: dict(mean=control[weight][name]['mean'] - joint[weight][name]['mean'],
        quantiles={q: control[weight][name]['quantiles'][q] - joint[weight][name]['quantiles'][q]
                   for q in control[weight][name]['quantiles']})
        for name in control[weight]} for weight in ('group_weighted', 'pair_weighted')}


def make_config(joint_config):
    return dict(joint_config, stage='frozen_length_matched_selection_baseline',
        train_file=SUBSET, output_dir='runs/p04/formal/selection-lengthmatch-s42/adapter')


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    started = time.perf_counter()
    if (ROOT / OUTPUT / 'manifest.json').exists():
        raise FileExistsError('Frozen lengthmatch manifest already exists; do not resample')
    rows, joint_rows = load_jsonl(ROOT / TRAIN), load_jsonl(ROOT / JOINT)
    if len(rows) != 3358 or len(joint_rows) != 1679:
        raise ValueError('This frozen protocol requires 3358 training and 1679 Joint sources')
    result = build_selection(rows, joint_rows)
    chosen = result['rows']
    if len(chosen) != 1679 or sum(len(row['references']) for row in chosen) != 2171:
        raise ValueError('The frozen Joint-matched budget must be 1679 sources and 2171 references')
    joint_config = json.loads((ROOT / JOINT_CONFIG).read_text(encoding='utf-8'))
    config = make_config(joint_config)
    changed = sorted(key for key in config if config[key] != joint_config[key])
    assert changed == ['output_dir', 'stage', 'train_file']
    assert config['seed'] == 42 and config['num_epochs'] == 3 and config['batch_size'] == 16
    from prepare_p04_selection import answer_token_counts
    token_started = time.perf_counter()
    answer_counts = answer_token_counts(rows)
    token_seconds = time.perf_counter() - token_started
    features = result['features']
    for feature in features:
        feature['answer_tokens_per_epoch'] = answer_counts[feature['id']]
    populations = {
        'full_train': population_summary(features, answer_counts),
        'joint': population_summary([f for f in features if f['joint_selected']], answer_counts),
        'lengthmatch': population_summary([f for f in features if f['lengthmatch_selected']], answer_counts)}
    selected_ids = [row['id'] for row in chosen]
    overlap = sorted(set(selected_ids) & {row['id'] for row in joint_rows})
    manifest = dict(stage='offline_subset_ready_not_trained',
        created_utc=datetime.now(timezone.utc).isoformat(), selection_seed=42,
        paths=dict(train=TRAIN, joint=JOINT, subset=SUBSET,
                   group_features=OUTPUT+'/group-features.jsonl', config=CONFIG, joint_config=JOINT_CONFIG),
        normalization='jalab.data.normalize: NFKC then remove all whitespace; character counts',
        stratification=dict(keys=['n_references', 'source_length_bin', 'mean_ratio_bin'],
            quantile_population='all train source groups, equal weight',
            quantile_probabilities=[.25, .5, .75], quantile_method='numpy linear',
            edges=result['edges'], bin_side='right'),
        sampling='One random.Random(42) stream; sorted stratum keys then sorted IDs; exact Joint quota; without replacement; zero quota skipped; Joint overlap allowed',
        saved_order='original train JSONL order, complete original rows and all references retained',
        strata=result['strata'], populations=populations, selected_ids=selected_ids,
        joint_overlap=dict(count=len(overlap), fraction_of_selected=len(overlap)/len(chosen), ids=overlap),
        lengthmatch_minus_joint=distribution_difference(populations['lengthmatch'], populations['joint']),
        answer_token_count_definition='CPU Qwen tokenizer via prepare_p04_selection.answer_token_counts; add_special_tokens=False; append EOS unless already final. Exact preflight answer counts, not observed training usage.',
        distribution_definition=dict(group_weighted='One source per observation; reference length and ratio are arithmetic means over its original references',
            pair_weighted='One original reference per observation; source length repeats once per original reference; reference length and ratio use that actual reference'),
        training_plan=dict(seed=42, epochs=3, batch_size=16, gradient_accumulation_steps=1,
            dev_subset_selection=False, model_forward_calls=0, changed_config_fields=changed),
        versions=dict(python=sys.version.split()[0], numpy=np.__version__),
        cost=dict(device='cpu', tokenizer_seconds=token_seconds,
                  preparation_seconds=time.perf_counter()-started),
        limitation='Exact coarse-stratum/source/reference counts, not identical continuous length distributions or equal answer-token budgets; no DEV-guided subset choices')
    write_jsonl(ROOT / SUBSET, chosen)
    write_jsonl(ROOT / OUTPUT / 'group-features.jsonl', features)
    write_json(ROOT / CONFIG, config)
    write_json(ROOT / OUTPUT / 'manifest.json', manifest)
    print(json.dumps(dict(stage=manifest['stage'], lengthmatch=populations['lengthmatch'],
                         joint_overlap=len(overlap), cost=manifest['cost']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
