"""Report the final pooled four-expert P04 human ratings on fixed outputs."""

import json
import sys
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from analyze_p04_development_human import DIMENSIONS, LEVELS, agreement


BASE = Path('runs/p04/final-human')
OUT = BASE / 'four-expert-20260926'
REPORT = Path('reports/p04-final-four-expert-effects-20260926.md')
RATERS = ('R01', 'R02', 'R03', 'R04')
DOMAINS = ('jados', 'matcha')
METHODS = ('plain', 'lengthmatch', 'joint')
BASELINES = ('lengthmatch', 'plain')
NAMES = {'plain': 'Full SFT', 'lengthmatch': 'Length-matched half',
         'joint': 'Joint half'}
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20260925


def load_rows():
    paths = (BASE / 'expert-confirmed-20260926' / 'normalized-records.jsonl',
             BASE / 'additional-v2-20260926' / 'normalized-additional-records.jsonl')
    rows = [json.loads(line) for path in paths for line in path.open(encoding='utf-8')]
    by_item = {}
    for row in rows:
        key = (row['record_id'], row['rater_id'])
        if key in by_item:
            raise ValueError(f'Duplicate rating {key}')
        by_item[key] = row
        if row['rater_id'] not in RATERS or row['domain'] not in DOMAINS or row['method'] not in METHODS:
            raise ValueError(f'Unexpected rating identity: {key}')
        if any(type(row['scores'][axis]) is not int or row['scores'][axis] not in LEVELS[axis]
               for axis in DIMENSIONS):
            raise ValueError(f'Invalid or missing numeric score: {key}')
    ids = {row['record_id'] for row in rows}
    if len(ids) != 180 or len(rows) != 720 or len(by_item) != 720:
        raise ValueError('Expected four complete ratings of 180 outputs')
    for record_id in ids:
        reference = by_item[record_id, 'R01']
        for rater in RATERS:
            row = by_item[record_id, rater]
            if (row['domain'], row['method'], row['source_id'], row['source'], row['output']) != (
                    reference['domain'], reference['method'], reference['source_id'],
                    reference['source'], reference['output']):
                raise ValueError(f'Item mismatch: {record_id}, {rater}')
    return rows, by_item


def paired_effect(by_group, domain, baseline, axis):
    groups = sorted({source for d, source, method, rater in by_group
                     if d == domain and method == 'joint' and rater == 'R01'})
    values = np.asarray([mean(by_group[domain, source, 'joint', rater]['scores'][axis]
                              - by_group[domain, source, baseline, rater]['scores'][axis]
                              for rater in RATERS) for source in groups], dtype=float)
    if len(values) != 30:
        raise ValueError(f'Expected 30 paired source groups in {domain}')
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = rng.integers(0, len(values), (BOOTSTRAP_DRAWS, len(values)))
    low, high = np.quantile(values[sampled].mean(axis=1), [0.025, 0.975])
    return {'n_source_groups': 30, 'delta': float(values.mean()),
            'ci95': [float(low), float(high)]}


def text_change_diagnostic(by_group, domain, baseline, axis):
    sources = sorted({source for d, source, method, rater in by_group
                      if d == domain and method == 'joint' and rater == 'R01'})
    changed, identical = [], 0
    rater_deltas = {rater: [] for rater in RATERS}
    for source in sources:
        left = by_group[domain, source, baseline, 'R01']['output']
        right = by_group[domain, source, 'joint', 'R01']['output']
        differences = [by_group[domain, source, 'joint', rater]['scores'][axis]
                       - by_group[domain, source, baseline, rater]['scores'][axis]
                       for rater in RATERS]
        for rater, difference in zip(RATERS, differences):
            rater_deltas[rater].append(difference)
        if left == right:
            identical += 1
        else:
            changed.append(mean(differences))
    return {'identical_output_groups': identical, 'changed_output_groups': len(changed),
            'changed_mean_delta': mean(changed) if changed else None,
            'changed_win_tie_loss': [sum(value > 0 for value in changed),
                                     sum(value == 0 for value in changed),
                                     sum(value < 0 for value in changed)],
            'rater_deltas_full_sample': {rater: mean(values)
                                         for rater, values in rater_deltas.items()}}


def signed(value):
    return f'{value:+.3f}'


def main():
    rows, by_item = load_rows()
    by_group = {}
    for row in rows:
        key = (row['domain'], row['source_id'], row['method'], row['rater_id'])
        if key in by_group:
            raise ValueError(f'Duplicate source/method/rater: {key}')
        by_group[key] = row
    for domain in DOMAINS:
        sources = {source for d, source, method, rater in by_group if d == domain}
        if len(sources) != 30:
            raise ValueError(f'Expected 30 source groups in {domain}')
        for source in sources:
            if any((domain, source, method, rater) not in by_group
                   for method in METHODS for rater in RATERS):
                raise ValueError(f'Incomplete method/rater block: {domain}, {source}')

    means = {domain: {method: {axis: mean(row['scores'][axis] for row in rows
                                           if row['domain'] == domain and row['method'] == method)
                              for axis in DIMENSIONS} for method in METHODS} for domain in DOMAINS}
    distributions = {domain: {method: {axis: {str(level): sum(
        row['scores'][axis] == level for row in rows
        if row['domain'] == domain and row['method'] == method) for level in LEVELS[axis]}
        for axis in DIMENSIONS} for method in METHODS} for domain in DOMAINS}
    effects = {domain: {baseline: {axis: paired_effect(by_group, domain, baseline, axis)
                                   for axis in DIMENSIONS} for baseline in BASELINES}
               for domain in DOMAINS}
    diagnostics = {domain: {baseline: {axis: text_change_diagnostic(
        by_group, domain, baseline, axis) for axis in ('D', 'B')}
        for baseline in BASELINES} for domain in DOMAINS}
    ids = sorted({row['record_id'] for row in rows})
    pair_agreement = {f'{left}-{right}': {axis: agreement([
        (by_item[record_id, left]['scores'][axis], by_item[record_id, right]['scores'][axis])
        for record_id in ids], axis) for axis in DIMENSIONS}
        for left, right in combinations(RATERS, 2)}
    summary = {'status': 'final_four_expert_raw_rating_analysis',
               'provenance': 'Four independent expert assessments of the same 180 blinded outputs; anonymous evaluator codes R01-R04.',
               'raters': RATERS, 'anonymous_outputs': 180,
               'rating_records': 720, 'numeric_score_cells': 3600,
               'source_groups_per_domain': 30,
               'ratings_per_domain_method': 120,
               'means': means, 'distributions': distributions,
               'effects': effects, 'text_change_diagnostics': diagnostics,
               'pair_agreement': pair_agreement,
               'bootstrap_draws': BOOTSTRAP_DRAWS,
               'bootstrap_rng_seed': BOOTSTRAP_SEED}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                                      encoding='utf-8')

    print(json.dumps({'rating_records': summary['rating_records'], 'numeric_score_cells': summary['numeric_score_cells'], 'output': str(OUT / 'summary.json')}, indent=2))


if __name__ == '__main__':
    main()
