"""Score the frozen seed42 P04 predictions on JADOS test and MATCHA Align."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from jalab.data import load_jsonl, write_json, write_jsonl
from jalab.evaluation import evaluate_formal, paired_corpus_bootstrap


NEURAL_METHODS = {
    'plain': 'sft-s42',
    'joint': 'selection-joint-s42',
    'lengthmatch': 'selection-lengthmatch-s42',
    'random': 'selection-random-s42',
}
METHODS = ('identity', 'polite', *NEURAL_METHODS)
DATASETS = {
    'jados': ('data/processed/p04/segments/test.jsonl', 2, 'article'),
    'matcha': ('data/processed/p04/matcha/test.jsonl', 1, 'exact normalized source'),
}
PREDICTION_ROOT = ROOT / 'runs/p04/final'
EVALUATION_ROOT = PREDICTION_ROOT / 'evaluation'
BOOTSTRAP_SEED = 20260925
N_RESAMPLES = 2000


def completed_predictions(dataset, method, rows):
    path = PREDICTION_ROOT / dataset / f'{method}.jsonl'
    metadata_path = Path(str(path) + '.metadata.json')
    if not path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f'Complete prediction and metadata required: {path}')
    outputs = load_jsonl(path)
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if len(outputs) != len(rows) or metadata.get('n') != len(rows):
        raise ValueError(f'Incomplete prediction: {path}')
    expected = {row['id']: row for row in rows}
    actual = {row['id']: row for row in outputs}
    if len(expected) != len(rows) or len(actual) != len(outputs) or expected.keys() != actual.keys():
        raise ValueError(f'Prediction IDs differ from frozen input: {path}')
    for row in rows:
        output = actual[row['id']]
        if (output['source'], output['group_id']) != (row['source'], row['group_id']):
            raise ValueError(f'Prediction source/group mismatch: {path}, {row["id"]}')
        if method in NEURAL_METHODS and output.get('finish_reason') is None:
            raise ValueError(f'Neural prediction missing finish_reason: {path}, {row["id"]}')
    config = metadata['config']
    expected_variant = method if method in ('identity', 'polite') else 'plain'
    if config.get('seed') != 42 or config.get('variant') != expected_variant:
        raise ValueError(f'Prediction config differs from frozen method: {path}')
    if method in NEURAL_METHODS:
        expected_adapter = (ROOT / 'runs/p04/formal' / NEURAL_METHODS[method] / 'adapter/epoch-1').resolve()
        if Path(config.get('adapter', '')).resolve() != expected_adapter:
            raise ValueError(f'Prediction adapter differs from frozen method: {path}')
    elif config.get('adapter') is not None:
        raise ValueError(f'Rule baseline unexpectedly names an adapter: {path}')
    return outputs, metadata


def score_dataset(rows, outputs_by_method, reference_width, n_resamples=N_RESAMPLES):
    scores, metrics = {}, {}
    for method in METHODS:
        scores[method], metrics[method] = evaluate_formal(
            rows, outputs_by_method[method], reference_width=reference_width)
    comparisons = {
        f'joint_minus_{baseline}': paired_corpus_bootstrap(
            scores[baseline], scores['joint'], seed=BOOTSTRAP_SEED,
            n_resamples=n_resamples)
        for baseline in ('plain', 'lengthmatch', 'random')
    }
    return scores, metrics, comparisons


def render_report(summary):
    lines = [
        '# P04 frozen seed42: JADOS test and MATCHA Align', '',
        f"Generated UTC: {summary['generated_utc']}. One fixed training seed (42), one existing split; no training repeats or folds.",
        'Identity and Copy+politeness are fixed zero-model controls. The four neural methods use the same Qwen2.5-1.5B base, greedy decoding and 256-token limit.',
        'SARI is EASSE corpus / DEL-F1 with Japanese surface tokens; chrF is corpus character overlap.',
        'Neither automatic score measures semantic correctness or human readability. Final human ratings are separate.',
    ]
    for dataset, result in summary['datasets'].items():
        lines += [
            '', f"## {dataset.upper()}", '',
            f"{result['n_rows']} aligned segments, {result['n_groups']} {result['group_unit']} groups, "
            f"{result['n_references']} source-reference pairs. Reference width {result['reference_width']}.", '',
            '| Method | SARI | ADD | KEEP | DELETE | chrF | length ratio | copy rate | empty rate | limit rate |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for method, metric in result['metrics'].items():
            limit = '—' if method in ('identity', 'polite') else f"{metric['limit_rate']:.3%}"
            lines.append(
                f"| {method} | {metric['sari']:.3f} | {metric['sari_add']:.3f} | "
                f"{metric['sari_keep']:.3f} | {metric['sari_delete']:.3f} | "
                f"{metric['chrf']:.3f} | {metric['length_ratio']:.3f} | "
                f"{metric['copy_rate']:.3%} | {metric['empty_output']:.3%} | {limit} |")
        lines += ['', 'Copy and rewrite rates use all aligned segments; raw exact copy compares the stored prediction with the source before normalization. Length-ratio quartiles include empty outputs.', '',
                  '| Method | Raw exact copy | Nonempty rewrite | Fallback | Length ratio p25 / p50 / p75 |',
                  '|---|---:|---:|---:|---:|']
        for method, metric in result['metrics'].items():
            q = metric['length_ratio_quantiles']
            lines.append(f"| {method} | {metric['raw_exact_copy_rate']:.3%} | "
                         f"{metric['rewrite_coverage']:.3%} | {metric['fallback']:.3%} | "
                         f"{q['p25']:.3f} / {q['p50']:.3f} / {q['p75']:.3f} |")
        lines += [
            '',
            f"Paired {result['group_unit']}-group percentile bootstrap: {N_RESAMPLES} resamples, seed {BOOTSTRAP_SEED}; "
            'each cell is Joint minus the named baseline, with 95% interval.', '',
            '| Baseline | ΔSARI [95% CI] | ΔchrF [95% CI] |',
            '|---|---:|---:|',
        ]
        for baseline in ('plain', 'lengthmatch', 'random'):
            comparison = result['comparisons'][f'joint_minus_{baseline}']
            sari, chrf = comparison['sari'], comparison['chrf']
            lines.append(
                f"| {baseline} | {sari['delta_b_minus_a']:+.3f} "
                f"[{sari['ci95'][0]:+.3f}, {sari['ci95'][1]:+.3f}] | "
                f"{chrf['delta_b_minus_a']:+.3f} "
                f"[{chrf['ci95'][0]:+.3f}, {chrf['ci95'][1]:+.3f}] |")
        if dataset == 'matcha':
            lines += ['', 'MATCHA lacks article IDs. Identical normalized sources are grouped, so the interval may understate article-level dependence.']
    lines += ['', 'Per-row scores, metric signatures, prediction metadata and complete comparison results are in `runs/p04/final/evaluation/`.', '']
    return '\n'.join(lines)


def main():
    # Read and check both complete domains before writing any score artifacts.
    prepared = {}
    for dataset, (source_path, reference_width, group_unit) in DATASETS.items():
        rows = load_jsonl(ROOT / source_path)
        outputs, metadata = {}, {}
        for method in METHODS:
            outputs[method], metadata[method] = completed_predictions(dataset, method, rows)
        prepared[dataset] = (source_path, reference_width, group_unit, rows, outputs, metadata)

    summary = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'training_seed': 42,
        'split_protocol': 'single_fixed_train_valid_test',
        'bootstrap_seed': BOOTSTRAP_SEED,
        'bootstrap_resamples': N_RESAMPLES,
        'datasets': {},
    }
    for dataset, (source_path, reference_width, group_unit, rows, outputs, metadata) in prepared.items():
        scores, metrics, comparisons = score_dataset(rows, outputs, reference_width)
        out = EVALUATION_ROOT / dataset
        for method in METHODS:
            write_jsonl(out / f'{method}-scores.jsonl', scores[method])
            write_json(out / f'{method}-metrics.json', metrics[method])
        result = {
            'source_path': source_path,
            'n_rows': len(rows),
            'n_groups': len({row['group_id'] for row in rows}),
            'group_unit': group_unit,
            'n_references': sum(len(row['references']) for row in rows),
            'reference_width': reference_width,
            'metrics': metrics,
            'comparisons': comparisons,
            'prediction_metadata': metadata,
        }
        write_json(out / 'summary.json', result)
        summary['datasets'][dataset] = result
    write_json(EVALUATION_ROOT / 'summary.json', summary)
    report = ROOT / 'reports/p04-final-empirical.md'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_report(summary), encoding='utf-8')
    print(json.dumps({dataset: {
        method: result['metrics'][method]['sari'] for method in METHODS}
        for dataset, result in summary['datasets'].items()}, indent=2))


if __name__ == '__main__':
    main()
