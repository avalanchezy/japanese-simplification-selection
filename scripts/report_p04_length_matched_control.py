"""Report one frozen length-distribution control; TRAIN and DEV only."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from jalab.data import load_jsonl, normalize, write_json, write_jsonl
from jalab.evaluation import evaluate_formal
from report_p04_strong_baselines import inspect_prediction, MEASURES
from report_p04_additional_baselines import training_budget, prediction_cost

RUNS = {
    'plain': 'sft-s42',
    'random': 'selection-random-s42',
    'joint': 'selection-joint-s42',
    'lengthmatch': 'selection-lengthmatch-s42',
}
TRAIN_FILES = {
    'plain': 'data/processed/p04/segments/train.jsonl',
    'random': 'data/processed/p04/selection/train-random-s42.jsonl',
    'joint': 'data/processed/p04/selection/train-joint.jsonl',
    'lengthmatch': 'data/processed/p04/selection/train-lengthmatch-s42.jsonl',
}


def distribution(values):
    return dict(mean=float(np.mean(values)),
                quantiles=dict(zip(('min', 'q25', 'median', 'q75', 'max'),
                                   np.quantile(values, [0, .25, .5, .75, 1]).tolist())))


def training_lengths(rows):
    source = [len(normalize(r['source'])) for r in rows]
    targets = [[len(normalize(t)) for t in r['references']] for r in rows]
    return dict(
        source_groups=len(rows), reference_pairs=sum(map(len, targets)),
        source_weighted=dict(
            source_length=distribution(source),
            mean_target_length=distribution([np.mean(t) for t in targets]),
            mean_ratio=distribution([np.mean(t) / s for t, s in zip(targets, source)])),
        pair_weighted=dict(
            source_length=distribution([s for s, refs in zip(source, targets) for _ in refs]),
            target_length=distribution([t for refs in targets for t in refs]),
            ratio=distribution([t / s for refs, s in zip(targets, source) for t in refs])))


def main():
    rows = load_jsonl(ROOT / 'data/processed/p04/segments/valid.jsonl')
    expected = {r['id']: r for r in rows}
    subset_path = ROOT / 'runs/p04/lengthmatch-selection/manifest.json'
    if not subset_path.exists():
        raise FileNotFoundError(subset_path)
    manifest = json.loads(subset_path.read_text(encoding='utf-8'))
    result = dict(
        stage='length_distribution_matched_random_control',
        generated_utc=datetime.now(timezone.utc).isoformat(),
        training_seed=42, split_protocol='existing_single_fixed_train_valid_test',
        selection_plan='docs/p04-length-matched-control-plan.md',
        selection_manifest=str(subset_path.relative_to(ROOT)),
        data=dict(source_groups=len(rows), references=sum(len(r['references']) for r in rows),
                  articles=len({r['group_id'] for r in rows})),
        metrics={}, training={}, training_lengths={}, prediction_cost={}, coverage={})
    all_scores = {}
    actual_train_ids = {}
    for name, run_name in RUNS.items():
        directory = ROOT / 'runs/p04/formal' / run_name
        state, predictions = inspect_prediction(directory / 'valid.jsonl', set(expected))
        if state['status'] != 'complete':
            raise RuntimeError(f'{name}: {state["reason"]}; complete DEV inference first')
        for row in predictions:
            source = expected[row['id']]
            if row['source'] != source['source'] or row['group_id'] != source['group_id']:
                raise ValueError(f'Prediction source/group mismatch: {name}/{row["id"]}')
        training = json.loads((directory / 'adapter/training_result.json').read_text(encoding='utf-8'))
        config = training['config']
        if config['seed'] != 42 or config['num_epochs'] != 3:
            raise ValueError('Expected one seed42, three-epoch training run')
        if (ROOT / config['train_file']).resolve() != (ROOT / TRAIN_FILES[name]).resolve():
            raise ValueError(f'Run used a different training subset: {name}')
        train_rows = load_jsonl(ROOT / config['train_file'])
        actual_train_ids[name] = [r['id'] for r in train_rows]
        if name == 'lengthmatch' and actual_train_ids[name] != manifest['selected_ids']:
            raise ValueError('Lengthmatch training IDs differ from frozen selection')
        pairs = sum(len(r['references']) for r in train_rows)
        if (training['train_data']['source_rows'] != len(train_rows)
                or training['train_data']['examples'] != pairs
                or training['train_seen_examples'] != 3 * pairs):
            raise ValueError(f'Training reference coverage mismatch: {name}')
        prediction_config = json.loads((directory / 'valid.jsonl.config.json').read_text(encoding='utf-8'))
        if (ROOT / prediction_config['adapter']).resolve() != (ROOT / training['best_adapter_path']).resolve():
            raise ValueError(f'Prediction did not use selected checkpoint: {name}')
        loaded_adapter = state['prediction_metadata']['backend']['adapter_path']
        if (ROOT / loaded_adapter).resolve() != (ROOT / training['best_adapter_path']).resolve():
            raise ValueError(f'Actual loaded adapter differs from selected checkpoint: {name}')
        scores, metrics = evaluate_formal(rows, predictions, reference_width=2)
        all_scores[name] = scores
        result['metrics'][name] = metrics
        result['training'][name] = training_budget(training)
        result['training_lengths'][name] = training_lengths(train_rows)
        result['prediction_cost'][name] = prediction_cost(predictions, state['prediction_metadata'])
        result['coverage'][name] = state
    result['contrasts'] = {}
    for first, second in [('joint', 'lengthmatch'), ('lengthmatch', 'random'), ('joint', 'random')]:
        result['contrasts'][f'{first}_minus_{second}'] = {
            metric: result['metrics'][first][metric] - result['metrics'][second][metric]
            for metric in MEASURES if result['metrics'][first].get(metric) is not None
            and result['metrics'][second].get(metric) is not None}
    joint_ids = set(actual_train_ids['joint'])
    matched_ids = set(actual_train_ids['lengthmatch'])
    result['joint_overlap'] = dict(source_groups=len(joint_ids & matched_ids),
                                   fraction_of_1679=len(joint_ids & matched_ids) / 1679)
    result['interpretation'] = (
        'One exploratory DEV control fixed after observing existing Joint results. '
        'Coarse train strata match reference count, source length and group-average target ratio; '
        'continuous distributions, topics, token budgets and semantic quality are not equalized. '
        'No new training seeds, folds, significance tests, final test/MATCHA or human scores.')
    result['status'] = 'complete'
    root = ROOT / 'runs/p04/lengthmatch-selection/evaluation'
    root.mkdir(parents=True, exist_ok=True)
    for name, scores in all_scores.items():
        write_jsonl(root / f'{name}-scores.jsonl', scores)
    write_json(root / 'summary.json', result)
    contrast = result['contrasts']['joint_minus_lengthmatch']
    lines = ['# P04：训练长度分布匹配的随机筛选对照', '',
             f"生成时间：{result['generated_utc']}。四份DEV输出均完整：401源、542参考、119文章。",
             '只新增一次seed42训练，沿用原固定划分。抽样规则在本次训练前固定；这是看过既有Joint结果后提出的开发诊断。', '',
             f"新控制SARI为{result['metrics']['lengthmatch']['sari']:.4f}。Joint相对原Random的差为"
             f"{result['contrasts']['joint_minus_random']['sari']:.4f}，相对新控制为{contrast['sari']:.4f}。"
             f"后者DELETE分量差为{contrast['sari_delete']:+.4f}、ADD为{contrast['sari_add']:+.4f}、KEEP为{contrast['sari_keep']:+.4f}；"
             f"chrF差为{contrast['chrf']:+.4f}、输出长度比差为{contrast['length_ratio']:+.4f}。"
             '这是自动指标的分解，不能把DELETE得分提高直接解释为合理删除或事实保持。', '',
             '## 训练分布与实际计算量', '',
             '字符长使用NFKC去空白。源组权重与参考对权重分别列出；所有参考均完整保留。', '',
             '| 方法 | 源/参考 | 源均长（源权重） | 目标/源（源权重） | 目标/源（对权重） | 累计答案tokens | 更新 | 最佳epoch |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in RUNS:
        stat, budget = result['training_lengths'][name], result['training'][name]
        lines.append(f"| {name} | {stat['source_groups']}/{stat['reference_pairs']} | "
                     f"{stat['source_weighted']['source_length']['mean']:.3f} | "
                     f"{stat['source_weighted']['mean_ratio']['mean']:.6f} | "
                     f"{stat['pair_weighted']['ratio']['mean']:.6f} | "
                     f"{budget['train_answer_tokens']} | {budget['optimizer_steps']} | {budget['best_epoch']} |")
    lines += ['', f"匹配控制与Joint交集：{result['joint_overlap']['source_groups']}/1679。抽样允许重合，未为增加差异而排除Joint。",
              '各层配额、分位边界及入选ID见`runs/p04/lengthmatch-selection/manifest.json`；连续分布的完整分位数与实际训练/推理时间见本报告对应summary。匹配分层数量不等于连续分布完全相同，也不等于token计算预算相同。', '',
              '## 开发自动指标', '',
              '| 方法 | SARI | ADD | KEEP | DELETE | chrF | 长度比 | 复制率 | 上限率 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    metrics_to_show = ('sari', 'sari_add', 'sari_keep', 'sari_delete', 'chrf', 'length_ratio', 'copy_rate', 'limit_rate')
    for name, metrics in result['metrics'].items():
        lines.append('| ' + name + ' | ' + ' | '.join(f'{metrics[k]:.4f}' for k in metrics_to_show) + ' |')
    lines += ['', '| 对比（前者减后者） | SARI差 | chrF差 | 长度比差 |', '|---|---:|---:|---:|']
    for name, contrast in result['contrasts'].items():
        lines.append(f"| {name} | {contrast['sari']:.4f} | {contrast['chrf']:.4f} | {contrast['length_ratio']:.4f} |")
    lines += ['', '## 解释范围', '',
              '主比较是Joint与这个固定的粗匹配随机控制。这次匹配后的SARI差距小于原Random对照，但没有消失；不能将差距缩小的比例直接当作长度因素解释的因果比例。连续长度分布与内容组成仍有差异，且只有一个训练运行。这里没有新显著性检验或训练重复，不能宣称纯质量排序的因果效果。',
              'SARI/chrF及长度均不替代事实保持、内容充分性或人类易读性。新的72项盲评包与原36份校准评分保持原用途，本轮没有回收或生成评分。最终test/MATCHA仍未推理或评分。', '',
              '复现：先执行`prepare_p04_length_matched_selection.py`生成冻结子集，使用新配置训练，重载最低DEV NLL的checkpoint生成全部DEV，再执行本脚本。计划见`docs/p04-length-matched-control-plan.md`，完整结果见`runs/p04/lengthmatch-selection/evaluation/summary.json`。', '']
    (ROOT / 'reports/p04-length-matched-control.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({name: {k: values[k] for k in metrics_to_show}
                      for name, values in result['metrics'].items()}, indent=2))


if __name__ == '__main__':
    main()
