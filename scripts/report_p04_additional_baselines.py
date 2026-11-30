"""User-directed seed42 fixed-split report; pending exits 2, complete exits 0."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_p04_strong_baselines import (
    BOOTSTRAP_SEED, MEASURES, inspect_prediction,
)
from jalab.data import load_jsonl, write_json, write_jsonl
from jalab.evaluation import evaluate_formal, paired_corpus_bootstrap

LENGTH_GRID = ((0.65, "l065"), (0.75, "l075"), (0.90, "l090"))
SELECTION_METHODS = ("random", "cos", "bleu", "joint")
SEEDS = (42,)


def length_key(seed, tag):
    return f"length-s{seed}-{tag}"


def run_specs(root):
    specs = [(name, root / name / "valid.jsonl") for name in ("base", "fewshot")]
    specs += [(f"sft-s{seed}", root / f"sft-s{seed}" / "valid.jsonl") for seed in SEEDS]
    specs += [(length_key(seed, tag), root / f"length-s{seed}" / f"valid-{tag}.jsonl")
              for _, tag in LENGTH_GRID for seed in SEEDS]
    specs += [(f"selection-{method}-s{seed}", root / f"selection-{method}-s{seed}" / "valid.jsonl")
              for method in SELECTION_METHODS for seed in SEEDS]
    return specs


def select_shared_length(metrics):
    candidates = [{"length_ratio": length, "tag": tag,
                   "completed_seeds": sum(length_key(seed, tag) in metrics for seed in SEEDS),
                   "mean_sari": None}
                  for length, tag in LENGTH_GRID]
    selection = dict(status="pending", selected_length=None, selected_tag=None,
        selected_mean_sari=None, grid=candidates, required_runs=3,
        completed_runs=sum(item["completed_seeds"] for item in candidates),
        rule="user-directed seed42 only; maximize DEV corpus SARI across three controls; exact ties use grid order")
    if selection["completed_runs"] != 3:
        return selection
    for candidate in candidates:
        candidate["mean_sari"] = metrics[length_key(42, candidate["tag"])]["sari"]
    winner = max(candidates, key=lambda item: item["mean_sari"])
    selection.update(status="complete", selected_length=winner["length_ratio"],
                     selected_tag=winner["tag"], selected_mean_sari=winner["mean_sari"])
    return selection


def compare_matched_seeds(scores, selected_tag):
    comparisons = {}
    for seed in SEEDS:
        pairs = [(f"sft-s{seed}", length_key(seed, selected_tag))]
        pairs += [(f"selection-random-s{seed}", f"selection-{method}-s{seed}")
                  for method in ("cos", "bleu", "joint")]
        for reference, candidate in pairs:
            comparisons[f"{candidate}-minus-{reference}"] = paired_corpus_bootstrap(
                scores[reference], scores[candidate], seed=BOOTSTRAP_SEED, n_resamples=2000)
    return comparisons


def summarize_seed42(key, metrics):
    available = key in metrics
    return dict(status="complete" if available else "pending", completed_seeds=int(available),
        required_seeds=1, runs=[key], statistics=(
            {name: {"mean": metrics[key][name]} if metrics[key].get(name) is not None else None
             for name in MEASURES} if available else None))


def format_point(group, metric):
    statistics = group.get("statistics")
    if statistics is None:
        return "pending"
    value = statistics.get(metric)
    return "—" if value is None else f"{value['mean']:.3f}"


def training_budget(result):
    data = result.get("train_data", {})
    return dict(source_rows=data.get("source_rows"), retained_source_rows=data.get("retained_sources"),
        reference_pairs_per_epoch=data.get("examples"), train_seen_examples=result.get("train_seen_examples"),
        train_answer_tokens=result.get("train_answer_tokens"), optimizer_steps=result.get("optimizer_steps"),
        num_epochs=result.get("config", {}).get("num_epochs"), best_epoch=result.get("best_epoch"),
        training_seconds=result.get("training_seconds"))


def prediction_cost(outputs, metadata):
    inputs = [row.get("prompt_tokens", row.get("input_tokens")) for row in outputs]
    generated = [row.get("new_tokens") for row in outputs]
    return dict(input_tokens=sum(inputs) if all(value is not None for value in inputs) else None,
        output_tokens=sum(generated) if all(value is not None for value in generated) else None,
        this_process_seconds=metadata.get("this_process_seconds", metadata.get("elapsed_seconds")),
        resumed_offset=metadata.get("resumed_offset"),
        timing_scope="saved metadata's invocation only; a resumed invocation is not total runtime")


def _cell(value):
    return "—" if value is None else str(value)


def render_report(result):
    data, metrics, selection = result["data"], result["metrics"], result["length_selection"]
    lines = ["# P04 追加基线：开发集自动评测", "",
        f"生成时间：{result['generated_utc']}。状态：**{result['status']}**；完整预测 "
        f"{result['completed_runs']}/{result['expected_runs']} 份。", "",
        "遵照用户指示，后续仅使用 seed42 与既有固定 train/valid 划分（user-directed single-seed），不新增种子或 folds。"
        "10 份包括固定 few-shot 1 份、长度控制 3 份、数据筛选 4 份、plain SFT 1 份及原始模型 1 份。"
        "缺失运行显示 pending，不填零分；已有其他 seed 产物保留为历史，不参与本报告选择或汇总。", "",
        "## 开发数据和覆盖", "",
        f"唯一源文/参考文件：`{data['path']}`。{data['n_source_groups']} 个源组、"
        f"{data['n_reference_pairs']} 个参考、{data['n_articles']} 篇文章。", "",
        "| 运行 | 预测行 / 应有行 | 状态 | 说明 |", "|---|---:|---|---|"]
    for key, state in result["coverage"].items():
        lines.append(f"| {key} | {state['available_rows']} / {state['expected_rows']} | "
                     f"{state['status']} | {state['reason']} |")
    lines += ["", "## 仅长度控制：seed42 开发选择", "",
        "预先固定顺序为 0.65、0.75、0.90；只有 seed42 的全部 3 份完整输出齐备后，才按 corpus SARI "
        "选一个长度，精确并列取更早值。其他 seed 不参与选择。", "",
        "| 长度 | 完成输出 | SARI（seed42） |", "|---:|---:|---:|"]
    for candidate in selection["grid"]:
        score = ("pending" if candidate["mean_sari"] is None else
                 f"{candidate['mean_sari']:.3f}")
        lines.append(f"| {candidate['length_ratio']:.2f} | {candidate['completed_seeds']} / 1 | {score} |")
    lines += ["", (f"选中长度：{selection['selected_length']:.2f}。" if selection["selected_length"] is not None
                   else "选中长度：pending。"), "", "## 完整运行的自动指标", "",
        "所有方法使用同一 EASSE corpus / DEL-F1 SARI、reference_width=2、fugashi 表层分词，以及原文字符 chrF。"
        "单参考补齐只用于评分。完整指标、版本签名和分母保存到 summary 及 additional-metrics/。", "",
        "| 运行 | n | SARI | ADD | KEEP | DELETE | chrF | 复制率 | 长度比 | 上限率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, metric in metrics.items():
        values = ["—" if metric.get(name) is None else f"{metric[name]:.3f}" for name in MEASURES]
        lines.append(f"| {key} | {metric['n']} | " + " | ".join(values) + " |")
    lines += ["", "复制率与上限率为 0–1；缺失停止元数据保留未知，覆盖率见完整指标。", "",
        "## 固定 seed42 结果", "",
        "每项只含一个训练运行；JSON 中 mean 等于该运行的指标，不计算种子间标准差。", "",
        "| 方法 | 完成运行 | SARI | chrF | 复制率 | 长度比 |",
        "|---|---:|---:|---:|---:|---:|"]
    for family, group in result["seed_summaries"].items():
        count = group["completed_seeds"]
        count_text = "未选择" if count is None else f"{count} / 1"
        lines.append(f"| {family} | {count_text} | " + " | ".join(
            format_point(group, metric) for metric in ("sari", "chrf", "copy_rate", "length_ratio")) + " |")
    lines += ["", "## 实际训练量", "",
        "筛选组的源组预算均为 1,679，但多参考数、答案 token 数与更新次数可能不同，不能称为相同计算预算。"
        "下表读取实际 training_result；参考池为每 epoch 保留对数，累计参考对/token/更新为整个训练运行。"
        "每个 length 模型虽然生成三个控制值，只计一次训练。缺失训练记录保持未知。", "",
        "| 模型 | 源组 | 保留参考池 | 累计参考对 | 累计答案 tokens | 更新次数 | epoch数 | 最佳epoch | 训练秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, budget in result["training_budgets"].items():
        values = [_cell(budget.get(name)) for name in ("source_rows", "reference_pairs_per_epoch",
            "train_seen_examples", "train_answer_tokens", "optimizer_steps", "num_epochs", "best_epoch")]
        seconds = budget.get("training_seconds")
        lines.append(f"| {key} | " + " | ".join(values) + " | " + ("—" if seconds is None else f"{seconds:.2f}") + " |")
    lines += ["", "## 提示与生成计算量", "",
        "输入/输出 token 总数由完整预测逐条相加；耗时是保存元数据中该次进程的用时，续跑时不是整个运行总时长。"
        "固定 few-shot 的示例增加实际输入计算量；不把它与 base 的提示预算视为相同。", "",
        "| 运行 | 输入 tokens | 输出 tokens | 记录进程秒数 | 续跑起点 |", "|---|---:|---:|---:|---:|"]
    for key, cost in result["prediction_costs"].items():
        seconds = cost["this_process_seconds"]
        lines.append(f"| {key} | {_cell(cost['input_tokens'])} | {_cell(cost['output_tokens'])} | "
                     f"{'—' if seconds is None else format(seconds, '.2f')} | {_cell(cost['resumed_offset'])} |")
    lines += ["", "## seed42 配对文章 bootstrap：开发诊断", "",
        "全部 10 份预测齐备后，COS-only、BLEU-only、Joint 各自与 seed42 Random 比较；"
        "选定长度的模型与 seed42 plain SFT 比较，共 4 个比较。"
        f"每个比较按 {data['n_articles']} 篇文章配对重抽 2,000 次，seed={BOOTSTRAP_SEED}，"
        "只对既有预测重新累加统计量计算 corpus SARI/chrF，不训练模型、不做 folds，也不是独立训练重复。"
        "开发集参与 checkpoint/长度选择，因此区间仅为开发诊断，不是独立确认性检验。", ""]
    if result["comparisons"]:
        lines += ["| 对比 | 源组 / 文章 | SARI 差 [95% CI] | chrF 差 [95% CI] |", "|---|---:|---:|---:|"]
        for key, comparison in result["comparisons"].items():
            cells = [f"{comparison[name]['delta_b_minus_a']:.3f} "
                     f"[{comparison[name]['ci95'][0]:.3f}, {comparison[name]['ci95'][1]:.3f}]"
                     for name in ("sari", "chrf")]
            lines.append(f"| {key} | {comparison['n_pairs']} / {comparison['n_groups']} | " + " | ".join(cells) + " |")
    else:
        lines.append("pending：全部预测齐备前不生成 bootstrap 比较。")
    lines += ["", "## 来源与适用范围", "",
        "`runs/p04/formal/additional-baselines-summary.json` 保存覆盖状态、实际预测配置、训练结果来源、"
        "计算量、评分签名与开发选择；新逐样本统计在 `runs/p04/formal/additional-metrics/`。"
        "本报告不读取最终 JADOS test、MATCHA 或人评文件，不把词面自动指标解释为语义正确率。"
        "这些是已有基线的适配，不是新方法贡献或正式泛化结论。", "",
        "运行 `python scripts/report_p04_additional_baselines.py` 更新报告。pending 时保存报告并退出 2；"
        "全部完成时退出 0，供队列判断完成。", ""]
    return "\n".join(lines)


def main():
    run_root = ROOT / "runs/p04/formal"
    source_path = ROOT / "data/processed/p04/segments/valid.jsonl"
    rows = load_jsonl(source_path)
    expected_ids = {row["id"] for row in rows}
    if len(expected_ids) != len(rows):
        raise ValueError("Duplicate source IDs in DEV")
    coverage, metrics, scores, training, budgets, costs = {}, {}, {}, {}, {}, {}
    for key, path in run_specs(run_root):
        coverage[key], outputs = inspect_prediction(path, expected_ids)
        if key not in ("base", "fewshot") and path.parent.name not in budgets:
            training_path = path.parent / "adapter/training_result.json"
            if training_path.exists():
                result = json.loads(training_path.read_text(encoding="utf-8"))
                training[path.parent.name] = {"path": str(training_path), "result": result}
                budgets[path.parent.name] = training_budget(result)
            else:
                budgets[path.parent.name] = training_budget({})
        if outputs is None:
            continue
        scores[key], metrics[key] = evaluate_formal(rows, outputs, reference_width=2)
        costs[key] = prediction_cost(outputs, coverage[key]["prediction_metadata"])
        write_json(run_root / "additional-metrics" / f"{key}-metrics.json", metrics[key])
        write_jsonl(run_root / "additional-metrics" / f"{key}-scores.jsonl", scores[key])
    selection = select_shared_length(metrics)
    families = ("sft", *(f"selection-{method}" for method in SELECTION_METHODS))
    seed_summaries = {family: summarize_seed42(f"{family}-s42", metrics)
                      for family in families}
    seed_summaries["length-shared"] = (summarize_seed42(
        length_key(42, selection["selected_tag"]), metrics)
        if selection["selected_length"] is not None else
        {"status": "pending", "completed_seeds": None, "required_seeds": 1, "statistics": None})
    complete = len(metrics) == len(coverage)
    result = dict(status="complete" if complete else "pending",
        protocol="user-directed-single-seed-fixed-split", training_seeds=list(SEEDS),
        generated_utc=datetime.now(timezone.utc).isoformat(), expected_runs=len(coverage),
        completed_runs=len(metrics), data={"path": str(source_path.relative_to(ROOT)),
            "n_source_groups": len(rows), "n_reference_pairs": sum(len(row["references"]) for row in rows),
            "n_articles": len({row["group_id"] for row in rows}), "reference_width": 2},
        coverage=coverage, metrics=metrics, training_provenance=training, training_budgets=budgets,
        prediction_costs=costs, length_selection=selection, seed_summaries=seed_summaries,
        comparisons=compare_matched_seeds(scores, selection["selected_tag"]) if complete else {},
        scope="seed42 fixed-split development diagnostics only; no final-test, MATCHA, human-rating inputs or additional training repeats")
    write_json(run_root / "additional-baselines-summary.json", result)
    report_path = ROOT / "reports/p04-additional-baselines.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(result), encoding="utf-8")
    print(json.dumps({"status": result["status"], "complete_runs": len(metrics),
                      "expected_runs": len(coverage), "selected_length": selection["selected_length"]}, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
