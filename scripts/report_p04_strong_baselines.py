"""Summarize real seed42 DEV outputs; no inference, GPU, or test reads."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jalab.data import load_jsonl, write_json, write_jsonl
from jalab.evaluation import evaluate_formal, paired_corpus_bootstrap

SEEDS = (42,)
GRID = ((0.65, 0.75, "l065-e075"), (0.75, 0.80, "l075-e080"),
        (0.90, 0.90, "l090-e090"))
MEASURES = ("sari", "sari_add", "sari_keep", "sari_delete", "chrf",
            "copy_rate", "length_ratio", "limit_rate")
BOOTSTRAP_SEED = 20260925


def access_key(seed, tag):
    return f"access-s{seed}-{tag}"


def run_specs(root):
    specs = [(f"{family}-s{seed}", root / f"{family}-s{seed}" / "valid.jsonl")
             for family in ("sft", "t5") for seed in SEEDS]
    specs += [(access_key(seed, tag), root / f"access-s{seed}" / f"valid-{tag}.jsonl")
              for _, _, tag in GRID for seed in SEEDS]
    return specs


def inspect_prediction(path, expected_ids):
    metadata_path = Path(str(path) + ".metadata.json")
    state = {"prediction_path": str(path), "metadata_path": str(metadata_path),
             "available_rows": 0, "expected_rows": len(expected_ids),
             "status": "pending", "reason": "prediction file missing"}
    if not path.exists():
        return state, None
    lines = [line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    state["available_rows"] = len(lines)
    if len(lines) != len(expected_ids):
        state["reason"] = "prediction row count incomplete or unexpected"
        return state, None
    if not metadata_path.exists():
        state["reason"] = "completion metadata pending"
        return state, None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    outputs = [json.loads(line) for line in lines]
    ids = [row["id"] for row in outputs]
    state["unique_ids"] = len(set(ids))
    if len(set(ids)) != len(ids) or set(ids) != expected_ids or metadata.get("n") != len(expected_ids):
        state.update(status="invalid", reason="IDs or completion metadata count differ from DEV")
        return state, None
    state.update(status="complete", reason="full DEV IDs and completion metadata present",
                 prediction_metadata=metadata)
    return state, outputs


def select_shared_access(metrics):
    candidates = [{"length_ratio": length, "edit_similarity": similarity, "tag": tag,
                   "completed_seeds": sum(access_key(seed, tag) in metrics for seed in SEEDS),
                   "mean_sari": None, "sample_sd_sari": None}
                  for length, similarity, tag in GRID]
    result = {"status": "pending", "selected_pair": None, "selected_tag": None,
              "selected_mean_sari": None, "grid": candidates,
              "completed_runs": sum(c["completed_seeds"] for c in candidates),
              "required_runs": len(SEEDS) * len(GRID),
              "rule": f"one pair maximizing corpus SARI across configured seeds {SEEDS}; exact ties use grid order"}
    if result["completed_runs"] != result["required_runs"]:
        return result
    for candidate in candidates:
        values = [metrics[access_key(seed, candidate["tag"])]["sari"] for seed in SEEDS]
        candidate.update(mean_sari=mean(values),
                         sample_sd_sari=stdev(values) if len(values) > 1 else None)
    winner = max(candidates, key=lambda candidate: candidate["mean_sari"])
    result.update(status="complete", selected_tag=winner["tag"],
                  selected_mean_sari=winner["mean_sari"],
                  selected_pair={key: winner[key] for key in ("length_ratio", "edit_similarity")})
    return result


def summarize_seeds(keys, metrics):
    available = [key for key in keys if key in metrics]
    result = {"status": "pending", "completed_seeds": len(available),
              "required_seeds": len(keys), "runs": keys, "statistics": None}
    if available and len(available) == len(keys):
        statistics = {}
        for metric in MEASURES:
            values = [metrics[key].get(metric) for key in keys]
            statistics[metric] = (None if any(value is None for value in values)
                                  else {"mean": mean(values),
                                        "sample_sd": stdev(values) if len(values) > 1 else None})
        result.update(status="complete", statistics=statistics)
    return result


def compare_to_sft(scores, selected_tag):
    comparisons = {}
    for seed in SEEDS:
        reference = f"sft-s{seed}"
        for candidate in (f"t5-s{seed}", access_key(seed, selected_tag)):
            comparisons[f"{candidate}-minus-{reference}"] = paired_corpus_bootstrap(
                scores[reference], scores[candidate], seed=BOOTSTRAP_SEED, n_resamples=2000)
    return comparisons


def format_stat(group, metric):
    stats = group.get("statistics")
    value = stats.get(metric) if stats else None
    if value is None:
        return "—"
    return (f"{value['mean']:.3f}" if value.get("sample_sd") is None else
            f"{value['mean']:.3f} ± {value['sample_sd']:.3f}")


def render_report(result):
    coverage, metrics = result["coverage"], result["metrics"]
    selection, data = result["access_selection"], result["data"]
    n_seeds = len(SEEDS)
    stat_suffix = " 均值 ± 样本 SD" if n_seeds > 1 else ""
    seed_label = ", ".join(str(seed) for seed in SEEDS)
    lines = ["# P04 强基线：开发集自动评测", "",
             f"生成时间：{result['generated_utc']}。状态：**{result['status']}**；"
             f"完整输出 {len(metrics)}/{len(coverage)} 份。", "",
             f"固定 train/dev 划分；活动训练种子：{seed_label}。历史种子输出不参与本报告的选择或统计。", "",
             "仅汇总真实保存输出；未完成项不填零分。当前校准人评独立管理，不纳入本自动报告。", "",
             "## 数据与覆盖", "",
             f"唯一源文/参考数据文件：`{data['path']}`。{data['n_source_groups']} 个源文组、"
             f"{data['n_reference_pairs']} 个参考文、{data['n_articles']} 篇文章。", "",
             "| 运行 | 已有预测行 / 应有行 | 状态 | 说明 |", "|---|---:|---|---|"]
    for key, state in coverage.items():
        lines.append(f"| {key} | {state['available_rows']} / {state['expected_rows']} | "
                     f"{state['status']} | {state['reason']} |")
    lines += ["", "## ACCESS 控制组合", "",
              "预先固定网格顺序为 (0.65,0.75)、(0.75,0.80)、(0.90,0.90)。"
              f"只有全部 {selection['required_runs']} 份开发输出完成才按活动运行的 corpus SARI 选择一个组合；"
              "精确平分取前面的组合。不读取最终评测参考文设定推理控制值。", "",
              f"| 长度比 | 编辑相似度 | 完成运行 | SARI{stat_suffix} |", "|---:|---:|---:|---:|"]
    for candidate in selection["grid"]:
        value = ("pending" if candidate["mean_sari"] is None else
                 format_stat({"statistics": {"sari": {"mean": candidate["mean_sari"],
                             "sample_sd": candidate["sample_sd_sari"]}}}, "sari"))
        lines.append(f"| {candidate['length_ratio']:.2f} | {candidate['edit_similarity']:.2f} | "
                     f"{candidate['completed_seeds']} / {n_seeds} | {value} |")
    lines += ["", (f"选中组合：`{selection['selected_pair']}`。" if selection["selected_pair"] else
                   "组合选择：pending；当前不选择部分网格。"), "", "## 完整运行的自动指标", "",
              "SARI 使用 EASSE corpus / DEL-F1、reference_width=2、fugashi 表层分词；"
              "单参考补齐只用于评分。chrF 使用原始文本字符重合。完整版本签名和分母保存在逐运行指标文件。", "",
              "| 运行 | n | SARI | ADD | KEEP | DELETE | chrF | 复制率 | 长度比 | 到达生成上限率 |", 
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, metric in metrics.items():
        values = [f"{metric[name]:.3f}" if metric.get(name) is not None else "—" for name in MEASURES]
        lines.append(f"| {key} | {metric['n']} | " + " | ".join(values) + " |")
    if not metrics:
        lines += ["", "尚无可以评分的完整运行。"]
    lines += ["", "复制率及到达上限率以 0–1 表示；缺失停止元数据不作为未截断处理，覆盖率见指标文件。", "",
              "## 活动运行汇总", "",
              f"| 方法 | 完成运行 | SARI{stat_suffix} | chrF{stat_suffix} | 复制率{stat_suffix} | 长度比{stat_suffix} |",
              "|---|---:|---:|---:|---:|---:|"]
    for family, group in result["seed_summaries"].items():
        count = group["completed_seeds"]
        count_text = "未选择" if count is None else f"{count} / {group['required_seeds']}"
        lines.append(f"| {family} | {count_text} | " + " | ".join(
            format_stat(group, metric) for metric in ("sari", "chrf", "copy_rate", "length_ratio")) + " |")
    lines += ["", ("样本 SD（ddof=1）描述训练种子变动，不与文章重抽区间合并。" if n_seeds > 1 else
                   "单次训练只报告该次分数，不估计训练随机性。"), "",
              "## 配对文章 bootstrap：仅开发诊断", "",
              "全部运行完成后，T5 与选定组合的 ACCESS 分别减去同种子 plain SFT。"
              f"按 {data['n_articles']} 篇开发文章配对重抽 2000 次，seed={BOOTSTRAP_SEED}，每次重新累加统计量计算 corpus SARI/chrF。"
              "开发集也参与 checkpoint/控制组合选择，以下区间不是独立确认性检验，也没有校正模型选择影响。", ""]
    if result["comparisons"]:
        lines += ["| 对比 | 配对源组 / 文章 | SARI 差 [95% CI] | chrF 差 [95% CI] |",
                  "|---|---:|---:|---:|"]
        for key, comparison in result["comparisons"].items():
            cells = [f"{comparison[name]['delta_b_minus_a']:.3f} "
                     f"[{comparison[name]['ci95'][0]:.3f}, {comparison[name]['ci95'][1]:.3f}]"
                     for name in ("sari", "chrf")]
            lines.append(f"| {key} | {comparison['n_pairs']} / {comparison['n_groups']} | " + " | ".join(cells) + " |")
    else:
        lines.append(f"pending：全部 {len(coverage)} 份输出齐备前不生成比较区间。")
    lines += ["", "## 来源与适用范围", "",
              "`runs/p04/formal/strong-baselines-summary.json` 记录每份预测及完成元数据路径、实际生成配置，"
              "以及可用的 training_result.json（模型来源/revision、训练配置与 checkpoint 选择）。"
              "各预测文件同目录写出 `<预测文件stem>-metrics.json` 和 `-scores.jsonl`。", "",
              "T5 与 Qwen 使用不同模型 tokenizer；同样的 token 上限不等于同样的字符/内容预算。"
              "报告保留实际生成配置和上限率，不能据相同 token 数声称预算严格匹配。"
              "评分端的日语分词定义对所有方法相同。", "",
              "本报告不包含最终 JADOS test/MATCHA 结果，不将 SARI/chrF 解释为语义正确率或人类易读性，"
              "也不从尚不存在的输出推断方法效果。", "",
              "运行 `python scripts/report_p04_strong_baselines.py` 更新报告；"
              "pending 时仍保存报告并退出 2，全部完成时退出 0。", ""]
    return "\n".join(lines)


def main():
    run_root = ROOT / "runs/p04/formal"
    source_path = ROOT / "data/processed/p04/segments/valid.jsonl"
    rows = load_jsonl(source_path)
    expected_ids = {row["id"] for row in rows}
    if len(expected_ids) != len(rows):
        raise ValueError("Duplicate source IDs in DEV")
    coverage, metrics, scores, training = {}, {}, {}, {}
    for key, path in run_specs(run_root):
        coverage[key], outputs = inspect_prediction(path, expected_ids)
        training_path = path.parent / ("model" if key.startswith("t5-") else "adapter") / "training_result.json"
        if training_path.exists() and path.parent.name not in training:
            training[path.parent.name] = {"path": str(training_path),
                "result": json.loads(training_path.read_text(encoding="utf-8"))}
        if outputs is None:
            continue
        scores[key], metrics[key] = evaluate_formal(rows, outputs, reference_width=2)
        write_json(path.with_name(path.stem + "-metrics.json"), metrics[key])
        write_jsonl(path.with_name(path.stem + "-scores.jsonl"), scores[key])
    selection = select_shared_access(metrics)
    seed_summaries = {family: summarize_seeds([f"{family}-s{seed}" for seed in SEEDS], metrics)
                      for family in ("sft", "t5")}
    seed_summaries["access-shared"] = (summarize_seeds(
        [access_key(seed, selection["selected_tag"]) for seed in SEEDS], metrics)
        if selection["selected_pair"] else {"status": "pending", "completed_seeds": None, "statistics": None})
    complete = len(metrics) == len(coverage)
    result = {"status": "complete" if complete else "pending",
              "generated_utc": datetime.now(timezone.utc).isoformat(),
              "seeds": list(SEEDS), "split_protocol": "single fixed train/dev split",
              "data": {"path": str(source_path.relative_to(ROOT)), "n_source_groups": len(rows),
                       "n_reference_pairs": sum(len(row["references"]) for row in rows),
                       "n_articles": len({row["group_id"] for row in rows}), "reference_width": 2},
              "coverage": coverage, "metrics": metrics, "training_provenance": training,
              "access_selection": selection, "seed_summaries": seed_summaries,
              "comparisons": compare_to_sft(scores, selection["selected_tag"]) if complete else {},
              "scope": "development diagnostics only; human calibration ratings are not included"}
    write_json(run_root / "strong-baselines-summary.json", result)
    report_path = ROOT / "reports/p04-strong-baselines.md"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(render_report(result), encoding="utf-8")
    print(json.dumps({"status": result["status"], "complete_runs": len(metrics),
                      "expected_runs": len(coverage), "selected_pair": selection["selected_pair"]}, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
