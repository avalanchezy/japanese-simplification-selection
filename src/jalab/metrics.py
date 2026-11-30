"""Explicit lexical proxies; absent annotations stay null rather than perfect."""

from statistics import mean

from .data import normalize
from .simplify import check_candidate, negations, numbers


def _recall(required, observed):
    return sum((required & observed).values()) / sum(required.values()) if required else None


def score_row(row, output):
    source, prediction = row["source"], output["prediction"]
    spans = row.get("critical_spans", [])
    check = check_candidate(source, prediction, spans)
    source_numbers, pred_numbers = numbers(source), numbers(prediction)
    present = normalize(prediction)
    return {
        "id": row["id"], "group_id": row.get("group_id", row["id"]),
        "critical_span_recall": sum(normalize(s) in present for s in spans) / len(spans) if spans else None,
        "critical_annotation": row.get("critical_annotation", "unspecified"),
        "number_recall": _recall(source_numbers, pred_numbers),
        "number_precision": _recall(pred_numbers, source_numbers),
        "number_exact": float(source_numbers == pred_numbers) if (source_numbers or pred_numbers) else None,
        "negation_recall": _recall(negations(source), negations(prediction)),
        "lexical_check_passed": float(check["passed"]),
        "length_ratio": len(present) / max(1, len(normalize(source))),
        "rewritten": int(bool(present) and present != normalize(source)),
        "unchanged": int(present == normalize(source)),
        "raw_exact_match": int(prediction == source),
        "empty_output": int(not present), "fallback": int(output.get("fallback", False)),
        "latency_seconds": output.get("latency_seconds"),
    }


def summarize(scores):
    if not scores:
        raise ValueError("No rows to evaluate")

    def average(key, selected=None):
        values = [r[key] for r in (scores if selected is None else selected) if r.get(key) is not None]
        return mean(values) if values else None

    metrics = ("critical_span_recall", "number_recall", "number_precision", "number_exact", "negation_recall", "lexical_check_passed", "length_ratio", "unchanged", "raw_exact_match", "empty_output", "fallback", "latency_seconds")
    result = {k: average(k) for k in metrics}
    from numpy import quantile
    lengths = [s["length_ratio"] for s in scores if s.get("length_ratio") is not None]
    quartiles = quantile(lengths, [.25, .5, .75]).tolist() if lengths else [None] * 3
    result["length_ratio_quantiles"] = dict(zip(("p25", "p50", "p75"), quartiles))
    result["raw_exact_copy_rate"] = result["raw_exact_match"]
    result.update({"n": len(scores), "rewrite_coverage": average("rewritten"), "rewritten_critical_span_recall": average("critical_span_recall", [s for s in scores if s["rewritten"]]), "metric_denominators": {k: sum(s.get(k) is not None for s in scores) for k in metrics}, "critical_annotation_counts": {kind: sum(s["critical_annotation"] == kind for s in scores) for kind in sorted({s["critical_annotation"] for s in scores})}, "interpretation": "Lexical development proxies, not semantic factuality or human readability."})
    return result


def evaluate(rows, outputs):
    ids = [r["id"] for r in rows]
    pred_ids = [r["id"] for r in outputs]
    if len(set(ids)) != len(ids) or len(set(pred_ids)) != len(pred_ids):
        raise ValueError("Duplicate ids")
    if set(ids) != set(pred_ids):
        raise ValueError("Reference and prediction ids must match exactly")
    predictions = {r["id"]: r for r in outputs}
    scores = [score_row(r, predictions[r["id"]]) for r in rows]
    return scores, summarize(scores)
