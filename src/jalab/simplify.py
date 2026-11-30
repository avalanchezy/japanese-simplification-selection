"""P04 candidate selection prototype; lexical checks are NOT entailment."""

import re
import time
from collections import Counter

from .data import normalize


VARIANTS = ("identity", "plain", "critical", "difficulty", "full", "no_verifier")
NUMBER_RE = re.compile(r"\d+(?:[,，]\d{3})*(?:\.\d+)?")
NEGATION_RE = re.compile(r"ません|ない|禁止|不可|未満|以外|除く|なかった|ずに")


def numbers(text):
    return Counter(m.replace(",", "") for m in NUMBER_RE.findall(normalize(text)))


def negations(text):
    return Counter(NEGATION_RE.findall(normalize(text)))


def extract_critical_spans(source):
    """Heuristic spans for development, not annotation of all critical facts."""
    normalized = normalize(source)
    return list(dict.fromkeys([*NUMBER_RE.findall(normalized), *NEGATION_RE.findall(normalized)]))


def build_prompt(row, variant="plain"):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    prompt = "次の日本語を、意味を変えずにやさしい日本語に書き換えてください。書き換えた文だけを出力してください。"
    if variant in ("critical", "full", "no_verifier"):
        spans = row.get("critical_spans", [])
        prompt += "\n数字、否定、場所、行動条件を変えないでください。"
        if spans:
            prompt += "\n必ず残す表現: " + "、".join(spans)
    if variant in ("difficulty", "full", "no_verifier"):
        difficulty = row.get("difficulty", "easy")
        prompt += f"\n目標の難しさ: {difficulty}。短い文とよく使う言葉で書いてください。"
    return prompt + "\n原文:\n" + row["source"]


def check_candidate(source, candidate, critical_spans):
    src, pred = normalize(source), normalize(candidate)
    if any(normalize(span) not in src or not normalize(span) for span in critical_spans):
        raise ValueError("Each critical span must occur in source")
    missing = [span for span in critical_spans if normalize(span) not in pred]
    reasons = []
    if not pred:
        reasons.append("empty")
    if missing:
        reasons.append("missing_critical_span")
    if numbers(source) != numbers(candidate):
        reasons.append("numbers_changed")
    if negations(source) != negations(candidate):
        reasons.append("negation_markers_changed")
    return {"passed": not reasons, "reasons": reasons, "missing_spans": missing, "check_type": "lexical_proxy"}


def select_candidate(source, candidates, critical_spans, difficulty="easy", verify=True):
    target_ratio = {"easy": 0.8, "very_easy": 0.65, "standard": 1.0}.get(difficulty, 0.8)
    scored = []
    for candidate in candidates:
        candidate = candidate.strip()
        check = check_candidate(source, candidate, critical_spans)
        ratio = len(normalize(candidate)) / max(1, len(normalize(source)))
        # Transparent length proxy; no claims of calibrated readability or safety.
        score = -abs(ratio - target_ratio)
        scored.append({"text": candidate, "check": check, "selection_score": score})
    eligible = [c for c in scored if c["text"] and (c["check"]["passed"] or not verify)]
    if not eligible:
        return {"prediction": source, "fallback": True, "accepted": False, "candidates": scored}
    winner = max(eligible, key=lambda c: c["selection_score"])
    return {"prediction": winner["text"], "fallback": False, "accepted": True, "candidates": scored}


def simplify_rows(rows, backend=None, variant="plain", seed=42, num_candidates=1):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    if num_candidates < 1:
        raise ValueError("num_candidates must be positive")
    results = []
    for index, row in enumerate(rows):
        start = time.perf_counter()
        if variant == "identity":
            decision = {"prediction": row["source"], "fallback": False, "accepted": False, "candidates": []}
        else:
            candidates = backend.generate(build_prompt(row, variant), n=num_candidates, seed=seed + index)
            if variant in ("full", "no_verifier"):
                decision = select_candidate(row["source"], candidates, row.get("critical_spans", []), row.get("difficulty", "easy"), verify=variant == "full")
            else:
                # Same candidate budget may be generated for fair compute controls;
                # baselines select the first candidate, not the best against gold.
                prediction = candidates[0].strip()
                decision = {"prediction": prediction, "fallback": False, "accepted": bool(prediction), "candidates": [{"text": c, "check": check_candidate(row["source"], c, row.get("critical_spans", []))} for c in candidates]}
        results.append({"id": row["id"], "group_id": row.get("group_id", row["id"]), "source": row["source"], "variant": variant, "seed": seed, "sample_seed": seed + index, "latency_seconds": time.perf_counter() - start, **decision})
    return results
