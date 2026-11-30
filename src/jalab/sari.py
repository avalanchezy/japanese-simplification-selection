# SPDX-License-Identifier: GPL-3.0-only
"""Japanese SARI with EASSE corpus counts and explicit deletion F1/precision.

Adapted from the EASSE contributors' sari.py (GPL-3.0):
https://github.com/feralvam/easse/blob/6a4352ec299ed03fda8ee45445ca43d9c7673e89/easse/sari.py
License: https://github.com/feralvam/easse/blob/6a4352ec299ed03fda8ee45445ca43d9c7673e89/LICENSE
See LICENSES/EASSE-GPL-3.0.txt when redistributing this adapted implementation.
Modified 2026-09-25: Japanese surface tokenization, per-row additive statistics,
explicit single-reference padding, and no EASSE English NLP dependencies.

Equivalent to tokenizer='none', lowercase=False, legacy=False,
use_paper_version=False after the Japanese preprocessing below. This module
is not the Hugging Face sentence-average SARI variant or D-SARI.
"""
from collections import Counter
from functools import lru_cache
import unicodedata


EASSE_REVISION = "6a4352ec299ed03fda8ee45445ca43d9c7673e89"
OPERATIONS = ("add", "keep", "delete")
COUNTS = ("correct", "predicted", "reference")


@lru_cache(maxsize=1)
def _tagger():
    from fugashi import Tagger
    import unidic_lite

    return Tagger(f'-d "{unidic_lite.DICDIR}"')


def tokenize_ja(text: str) -> list[str]:
    """NFKC, collapsed whitespace, surface forms; keep case and punctuation."""
    text = " ".join(unicodedata.normalize("NFKC", text).split())
    return [word.surface for word in _tagger()(text)]


def _ngrams(tokens, order):
    return Counter(tuple(tokens[i:i + order]) for i in range(len(tokens) - order + 1))


def sari_sentence_statistics(source, prediction, references, *, reference_width=None):
    """Return JSON-serializable additive counts, not a sentence-level score.

    Shape: stats[add|keep|delete][correct|predicted|reference][n - 1], n=1..4.
    ADD counts are binary n-gram types. KEEP/DELETE counts are reference-weighted
    occurrences. Use one common reference_width throughout a scored corpus:
    JADOS=2 (repeat a sole reference), MATCHA=1. None preserves the actual width.
    Missing references must not be padded with empty strings.
    """
    references = list(references)
    if not references:
        raise ValueError("At least one reference is required")
    width = len(references) if reference_width is None else reference_width
    if width < len(references) or (width != len(references) and len(references) != 1):
        raise ValueError("reference_width must retain all references; only a sole reference can be repeated")
    if len(references) == 1:
        references *= width

    source_tokens, prediction_tokens = tokenize_ja(source), tokenize_ja(prediction)
    reference_tokens = [tokenize_ja(ref) for ref in references]
    result = {op: {count: [] for count in COUNTS} for op in OPERATIONS}
    for n in range(1, 5):
        original, predicted = _ngrams(source_tokens, n), _ngrams(prediction_tokens, n)
        reference = Counter()
        for tokens in reference_tokens:
            reference.update(_ngrams(tokens, n))

        added = set(predicted) - set(original)
        expected_additions = set(reference) - set(original)
        values = {"add": (len(added & set(reference)), len(added), len(expected_additions))}

        original_weighted = Counter({gram: count * width for gram, count in original.items()})
        predicted_weighted = Counter({gram: count * width for gram, count in predicted.items()})
        kept, expected_kept = original_weighted & predicted_weighted, original_weighted & reference
        deleted, expected_deleted = original_weighted - predicted_weighted, original_weighted - reference
        for op, observed, expected in (("keep", kept, expected_kept), ("delete", deleted, expected_deleted)):
            values[op] = (sum((observed & expected).values()), sum(observed.values()), sum(expected.values()))
        for op in OPERATIONS:
            for kind, value in zip(COUNTS, values[op]):
                result[op][kind].append(value)
    return result


def score_sari_statistics(list_of_stats, deletion_f1=True):
    """Pool additive counts, then average n=1..4 operation scores on 0..100.

    Raw rows, pre-summed articles, or repeated sampled articles are all valid.
    Zero-denominator P/R and the resulting zero-denominator F1 are zero, as in
    EASSE. Set deletion_f1=False for the explicitly named DEL-P sensitivity run.
    """
    if not list_of_stats:
        raise ValueError("At least one set of SARI statistics is required")
    result = {}
    for op in OPERATIONS:
        operation_score = 0.0
        for n in range(4):
            correct, predicted, reference = (
                sum(stats[op][kind][n] for stats in list_of_stats) for kind in COUNTS)
            precision = correct / predicted if predicted else 0.0
            recall = correct / reference if reference else 0.0
            if op == "delete" and not deletion_f1:
                value = precision
            else:
                value = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            operation_score += value / 4
        result[op] = 100 * operation_score
    result["sari"] = sum(result[op] for op in OPERATIONS) / 3
    return result
