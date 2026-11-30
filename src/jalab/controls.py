"""Two-control ACCESS adaptation; see docs/p04-control-baseline.md.

Feature text uses NFKC with all whitespace removed. Prompt text is unchanged.
Inference takes explicit controls only; reference-derived controls are training
labels. This module neither reads a corpus nor selects inference settings.
"""

from math import isfinite

from .data import normalize
from .simplify import build_prompt


def character_length_ratio(source, target):
    """Uncapped normalized target/source character count; empty source is invalid."""
    source, target = normalize(source), normalize(target)
    if not source:
        raise ValueError("Length ratio requires a nonempty normalized source")
    return len(target) / len(source)


def character_levenshtein_similarity(source, target):
    """ACCESS LevSim: 1 - indel_distance / (source_length + target_length).

    Insertions/deletions cost 1 and substitutions cost 2, matching the
    Levenshtein.ratio definition. Identical normalized strings score 1.
    The dynamic program uses O(n*m) time and O(min(n,m)) memory.
    """
    source, target = normalize(source), normalize(target)
    if source == target:
        return 1.0
    total_length = len(source) + len(target)
    if len(target) > len(source):
        source, target = target, source
    previous = list(range(len(target) + 1))
    for i, source_char in enumerate(source, 1):
        current = [i]
        for j, target_char in enumerate(target, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + 2 * (source_char != target_char)))
        previous = current
    return 1 - previous[-1] / total_length


def _discretize_length_ratio(length_ratio):
    """Shared length bins for the one-control and two-control baselines."""
    if not isfinite(length_ratio) or length_ratio < 0:
        raise ValueError("length_ratio must be finite and nonnegative")
    return round(round(min(length_ratio, 2.0) / 0.05) * 0.05, 10)


def discretize_controls(*, length_ratio, edit_similarity):
    """ACCESS-style 0.05 bins, length capped at 2, Python nested-round rule."""
    length_ratio = _discretize_length_ratio(length_ratio)
    if not 0 <= edit_similarity <= 1:
        raise ValueError("edit_similarity must be between 0 and 1")
    return {"length_ratio": length_ratio,
            "edit_similarity": round(round(edit_similarity / 0.05) * 0.05, 10)}


def reference_length_control(source, reference):
    """One binned reference-derived length label, without an edit calculation."""
    return _discretize_length_ratio(character_length_ratio(source, reference))


def reference_controls(source, reference):
    """Build two binned training labels for one source/reference pair."""
    return discretize_controls(
        length_ratio=character_length_ratio(source, reference),
        edit_similarity=character_levenshtein_similarity(source, reference),
    )


def build_control_prefix(*, length_ratio, edit_similarity):
    """Render explicitly provided values; these are text, not new token IDs."""
    controls = discretize_controls(length_ratio=length_ratio,
                                   edit_similarity=edit_similarity)
    return (f"<NbChars_{controls['length_ratio']:.2f}> "
            f"<LevSim_{controls['edit_similarity']:.2f}>")


def build_controlled_prompt(source, *, length_ratio, edit_similarity):
    """Prefix the existing plain prompt; no references or inferred defaults."""
    prefix = build_control_prefix(length_ratio=length_ratio,
                                  edit_similarity=edit_similarity)
    return prefix + "\n" + build_prompt({"source": source}, variant="plain")


def build_length_controlled_prompt(source, *, length_ratio):
    """Prefix the plain prompt with only an explicitly supplied length label."""
    prefix = f"<NbChars_{_discretize_length_ratio(length_ratio):.2f}>"
    return prefix + "\n" + build_prompt({"source": source}, variant="plain")
