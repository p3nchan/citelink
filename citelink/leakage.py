"""Deterministic leakage screens for synthetic and frozen composite data.

The classification screens deliberately keep every fitted quantity inside the
training fold.  Bootstrap intervals condition on the resulting fixed pooled
out-of-fold scores; they do not refit either features or classifiers.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import hashlib
import math
import random
import unicodedata
from collections.abc import Callable, Iterable, Sequence


N_FOLDS = 5
BOOTSTRAP_REPLICATES = 2000
FAILURE_AUC = 0.70
UNCERTAINTY_LABEL = "conditional uncertainty"

_BRACKETS = frozenset(
    "()[]{}<>()（）［］｛｝〈〉《》「」『』【】〔〕〖〗〘〙〚〛"
)
_SCREEN_NAMES = {
    "surface": "surface",
    "format": "format",
    "generator-id": "generator_id",
    "generator_id": "generator_id",
    "generatorid": "generator_id",
    "donor-overlap": "donor_overlap",
    "donor_overlap": "donor_overlap",
    "donoroverlap": "donor_overlap",
}


def mann_whitney_auc(
    scores_pos: Sequence[float], scores_neg: Sequence[float]
) -> float:
    """Return the Mann--Whitney AUC, assigning half credit to score ties."""

    if not scores_pos or not scores_neg:
        raise ValueError("both positive and negative scores must be nonempty")
    combined = [(float(score), 1) for score in scores_pos]
    combined.extend((float(score), 0) for score in scores_neg)
    if any(not math.isfinite(score) for score, _label in combined):
        raise ValueError("scores must be finite")
    combined.sort(key=lambda item: item[0])

    positive_rank_sum = 0.0
    start = 0
    while start < len(combined):
        end = start + 1
        while end < len(combined) and combined[end][0] == combined[start][0]:
            end += 1
        # Ranks are one-based; every member of a tie receives its average rank.
        average_rank = ((start + 1) + end) / 2.0
        positive_rank_sum += average_rank * sum(
            label for _score, label in combined[start:end]
        )
        start = end

    n_pos = len(scores_pos)
    n_neg = len(scores_neg)
    u = positive_rank_sum - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def longest_common_substring(a: str, b: str) -> int:
    """Return the length in Unicode code points of the longest common substring."""

    if not isinstance(a, str) or not isinstance(b, str):
        raise TypeError("longest_common_substring arguments must be strings")
    if len(a) > len(b):
        a, b = b, a
    previous = [0] * (len(a) + 1)
    longest = 0
    for char_b in b:
        current = [0]
        for index, char_a in enumerate(a, start=1):
            value = previous[index - 1] + 1 if char_a == char_b else 0
            current.append(value)
            longest = max(longest, value)
        previous = current
    return longest


def _seed(manifest_sha256: str) -> int:
    material = f"{manifest_sha256}:leakage:v1".encode("utf-8")
    return int(hashlib.sha256(material).hexdigest()[:16], 16)


def _assign_component_folds(
    component_ids: Iterable[str], seed: int
) -> dict[str, int]:
    """Assign sorted, seeded-shuffled components round-robin to five folds."""

    components = sorted({str(component_id) for component_id in component_ids})
    random.Random(seed).shuffle(components)
    return {
        component_id: index % N_FOLDS
        for index, component_id in enumerate(components)
    }


def _char_ngram_counts(text: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for width in (1, 2, 3):
        counts.update(text[index : index + width] for index in range(len(text) - width + 1))
    return dict(counts)


def _is_cjk(char: str) -> bool:
    name = unicodedata.name(char, "")
    return name.startswith("CJK UNIFIED IDEOGRAPH") or name.startswith(
        "CJK COMPATIBILITY IDEOGRAPH"
    )


def _cjk_share(text: str) -> float:
    if not text:
        return 0.0
    return sum(_is_cjk(char) for char in text) / len(text)


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot take a quantile of an empty sequence")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def _decile_cut_points(values: Sequence[float]) -> tuple[float, ...]:
    """Fit the nine linearly interpolated empirical decile boundaries."""

    return tuple(_quantile(values, decile / 10.0) for decile in range(1, 10))


def _fit_format_cut_points(
    texts: Sequence[str],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if not texts:
        raise ValueError("format cut points require training texts")
    return (
        _decile_cut_points([float(len(text)) for text in texts]),
        _decile_cut_points([_cjk_share(text) for text in texts]),
    )


def _format_feature_counts(
    text: str,
    length_cut_points: Sequence[float],
    cjk_cut_points: Sequence[float],
) -> dict[str, int]:
    features: Counter[str] = Counter()
    features[f"length_decile={bisect_right(length_cut_points, len(text))}"] = 1
    features[f"cjk_share_decile={bisect_right(cjk_cut_points, _cjk_share(text))}"] = 1
    for char in text:
        if unicodedata.category(char).startswith("P") or char in _BRACKETS:
            features[f"punctuation={char}"] += 1
    return dict(features)


def _mnb_log_odds(
    training: Sequence[tuple[int, dict[str, int]]],
    testing: Sequence[dict[str, int]],
) -> list[float]:
    """Fit Laplace-one multinomial NB and return positive-class log odds."""

    class_documents = [0, 0]
    class_counts: list[Counter[str]] = [Counter(), Counter()]
    vocabulary: set[str] = set()
    for label, features in training:
        class_documents[label] += 1
        class_counts[label].update(features)
        vocabulary.update(features)
    if not all(class_documents):
        raise ValueError("training data must contain both classes")

    total_documents = sum(class_documents)
    log_prior = [math.log(count / total_documents) for count in class_documents]
    if not vocabulary:
        return [log_prior[1] - log_prior[0] for _features in testing]

    vocabulary_size = len(vocabulary)
    feature_totals = [sum(counts.values()) for counts in class_counts]
    log_likelihood: list[dict[str, float]] = []
    for label in (0, 1):
        denominator = feature_totals[label] + vocabulary_size
        log_likelihood.append(
            {
                feature: math.log((class_counts[label][feature] + 1) / denominator)
                for feature in vocabulary
            }
        )

    scores: list[float] = []
    for features in testing:
        score = log_prior[1] - log_prior[0]
        score += math.fsum(
            count * (log_likelihood[1][feature] - log_likelihood[0][feature])
            for feature, count in features.items()
            if feature in vocabulary
        )
        scores.append(score)
    return scores


def _bootstrap_auc(
    scored_items: Sequence[tuple[str, int, float]], seed: int
) -> tuple[float, float]:
    """Bootstrap components while holding all out-of-fold scores fixed."""

    by_component: dict[str, list[tuple[int, float]]] = {}
    for component_id, label, score in scored_items:
        by_component.setdefault(component_id, []).append((label, score))
    components = [by_component[key] for key in sorted(by_component)]
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = [components[rng.randrange(len(components))] for _ in components]
        positive = [score for component in sampled for label, score in component if label == 1]
        negative = [score for component in sampled for label, score in component if label == 0]
        # An ordinary cluster draw can omit a class in very small toy samples.
        # Such a replicate has no defined AUC and contributes no percentile.
        if positive and negative:
            estimates.append(mann_whitney_auc(positive, negative))
    if not estimates:
        raise ValueError("no bootstrap replicate contained both classes")
    return _quantile(estimates, 0.025), _quantile(estimates, 0.975)


def _classification_items(items: list[dict]) -> list[dict]:
    validated: list[dict] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise TypeError(f"items[{index}] must be a dict")
        missing = {"item_id", "component_id", "label", "text"} - item.keys()
        if missing:
            raise ValueError(f"items[{index}] is missing {', '.join(sorted(missing))}")
        if item["label"] not in (0, 1):
            raise ValueError(f"items[{index}].label must be 0 or 1")
        if not isinstance(item["text"], str):
            raise TypeError(f"items[{index}].text must be a string")
        validated.append(
            {
                "item_id": str(item["item_id"]),
                "component_id": str(item["component_id"]),
                "label": int(item["label"]),
                "text": item["text"],
            }
        )
    return validated


def _result(
    screen: str,
    n_items: int,
    n_components: int,
    fold_sizes: list[int],
    *,
    status: str,
    reason: str | None,
    auc: float | None = None,
    ci_low: float | None = None,
    ci_high: float | None = None,
) -> dict:
    return {
        "screen": screen,
        "auc": auc,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_items": n_items,
        "n_components": n_components,
        "status": status,
        "reason": reason,
        "fold_sizes": fold_sizes,
    }


def _run_classification_screen(
    items: list[dict], screen: str, manifest_sha256: str
) -> dict:
    rows = _classification_items(items)
    seed = _seed(manifest_sha256)
    assignments = _assign_component_folds(
        (row["component_id"] for row in rows), seed
    )
    n_components = len(assignments)
    fold_sizes = [
        sum(assignments[row["component_id"]] == fold for row in rows)
        for fold in range(N_FOLDS)
    ]
    if n_components < N_FOLDS:
        return _result(
            screen,
            len(rows),
            n_components,
            fold_sizes,
            status="not_passed",
            reason="fewer than 5 usable components",
        )

    for fold in range(N_FOLDS):
        training_labels = {
            row["label"]
            for row in rows
            if assignments[row["component_id"]] != fold
        }
        if training_labels != {0, 1}:
            return _result(
                screen,
                len(rows),
                n_components,
                fold_sizes,
                status="not_passed",
                reason=f"training fold {fold} contains only one class",
            )

    scores: list[float | None] = [None] * len(rows)
    for fold in range(N_FOLDS):
        train_indices = [
            index
            for index, row in enumerate(rows)
            if assignments[row["component_id"]] != fold
        ]
        test_indices = [
            index
            for index, row in enumerate(rows)
            if assignments[row["component_id"]] == fold
        ]
        if screen == "format":
            cut_points = _fit_format_cut_points(
                [rows[index]["text"] for index in train_indices]
            )
            feature_function: Callable[[str], dict[str, int]] = lambda text: (
                _format_feature_counts(text, *cut_points)
            )
        else:
            feature_function = _char_ngram_counts
        training = [
            (rows[index]["label"], feature_function(rows[index]["text"]))
            for index in train_indices
        ]
        held_out = [feature_function(rows[index]["text"]) for index in test_indices]
        for index, score in zip(
            test_indices, _mnb_log_odds(training, held_out), strict=True
        ):
            scores[index] = score

    if any(score is None for score in scores):
        raise AssertionError("every item must receive exactly one out-of-fold score")
    fixed_scores = [float(score) for score in scores if score is not None]
    positive = [
        score for row, score in zip(rows, fixed_scores, strict=True) if row["label"] == 1
    ]
    negative = [
        score for row, score in zip(rows, fixed_scores, strict=True) if row["label"] == 0
    ]
    auc = mann_whitney_auc(positive, negative)
    scored_items = [
        (row["component_id"], row["label"], score)
        for row, score in zip(rows, fixed_scores, strict=True)
    ]
    ci_low, ci_high = _bootstrap_auc(scored_items, seed)

    if screen == "generator_id":
        status = "diagnostic"
        reason = (
            "diagnostic only; conditional uncertainty is a 95% component-bootstrap "
            "interval of fixed out-of-fold scores (B=2000)"
        )
    elif auc > FAILURE_AUC:
        status = "failed"
        reason = (
            "point AUC exceeds 0.70; conditional uncertainty is a 95% "
            "component-bootstrap interval of fixed out-of-fold scores (B=2000)"
        )
    else:
        status = "passed"
        reason = (
            "point AUC does not exceed 0.70; conditional uncertainty is a 95% "
            "component-bootstrap interval of fixed out-of-fold scores (B=2000)"
        )
    return _result(
        screen,
        len(rows),
        n_components,
        fold_sizes,
        status=status,
        reason=reason,
        auc=auc,
        ci_low=ci_low,
        ci_high=ci_high,
    )


def _run_donor_overlap(items: list[dict]) -> dict:
    overlaps: list[dict] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise TypeError(f"items[{index}] must be a dict")
        missing = {"item_id", "component_id", "text"} - item.keys()
        if missing:
            raise ValueError(f"items[{index}] is missing {', '.join(sorted(missing))}")
        donor_text = item.get("donor_text")
        if donor_text is None:
            continue
        if not isinstance(item["text"], str) or not isinstance(donor_text, str):
            raise TypeError(f"items[{index}] text and donor_text must be strings")
        if not item["text"]:
            continue
        overlaps.append(
            {
                "item_id": str(item["item_id"]),
                "component_id": str(item["component_id"]),
                "ratio": longest_common_substring(item["text"], donor_text)
                / len(item["text"]),
            }
        )

    n_components = len({item["component_id"] for item in overlaps})
    result = _result(
        "donor_overlap",
        len(overlaps),
        n_components,
        [],
        status="diagnostic" if n_components >= N_FOLDS else "not_passed",
        reason=(
            "descriptive distribution only"
            if n_components >= N_FOLDS
            else "fewer than 5 usable components"
        ),
    )
    values = [item["ratio"] for item in overlaps]
    result["distribution"] = overlaps
    result["summary"] = (
        {
            "min": min(values),
            "q1": _quantile(values, 0.25),
            "median": _quantile(values, 0.5),
            "q3": _quantile(values, 0.75),
            "max": max(values),
            "mean": math.fsum(values) / len(values),
        }
        if values
        else None
    )
    return result


def run_screen(items: list[dict], screen: str, manifest_sha256: str) -> dict:
    """Run one preregistered leakage screen and return its deterministic record."""

    if not isinstance(items, list):
        raise TypeError("items must be a list")
    if not isinstance(screen, str):
        raise TypeError("screen must be a string")
    normalized = screen.strip().lower().replace(" ", "-")
    try:
        canonical = _SCREEN_NAMES[normalized]
    except KeyError as exc:
        raise ValueError(f"unknown leakage screen: {screen!r}") from exc
    if not isinstance(manifest_sha256, str):
        raise TypeError("manifest_sha256 must be a string")
    if canonical == "donor_overlap":
        return _run_donor_overlap(items)
    return _run_classification_screen(items, canonical, manifest_sha256)

