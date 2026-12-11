"""Deterministic statistical helpers for citation-verification experiments."""

from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Collection, Sequence


ALPHA_TABLE: tuple[tuple[float, int], ...] = (
    (0.01, 473),
    (0.02, 236),
    (0.05, 93),
)
C_MIN = 0.5
R_MIN = 0.5
CONF = 0.95


def binom_cdf(x: int, n: int, p: float) -> float:
    """Return the exact binomial probability P(X <= x)."""
    if n < 0:
        raise ValueError("n must be nonnegative")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be between zero and one")
    if x < 0:
        return 0.0
    if x >= n:
        return 1.0
    if p == 0.0:
        return 1.0
    if p == 1.0:
        return 0.0

    log_p = math.log(p)
    log_q = math.log1p(-p)
    logs = [
        math.lgamma(n + 1)
        - math.lgamma(i + 1)
        - math.lgamma(n - i + 1)
        + i * log_p
        + (n - i) * log_q
        for i in range(x + 1)
    ]
    largest = max(logs)
    result = math.exp(largest) * math.fsum(math.exp(term - largest) for term in logs)
    return min(1.0, result)


def _validate_bound_inputs(x: int, n: int, conf: float) -> None:
    if n < 1 or not 0 <= x <= n or not 0.0 < conf < 1.0:
        raise ValueError("require n >= 1, 0 <= x <= n, and 0 < conf < 1")


def cp_upper(x: int, n: int, conf: float = 0.95) -> float:
    """Return the exact one-sided Clopper-Pearson upper bound."""
    _validate_bound_inputs(x, n, conf)
    if x == n:
        return 1.0
    tail_probability = 1.0 - conf
    if x == 0:
        return -math.expm1(math.log(tail_probability) / n)

    low, high = 0.0, 1.0
    while high - low > 1e-12:
        midpoint = (low + high) / 2.0
        if binom_cdf(x, n, midpoint) > tail_probability:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2.0


def cp_lower(x: int, n: int, conf: float = 0.95) -> float:
    """Return the exact one-sided Clopper-Pearson lower bound."""
    _validate_bound_inputs(x, n, conf)
    if x == 0:
        return 0.0
    tail_probability = 1.0 - conf
    if x == n:
        return math.exp(math.log(tail_probability) / n)

    low, high = 0.0, 1.0
    while high - low > 1e-12:
        midpoint = (low + high) / 2.0
        upper_tail = binom_cdf(n - x, n, 1.0 - midpoint)
        if upper_tail < tail_probability:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2.0


def min_n_for(alpha: float, errors: int = 1, conf: float = 0.95) -> int:
    """Return the smallest sample size whose upper bound meets alpha."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one")
    if errors < 0:
        raise ValueError("errors must be nonnegative")
    if not 0.0 < conf < 1.0:
        raise ValueError("conf must be between zero and one")

    low = max(0, errors)
    high = max(1, errors + 1)
    while cp_upper(errors, high, conf) > alpha:
        low = high
        high *= 2
    while high - low > 1:
        midpoint = (low + high) // 2
        if cp_upper(errors, midpoint, conf) <= alpha:
            high = midpoint
        else:
            low = midpoint
    return high


def alpha_rule(n_test: int) -> float | None:
    """Return the smallest preregistered alpha supported by n_test."""
    for alpha, threshold in ALPHA_TABLE:
        if n_test >= threshold:
            return alpha
    return None


def conformal_threshold(cal_scores: Sequence[float], alpha: float) -> float:
    """Return the split-conformal accusation threshold."""
    if not cal_scores:
        raise ValueError("cal_scores must not be empty")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one")

    n = len(cal_scores)
    retained = Fraction(1) - Fraction(str(alpha))
    scaled = (n + 1) * retained
    k = (scaled.numerator + scaled.denominator - 1) // scaled.denominator
    if k > n:
        return math.inf
    return sorted(cal_scores)[k - 1]


def accuse(score: float, threshold: float) -> bool:
    """Return whether a score strictly exceeds the accusation threshold."""
    return score > threshold


def recall_at_k(ranked: Sequence[str], gold: Collection[str], k: int = 5) -> int:
    """Return whether any gold identifier occurs among the first k results."""
    if not gold:
        raise ValueError("gold must not be empty")
    if k < 1:
        raise ValueError("k must be at least one")
    return int(any(identifier in gold for identifier in ranked[:k]))


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def paired_bootstrap(
    components: Sequence[Sequence[tuple[float, float]]],
    B: int = 10000,
    seed: int = 0,
    conf: float = 0.95,
) -> dict:
    """Return a component-bootstrap interval for a paired micro difference."""
    if not components or any(not component for component in components):
        raise ValueError("components and every component must be nonempty")
    if B < 1:
        raise ValueError("B must be at least one")
    if not 0.0 < conf < 1.0:
        raise ValueError("conf must be between zero and one")

    summaries = [
        (sum(a - b for a, b in component), len(component))
        for component in components
    ]
    total_difference = sum(difference for difference, _ in summaries)
    n_elements = sum(size for _, size in summaries)
    observed = total_difference / n_elements

    rng = random.Random(seed)
    bootstrap_statistics = []
    for _ in range(B):
        sampled = [summaries[rng.randrange(len(summaries))] for _ in summaries]
        difference = sum(item[0] for item in sampled)
        element_count = sum(item[1] for item in sampled)
        bootstrap_statistics.append(difference / element_count)

    two_sided_tail = (1.0 - conf) / 2.0
    return {
        "delta": observed,
        "ci_low": _quantile(bootstrap_statistics, two_sided_tail),
        "ci_high": _quantile(bootstrap_statistics, 1.0 - two_sided_tail),
        "lb_one_sided": _quantile(bootstrap_statistics, 1.0 - conf),
        "B": B,
        "seed": seed,
        "conf": conf,
        "n_components": len(components),
        "n_elements": n_elements,
    }


def evaluate_fpr(
    genuine_test_scores: Sequence[float],
    threshold: float,
    alpha: float,
    conf: float = 0.95,
) -> dict:
    """Return false-accusation estimates and exact certification results."""
    if alpha not in {value for value, _ in ALPHA_TABLE}:
        raise ValueError("alpha must be a preregistered ALPHA_TABLE value")
    n = len(genuine_test_scores)
    if n == 0:
        raise ValueError("genuine_test_scores must not be empty")
    false_accusations = sum(accuse(score, threshold) for score in genuine_test_scores)
    upper = cp_upper(false_accusations, n, conf)
    return {
        "n": n,
        "false_accusations": false_accusations,
        "fpr_hat": false_accusations / n,
        "cp_upper": upper,
        "alpha": alpha,
        "certified": upper <= alpha,
    }


def h2_decision(
    verdicts: Sequence[str],
    dev_recall: float,
    frozen_alpha: float | None = None,
) -> dict:
    """Return the preregistered H2 decision from confirmed-genuine test verdicts."""
    if not verdicts:
        raise ValueError("verdicts must not be empty")
    if any(verdict not in ("passed", "accuse", "warning") for verdict in verdicts):
        raise ValueError("every verdict must be passed, accuse, or warning")
    if not 0.0 <= dev_recall <= 1.0:
        raise ValueError("dev_recall must be between zero and one")
    n = len(verdicts)
    alpha = alpha_rule(n)
    if frozen_alpha is not None and frozen_alpha != alpha:
        raise ValueError("frozen_alpha must equal alpha_rule(n)")
    x = sum(verdict == "accuse" for verdict in verdicts)
    decisive = x + sum(verdict == "passed" for verdict in verdicts)
    upper = cp_upper(x, n, CONF)
    coverage = cp_lower(decisive, n, CONF)
    bound_ok = alpha is not None and upper <= alpha
    coverage_ok = coverage >= C_MIN
    recall_ok = dev_recall >= R_MIN
    supported = alpha is not None and bound_ok and coverage_ok and recall_ok
    if alpha is None:
        label = "no certificate (n < 93)"
    elif supported:
        label = "supported"
    elif bound_ok and coverage_ok:
        label = "bound holds, utility guard failed"
    else:
        label = "not supported"
    return {
        "n": n,
        "x": x,
        "decisive": decisive,
        "alpha": alpha,
        "U": upper,
        "L_cov": coverage,
        "dev_recall": dev_recall,
        "bound_ok": bound_ok,
        "coverage_ok": coverage_ok,
        "recall_ok": recall_ok,
        "h2_supported": supported,
        "label": label,
        "alpha_rule_n_ok": alpha is not None,
    }
