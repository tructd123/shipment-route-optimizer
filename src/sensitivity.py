"""Sensitivity analysis for route recommendations.

Answers the question: "If the weights change slightly, does the
recommended route change?"

Provides:
    - Per-weight perturbation analysis (multi-step)
    - Critical threshold detection (smallest flip delta per metric)
    - Monte Carlo delay-probability uncertainty check
    - Stability classification (stable / sensitive / fragile)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from src.models import Route, Shipment
from src.scoring import METRIC_KEYS, score_routes, select_best_route_id


@dataclass
class PerturbationDetail:
    """Detail of perturbing a single weight.

    Attributes:
        metric: The metric whose weight was perturbed.
        direction: "increase" or "decrease".
        new_weight_value: The perturbed weight.
        new_choice: The route chosen after perturbation.
        choice_changed: Whether the recommendation changed.
        new_score_gap: Score gap between #1 and #2 after perturbation.
    """

    metric: str
    direction: str
    new_weight_value: float
    new_choice: str
    choice_changed: bool
    new_score_gap: float


@dataclass
class CriticalThreshold:
    """Smallest absolute weight change that flips the recommendation.

    Attributes:
        metric: Metric weight being swept.
        direction: "increase" or "decrease".
        delta: Absolute change from the base weight (None if no flip found).
        new_weight: Weight value at which the choice flips.
        new_choice: Route chosen at/after the flip.
    """

    metric: str
    direction: str
    delta: float | None
    new_weight: float | None
    new_choice: str | None


@dataclass
class MonteCarloResult:
    """Result of delay-probability Monte Carlo uncertainty analysis.

    Attributes:
        base_choice: Route chosen with original delay estimates.
        n_trials: Number of simulation trials.
        flip_rate: Fraction of trials where recommendation changed.
        choice_counts: Mapping of route_id → times selected under noise.
        robust: True if flip_rate is below the robustness threshold.
    """

    base_choice: str
    n_trials: int
    flip_rate: float
    choice_counts: dict[str, int]
    robust: bool


@dataclass
class SensitivityResult:
    """Result of sensitivity analysis for a single shipment.

    Attributes:
        shipment_id: The shipment analysed.
        base_choice: Route chosen with base weights.
        base_score_gap: Score difference between #1 and #2 with base weights.
        perturbation_results: Per-metric analysis of weight changes.
        critical_thresholds: Smallest flip deltas per metric/direction.
        monte_carlo: Optional delay-uncertainty simulation result.
        stability: Overall stability classification.
        stability_reason: Human-readable explanation.
    """

    shipment_id: str
    base_choice: str
    base_score_gap: float
    perturbation_results: list[PerturbationDetail]
    stability: str  # "stable", "sensitive", "fragile"
    stability_reason: str
    critical_thresholds: list[CriticalThreshold] = field(default_factory=list)
    monte_carlo: MonteCarloResult | None = None


def _renormalize_weights(
    base_weights: dict[str, float],
    perturbed_key: str,
    new_value: float,
) -> dict[str, float]:
    """Adjust one weight and redistribute the remaining to sum to 1.0.

    The other weights are scaled proportionally so their relative
    ratios are preserved.

    Args:
        base_weights: Original weight dict.
        perturbed_key: The metric key being changed.
        new_value: New weight for the perturbed metric.

    Returns:
        A new weight dict summing to 1.0.
    """
    new_value = max(0.0, min(1.0, new_value))
    other_sum = sum(
        v for k, v in base_weights.items() if k != perturbed_key
    )

    new_weights: dict[str, float] = {}
    remaining = 1.0 - new_value

    for k in METRIC_KEYS:
        if k == perturbed_key:
            new_weights[k] = round(new_value, 6)
        else:
            if other_sum > 0:
                new_weights[k] = round(
                    base_weights[k] / other_sum * remaining, 6
                )
            else:
                # Edge case: all other weights were 0.
                n_others = len(METRIC_KEYS) - 1
                new_weights[k] = round(remaining / n_others, 6)

    # Fix floating-point drift so weights sum to exactly 1.0.
    drift = 1.0 - sum(new_weights.values())
    new_weights[perturbed_key] = round(
        new_weights[perturbed_key] + drift, 6
    )
    return new_weights


def _get_top_two(
    shipment: Shipment,
    weights: dict[str, float],
) -> tuple[str, str | None, float]:
    """Score routes and return (best_id, runner_up_id, score_gap).

    Args:
        shipment: The shipment to evaluate.
        weights: Weight dict.

    Returns:
        Tuple of (best_route_id, runner_up_id or None, score_gap).
    """
    breakdowns = score_routes(shipment.routes, weights)
    scores = {rid: bd.total_score for rid, bd in breakdowns.items()}
    best_id = select_best_route_id(shipment.routes, scores)

    others = {
        rid: score for rid, score in scores.items() if rid != best_id
    }
    if not others:
        return best_id, None, float("inf")

    runner_id = select_best_route_id(
        [r for r in shipment.routes if r.route_id in others],
        others,
    )
    gap = others[runner_id] - scores[best_id]
    return best_id, runner_id, gap


def find_critical_threshold(
    shipment: Shipment,
    base_weights: dict[str, float],
    metric: str,
    direction: str = "increase",
    max_delta: float = 0.40,
    step: float = 0.01,
) -> CriticalThreshold:
    """Find the smallest weight delta that flips the recommendation.

    Sweeps the chosen metric weight up or down in fixed steps, renormalizing
    the remaining weights at each step.

    Args:
        shipment: Shipment under analysis.
        base_weights: Baseline weight profile.
        metric: Metric key to sweep.
        direction: ``increase`` or ``decrease``.
        max_delta: Maximum absolute change to search.
        step: Sweep granularity.

    Returns:
        CriticalThreshold with delta/new_choice, or delta=None if no flip.
    """
    base_choice, _, _ = _get_top_two(shipment, base_weights)
    sign = 1.0 if direction == "increase" else -1.0
    n_steps = int(max_delta / step)

    for i in range(1, n_steps + 1):
        delta = round(i * step, 6)
        new_val = base_weights[metric] + sign * delta
        if new_val < 0.0 or new_val > 1.0:
            break
        weights = _renormalize_weights(base_weights, metric, new_val)
        new_choice, _, _ = _get_top_two(shipment, weights)
        if new_choice != base_choice:
            return CriticalThreshold(
                metric=metric,
                direction=direction,
                delta=delta,
                new_weight=round(new_val, 4),
                new_choice=new_choice,
            )

    return CriticalThreshold(
        metric=metric,
        direction=direction,
        delta=None,
        new_weight=None,
        new_choice=None,
    )


def monte_carlo_delay_uncertainty(
    shipment: Shipment,
    base_weights: dict[str, float],
    n_trials: int = 100,
    noise_pct: float = 0.20,
    robust_threshold: float = 0.20,
    seed: int = 42,
) -> MonteCarloResult:
    """Simulate uncertainty in delay_prob and measure recommendation flips.

    Each trial multiplies every route's ``avg_delay_prob`` by a random factor
    in ``[1 - noise_pct, 1 + noise_pct]`` (clamped to [0, 1]), then re-scores.

    Args:
        shipment: Shipment to analyse.
        base_weights: Weight profile.
        n_trials: Number of Monte Carlo trials.
        noise_pct: Relative noise amplitude for delay probability.
        robust_threshold: Flip-rate below this is considered robust.
        seed: RNG seed for reproducibility.

    Returns:
        MonteCarloResult summarizing flip behaviour under delay noise.
    """
    rng = random.Random(seed)
    base_choice, _, _ = _get_top_two(shipment, base_weights)
    choice_counts: dict[str, int] = {}
    flips = 0

    for _ in range(n_trials):
        noisy_routes: list[Route] = []
        for route in shipment.routes:
            factor = rng.uniform(1.0 - noise_pct, 1.0 + noise_pct)
            noisy_delay = max(0.0, min(1.0, route.avg_delay_prob * factor))
            noisy = Route(
                route_id=route.route_id,
                legs=route.legs,
                total_cost=route.total_cost,
                total_transit_time=route.total_transit_time,
                avg_delay_prob=round(noisy_delay, 4),
                congestion_risk=route.congestion_risk,
                geopolitical_risk=route.geopolitical_risk,
                archetype=route.archetype,
            )
            noisy_routes.append(noisy)

        noisy_shipment = Shipment(
            shipment_id=shipment.shipment_id,
            origin=shipment.origin,
            destination=shipment.destination,
            cargo_type=shipment.cargo_type,
            routes=noisy_routes,
        )
        choice, _, _ = _get_top_two(noisy_shipment, base_weights)
        choice_counts[choice] = choice_counts.get(choice, 0) + 1
        if choice != base_choice:
            flips += 1

    flip_rate = flips / n_trials if n_trials else 0.0
    return MonteCarloResult(
        base_choice=base_choice,
        n_trials=n_trials,
        flip_rate=round(flip_rate, 4),
        choice_counts=choice_counts,
        robust=flip_rate < robust_threshold,
    )


def analyse_sensitivity(
    shipment: Shipment,
    base_weights: dict[str, float],
    variation: float = 0.10,
    steps: int = 1,
    include_thresholds: bool = True,
    include_monte_carlo: bool = False,
    monte_carlo_trials: int = 100,
) -> SensitivityResult:
    """Run sensitivity analysis on a single shipment.

    For each metric weight, increase and decrease it by multiples of
    ``variation / steps`` up to ``variation`` (re-normalizing other weights)
    and check if the recommendation changes.

    Args:
        shipment: The shipment to analyse.
        base_weights: The baseline weight profile.
        variation: Maximum amount to perturb each weight (e.g. 0.10 = ±10%).
        steps: Number of intermediate steps between 0 and variation.
            ``steps=1`` only tests ±variation; ``steps=2`` also tests ±half.
        include_thresholds: If True, compute critical flip thresholds.
        include_monte_carlo: If True, run delay-probability Monte Carlo.
        monte_carlo_trials: Trials for Monte Carlo (when enabled).

    Returns:
        A SensitivityResult with per-metric perturbation details and
        an overall stability classification.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")

    base_choice, _, base_gap = _get_top_two(shipment, base_weights)

    perturbations: list[PerturbationDetail] = []
    n_flips = 0

    for key in METRIC_KEYS:
        for direction, sign in [("increase", 1.0), ("decrease", -1.0)]:
            for step_i in range(1, steps + 1):
                delta = variation * step_i / steps
                new_val = base_weights[key] + sign * delta
                if new_val < 0.0 or new_val > 1.0:
                    continue  # skip impossible perturbations

                perturbed_weights = _renormalize_weights(
                    base_weights, key, new_val
                )
                new_choice, _, new_gap = _get_top_two(
                    shipment, perturbed_weights
                )
                changed = new_choice != base_choice
                if changed:
                    n_flips += 1

                perturbations.append(PerturbationDetail(
                    metric=key,
                    direction=direction,
                    new_weight_value=round(new_val, 4),
                    new_choice=new_choice,
                    choice_changed=changed,
                    new_score_gap=round(new_gap, 4),
                ))

    # ── Critical thresholds ───────────────────────────────────────────
    thresholds: list[CriticalThreshold] = []
    if include_thresholds:
        for key in METRIC_KEYS:
            for direction in ("increase", "decrease"):
                thresholds.append(
                    find_critical_threshold(
                        shipment, base_weights, key, direction=direction
                    )
                )

    # ── Monte Carlo delay uncertainty ─────────────────────────────────
    mc_result: MonteCarloResult | None = None
    if include_monte_carlo:
        mc_result = monte_carlo_delay_uncertainty(
            shipment,
            base_weights,
            n_trials=monte_carlo_trials,
        )

    # ── Classify stability ────────────────────────────────────────────
    total_perturbations = len(perturbations)
    if n_flips == 0:
        stability = "stable"
        reason = (
            f"The recommendation ({base_choice}) does not change under "
            f"any +/-{variation*100:.0f}% weight perturbation "
            f"({steps} step(s)). "
            f"Score gap to runner-up: {base_gap:.4f}."
        )
    elif n_flips <= max(2, total_perturbations // 5):
        flip_metrics = [
            p.metric for p in perturbations if p.choice_changed
        ]
        stability = "sensitive"
        reason = (
            f"The recommendation ({base_choice}) changes in {n_flips}/"
            f"{total_perturbations} perturbations "
            f"(sensitive to: {', '.join(sorted(set(flip_metrics)))}). "
            f"Base score gap: {base_gap:.4f}."
        )
    else:
        stability = "fragile"
        reason = (
            f"The recommendation ({base_choice}) changes in {n_flips}/"
            f"{total_perturbations} perturbations. The decision is fragile "
            f"and highly dependent on weight choices. "
            f"Base score gap: {base_gap:.4f}."
        )

    if mc_result is not None and not mc_result.robust:
        reason += (
            f" Delay uncertainty (MC flip rate "
            f"{mc_result.flip_rate:.0%}) also indicates fragility."
        )

    return SensitivityResult(
        shipment_id=shipment.shipment_id,
        base_choice=base_choice,
        base_score_gap=round(base_gap, 4),
        perturbation_results=perturbations,
        stability=stability,
        stability_reason=reason,
        critical_thresholds=thresholds,
        monte_carlo=mc_result,
    )


def format_sensitivity_report(result: SensitivityResult) -> str:
    """Format a SensitivityResult as a human-readable text report.

    Args:
        result: The result from analyse_sensitivity().

    Returns:
        Multi-line formatted string.
    """
    lines: list[str] = []
    lines.append(f"[SENSITIVITY] Analysis - {result.shipment_id}")
    lines.append(f"   Base choice: {result.base_choice}")
    lines.append(f"   Stability:   {result.stability.upper()}")
    lines.append(f"   {result.stability_reason}")
    lines.append("")

    lines.append("   Perturbation Details:")
    lines.append(
        f"   {'Metric':<22s} {'Direction':<10s} {'New W':>6s}  "
        f"{'Choice':>10s} {'Changed?':>8s} {'Gap':>8s}"
    )
    lines.append("   " + "-" * 70)
    for p in result.perturbation_results:
        changed_str = "YES !!" if p.choice_changed else "no"
        lines.append(
            f"   {p.metric:<22s} {p.direction:<10s} {p.new_weight_value:>6.2f}  "
            f"{p.new_choice:>10s} {changed_str:>8s} {p.new_score_gap:>8.4f}"
        )

    if result.critical_thresholds:
        lines.append("")
        lines.append("   Critical Weight Thresholds (smallest flip delta):")
        lines.append(
            f"   {'Metric':<22s} {'Direction':<10s} {'Delta':>8s} "
            f"{'New W':>8s} {'New Choice':>12s}"
        )
        lines.append("   " + "-" * 66)
        for t in result.critical_thresholds:
            if t.delta is None:
                lines.append(
                    f"   {t.metric:<22s} {t.direction:<10s} "
                    f"{'none':>8s} {'—':>8s} {'—':>12s}"
                )
            else:
                lines.append(
                    f"   {t.metric:<22s} {t.direction:<10s} "
                    f"{t.delta:>8.2f} {t.new_weight:>8.2f} "
                    f"{t.new_choice:>12s}"
                )

    if result.monte_carlo is not None:
        mc = result.monte_carlo
        lines.append("")
        lines.append(
            f"   Monte Carlo delay uncertainty "
            f"({mc.n_trials} trials, +/-20% noise):"
        )
        lines.append(
            f"   Flip rate: {mc.flip_rate:.1%} | "
            f"Robust: {'yes' if mc.robust else 'NO'}"
        )
        counts = ", ".join(
            f"{rid}={cnt}" for rid, cnt in sorted(mc.choice_counts.items())
        )
        lines.append(f"   Choice counts: {counts}")

    return "\n".join(lines)
