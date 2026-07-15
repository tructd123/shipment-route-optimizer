"""Scoring engine for multi-criteria route evaluation.

Provides:
    - Min-max normalization of route metrics
    - Weighted score calculation
    - Pareto front detection
    - Score breakdown for explainability
"""

from __future__ import annotations

from src.models import Route, ScoreBreakdown

# ── Default weight profiles ───────────────────────────────────────────────

WEIGHT_PROFILES: dict[str, dict[str, float]] = {
    "balanced": {
        "cost": 0.30,
        "transit_time": 0.25,
        "delay_prob": 0.20,
        "congestion_risk": 0.15,
        "geopolitical_risk": 0.10,
    },
    "cost_focused": {
        "cost": 0.50,
        "transit_time": 0.20,
        "delay_prob": 0.15,
        "congestion_risk": 0.10,
        "geopolitical_risk": 0.05,
    },
    "speed_focused": {
        "cost": 0.15,
        "transit_time": 0.45,
        "delay_prob": 0.20,
        "congestion_risk": 0.15,
        "geopolitical_risk": 0.05,
    },
    "safety_focused": {
        "cost": 0.15,
        "transit_time": 0.15,
        "delay_prob": 0.30,
        "congestion_risk": 0.20,
        "geopolitical_risk": 0.20,
    },
}

METRIC_KEYS = ["cost", "transit_time", "delay_prob", "congestion_risk", "geopolitical_risk"]


def validate_weights(weights: dict[str, float]) -> None:
    """Ensure weights cover all metrics and sum to ~1.0.

    Raises:
        ValueError: If keys are missing or weights don't sum to 1.0 (±0.01).
    """
    missing = set(METRIC_KEYS) - set(weights.keys())
    if missing:
        raise ValueError(f"Missing weight keys: {missing}")
    total = sum(weights[k] for k in METRIC_KEYS)
    if abs(total - 1.0) > 0.01:
        raise ValueError(
            f"Weights must sum to 1.0, got {total:.4f}. "
            f"Weights: {weights}"
        )


# ── Normalization ─────────────────────────────────────────────────────────

def compute_normalization_bounds(
    routes: list[Route],
) -> dict[str, tuple[float, float]]:
    """Compute (min, max) for each metric across a set of routes.

    Args:
        routes: List of routes to compute bounds over.

    Returns:
        Dict mapping metric name → (min_value, max_value).
    """
    bounds: dict[str, tuple[float, float]] = {}
    for key in METRIC_KEYS:
        values = [r.metrics[key] for r in routes]
        bounds[key] = (min(values), max(values))
    return bounds


def normalize_value(
    value: float,
    min_val: float,
    max_val: float,
) -> float:
    """Normalize a single value to [0, 1] via min-max scaling.

    If min == max (all values identical), returns 0.0 (no differentiation).

    Args:
        value: The raw value.
        min_val: Minimum observed value.
        max_val: Maximum observed value.

    Returns:
        Normalized value in [0, 1].
    """
    if max_val == min_val:
        return 0.0
    return (value - min_val) / (max_val - min_val)


# ── Score calculation ─────────────────────────────────────────────────────

def calculate_score_breakdown(
    route: Route,
    weights: dict[str, float],
    bounds: dict[str, tuple[float, float]],
) -> ScoreBreakdown:
    """Compute a full score breakdown for a single route.

    Args:
        route: The route to score.
        weights: Weight for each metric (must sum to 1.0).
        bounds: Normalization bounds from compute_normalization_bounds().

    Returns:
        A ScoreBreakdown with raw, normalized, weighted values and total.
    """
    validate_weights(weights)

    raw_values: dict[str, float] = {}
    normalized_values: dict[str, float] = {}
    weighted_contributions: dict[str, float] = {}

    metrics = route.metrics
    total_score = 0.0

    for key in METRIC_KEYS:
        raw = metrics[key]
        min_val, max_val = bounds[key]
        norm = normalize_value(raw, min_val, max_val)
        contrib = norm * weights[key]

        raw_values[key] = raw
        normalized_values[key] = round(norm, 4)
        weighted_contributions[key] = round(contrib, 4)
        total_score += contrib

    return ScoreBreakdown(
        raw_values=raw_values,
        normalized_values=normalized_values,
        weighted_contributions=weighted_contributions,
        total_score=round(total_score, 4),
    )


def score_routes(
    routes: list[Route],
    weights: dict[str, float],
) -> dict[str, ScoreBreakdown]:
    """Score all routes and return a dict of route_id → ScoreBreakdown.

    Args:
        routes: List of candidate routes.
        weights: Weight for each metric.

    Returns:
        Dict mapping route_id → ScoreBreakdown.
    """
    bounds = compute_normalization_bounds(routes)
    return {
        route.route_id: calculate_score_breakdown(route, weights, bounds)
        for route in routes
    }


# ── Pareto front detection ────────────────────────────────────────────────

def _dominates(a: Route, b: Route) -> bool:
    """Return True if route `a` Pareto-dominates route `b`.

    `a` dominates `b` iff:
        - a is <= b on ALL metrics, AND
        - a is strictly < b on AT LEAST ONE metric.

    All metrics are "lower is better".
    """
    a_metrics = a.metrics
    b_metrics = b.metrics
    at_least_one_strict = False
    for key in METRIC_KEYS:
        if a_metrics[key] > b_metrics[key]:
            return False
        if a_metrics[key] < b_metrics[key]:
            at_least_one_strict = True
    return at_least_one_strict


def find_pareto_front(routes: list[Route]) -> list[Route]:
    """Identify the Pareto-optimal (non-dominated) routes.

    A route is on the Pareto front if no other route in the set
    dominates it across all metrics simultaneously.

    Args:
        routes: List of candidate routes.

    Returns:
        List of non-dominated routes (the Pareto front).
    """
    pareto: list[Route] = []
    for candidate in routes:
        dominated = False
        for other in routes:
            if other.route_id == candidate.route_id:
                continue
            if _dominates(other, candidate):
                dominated = True
                break
        if not dominated:
            pareto.append(candidate)
    return pareto


# ── Best-route selection with deterministic tie-break ─────────────────────

def select_best_route_id(
    routes: list[Route],
    scores: dict[str, float],
) -> str:
    """Select the best route id using lowest score, then stable tie-breaks.

    When multiple routes share the same total score, prefer in order:
        1. Lower total cost
        2. Lower transit time
        3. Lower delay probability
        4. Lower congestion risk
        5. Lower geopolitical risk
        6. Lexicographically smaller route_id

    Args:
        routes: Candidate routes (must include every scored route_id).
        scores: Mapping of route_id → total weighted score.

    Returns:
        The selected route_id.

    Raises:
        ValueError: If ``scores`` is empty.
    """
    if not scores:
        raise ValueError("Cannot select a best route from empty scores.")

    route_by_id = {r.route_id: r for r in routes}

    def _sort_key(route_id: str) -> tuple:
        route = route_by_id[route_id]
        return (
            scores[route_id],
            route.total_cost,
            route.total_transit_time,
            route.avg_delay_prob,
            route.congestion_risk,
            route.geopolitical_risk,
            route_id,
        )

    return min(scores.keys(), key=_sort_key)
