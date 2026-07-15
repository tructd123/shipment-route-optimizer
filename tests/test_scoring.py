"""Tests for the scoring engine."""

import pytest

from src.models import Leg, Route
from src.scoring import (
    METRIC_KEYS,
    calculate_score_breakdown,
    compute_normalization_bounds,
    find_pareto_front,
    normalize_value,
    score_routes,
    select_best_route_id,
    validate_weights,
)


# ── Fixtures ──────────────────────────────────────────────────────────────

def _make_route(
    route_id: str,
    cost: float,
    time: float,
    delay: float,
    congestion: float,
    geopolitical: float,
) -> Route:
    """Helper to create a Route with a single dummy leg."""
    leg = Leg(
        origin="A",
        destination="B",
        mode="sea",
        cost=cost,
        transit_time=time,
        delay_prob=delay,
    )
    return Route(
        route_id=route_id,
        legs=[leg],
        total_cost=cost,
        total_transit_time=time,
        avg_delay_prob=delay,
        congestion_risk=congestion,
        geopolitical_risk=geopolitical,
    )


BALANCED_WEIGHTS = {
    "cost": 0.30,
    "transit_time": 0.25,
    "delay_prob": 0.20,
    "congestion_risk": 0.15,
    "geopolitical_risk": 0.10,
}


# ── Normalization tests ──────────────────────────────────────────────────

class TestNormalization:
    def test_basic_normalize(self):
        assert normalize_value(5, 0, 10) == 0.5

    def test_min_normalizes_to_zero(self):
        assert normalize_value(0, 0, 10) == 0.0

    def test_max_normalizes_to_one(self):
        assert normalize_value(10, 0, 10) == 1.0

    def test_equal_min_max_returns_zero(self):
        """When all values are identical, normalization returns 0."""
        assert normalize_value(5, 5, 5) == 0.0

    def test_compute_bounds(self):
        r1 = _make_route("R1", 1000, 10, 0.1, 0.2, 0.3)
        r2 = _make_route("R2", 2000, 20, 0.2, 0.4, 0.5)
        bounds = compute_normalization_bounds([r1, r2])
        assert bounds["cost"] == (1000, 2000)
        assert bounds["transit_time"] == (10, 20)


# ── Weight validation tests ──────────────────────────────────────────────

class TestWeightValidation:
    def test_valid_weights(self):
        validate_weights(BALANCED_WEIGHTS)  # should not raise

    def test_missing_key_raises(self):
        bad = {k: v for k, v in BALANCED_WEIGHTS.items() if k != "cost"}
        with pytest.raises(ValueError, match="Missing weight keys"):
            validate_weights(bad)

    def test_wrong_sum_raises(self):
        bad = {k: 0.5 for k in METRIC_KEYS}
        with pytest.raises(ValueError, match="sum to 1.0"):
            validate_weights(bad)


# ── Score calculation tests ──────────────────────────────────────────────

class TestScoreCalculation:
    def test_best_route_gets_zero(self):
        """A route that is best on ALL metrics should score 0.0."""
        r_best = _make_route("BEST", 100, 5, 0.01, 0.05, 0.02)
        r_bad = _make_route("BAD", 9000, 45, 0.50, 0.80, 0.90)
        breakdowns = score_routes([r_best, r_bad], BALANCED_WEIGHTS)
        assert breakdowns["BEST"].total_score == 0.0
        assert breakdowns["BAD"].total_score == pytest.approx(1.0, abs=0.01)

    def test_worst_route_gets_one(self):
        """A route that is worst on ALL metrics should score ~1.0."""
        r_best = _make_route("BEST", 100, 5, 0.01, 0.05, 0.02)
        r_bad = _make_route("BAD", 9000, 45, 0.50, 0.80, 0.90)
        breakdowns = score_routes([r_best, r_bad], BALANCED_WEIGHTS)
        assert breakdowns["BAD"].total_score == pytest.approx(1.0, abs=0.01)

    def test_score_changes_with_weights(self):
        """Different weights should produce different winners.

        Note: if two routes are pure opposites on *all* metrics and cost
        weight equals the sum of the remaining weights, scores can tie
        (0.5 vs 0.5). Keep secondary metrics equal so only cost vs time
        drives the decision.
        """
        r1 = _make_route("R1", 1000, 40, 0.10, 0.20, 0.10)  # cheap, slow
        r2 = _make_route("R2", 8000, 8, 0.10, 0.20, 0.10)   # expensive, fast

        cost_weights = {
            "cost": 0.50, "transit_time": 0.20,
            "delay_prob": 0.15, "congestion_risk": 0.10,
            "geopolitical_risk": 0.05,
        }
        speed_weights = {
            "cost": 0.15, "transit_time": 0.45,
            "delay_prob": 0.20, "congestion_risk": 0.15,
            "geopolitical_risk": 0.05,
        }

        cost_scores = score_routes([r1, r2], cost_weights)
        speed_scores = score_routes([r1, r2], speed_weights)

        # With cost weights, R1 (cheaper) should win.
        assert cost_scores["R1"].total_score < cost_scores["R2"].total_score
        # With speed weights, R2 (faster) should win.
        assert speed_scores["R2"].total_score < speed_scores["R1"].total_score

    def test_single_route_scores_zero(self):
        """With only one route, all normalized values are 0, so score = 0."""
        r1 = _make_route("R1", 3000, 20, 0.15, 0.30, 0.20)
        breakdowns = score_routes([r1], BALANCED_WEIGHTS)
        assert breakdowns["R1"].total_score == 0.0

    def test_breakdown_components_sum_to_total(self):
        r1 = _make_route("R1", 2000, 15, 0.10, 0.20, 0.10)
        r2 = _make_route("R2", 5000, 25, 0.30, 0.50, 0.40)
        breakdowns = score_routes([r1, r2], BALANCED_WEIGHTS)
        for bd in breakdowns.values():
            component_sum = sum(bd.weighted_contributions.values())
            assert component_sum == pytest.approx(bd.total_score, abs=0.001)


# ── Pareto front tests ───────────────────────────────────────────────────

class TestParetoFront:
    def test_dominant_route_is_on_front(self):
        """A route that dominates all others should be on the Pareto front."""
        r_dom = _make_route("DOM", 100, 5, 0.01, 0.05, 0.02)
        r1 = _make_route("R1", 200, 10, 0.10, 0.20, 0.10)
        r2 = _make_route("R2", 300, 15, 0.15, 0.30, 0.20)
        front = find_pareto_front([r_dom, r1, r2])
        front_ids = [r.route_id for r in front]
        assert "DOM" in front_ids

    def test_dominated_route_not_on_front(self):
        """A route dominated by another should NOT be on the Pareto front."""
        r_dom = _make_route("DOM", 100, 5, 0.01, 0.05, 0.02)
        r_dominated = _make_route("WEAK", 200, 10, 0.10, 0.20, 0.10)
        front = find_pareto_front([r_dom, r_dominated])
        front_ids = [r.route_id for r in front]
        assert "DOM" in front_ids
        assert "WEAK" not in front_ids

    def test_non_dominated_routes_both_on_front(self):
        """Two routes that don't dominate each other are both on the front."""
        r1 = _make_route("R1", 100, 20, 0.10, 0.20, 0.10)  # cheaper, slower
        r2 = _make_route("R2", 500, 5, 0.10, 0.20, 0.10)   # faster, costlier
        front = find_pareto_front([r1, r2])
        front_ids = [r.route_id for r in front]
        assert "R1" in front_ids
        assert "R2" in front_ids

    def test_single_route_is_on_front(self):
        r1 = _make_route("R1", 3000, 20, 0.15, 0.30, 0.20)
        front = find_pareto_front([r1])
        assert len(front) == 1


# ── Tie-break selection tests ─────────────────────────────────────────────

class TestSelectBestRoute:
    def test_lowest_score_wins(self):
        r1 = _make_route("R1", 2000, 15, 0.10, 0.20, 0.10)
        r2 = _make_route("R2", 4000, 25, 0.20, 0.40, 0.30)
        scores = {"R1": 0.2, "R2": 0.5}
        assert select_best_route_id([r1, r2], scores) == "R1"

    def test_tie_prefers_lower_cost(self):
        """Equal scores → prefer cheaper route."""
        r_expensive = _make_route("EXP", 5000, 10, 0.10, 0.10, 0.10)
        r_cheap = _make_route("CHP", 1000, 10, 0.10, 0.10, 0.10)
        scores = {"EXP": 0.4, "CHP": 0.4}
        assert select_best_route_id([r_expensive, r_cheap], scores) == "CHP"

    def test_tie_prefers_lexicographic_route_id(self):
        """Fully identical metrics + score → smaller route_id."""
        r_b = _make_route("B", 1000, 10, 0.10, 0.10, 0.10)
        r_a = _make_route("A", 1000, 10, 0.10, 0.10, 0.10)
        scores = {"B": 0.3, "A": 0.3}
        assert select_best_route_id([r_b, r_a], scores) == "A"

    def test_empty_scores_raises(self):
        with pytest.raises(ValueError, match="empty"):
            select_best_route_id([], {})
