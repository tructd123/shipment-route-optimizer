"""Tests for the explanation generator."""

import pytest

from src.models import Leg, Route, ScoreBreakdown
from src.explainer import RouteExplainer
from src.scoring import score_routes, find_pareto_front


# ── Helpers ───────────────────────────────────────────────────────────────

BALANCED_WEIGHTS = {
    "cost": 0.30,
    "transit_time": 0.25,
    "delay_prob": 0.20,
    "congestion_risk": 0.15,
    "geopolitical_risk": 0.10,
}


def _make_route(
    route_id: str,
    cost: float,
    time: float,
    delay: float,
    congestion: float,
    geopolitical: float,
) -> Route:
    leg = Leg("A", "B", "sea", cost, time, delay)
    return Route(
        route_id=route_id,
        legs=[leg],
        total_cost=cost,
        total_transit_time=time,
        avg_delay_prob=delay,
        congestion_risk=congestion,
        geopolitical_risk=geopolitical,
    )


# ── Tests ─────────────────────────────────────────────────────────────────

class TestRouteExplainer:
    def setup_method(self):
        self.explainer = RouteExplainer()
        self.r1 = _make_route("R1", 2000, 15, 0.10, 0.20, 0.10)
        self.r2 = _make_route("R2", 5000, 8, 0.05, 0.10, 0.05)
        self.r3 = _make_route("R3", 1500, 30, 0.40, 0.60, 0.70)
        self.routes = [self.r1, self.r2, self.r3]

    def _generate_explanation(self, chosen_idx: int = 0) -> str:
        """Score routes and generate explanation for the chosen route."""
        breakdowns = score_routes(self.routes, BALANCED_WEIGHTS)
        scores = {rid: bd.total_score for rid, bd in breakdowns.items()}
        pareto = find_pareto_front(self.routes)
        pareto_ids = [r.route_id for r in pareto]
        chosen = self.routes[chosen_idx]
        alternatives = [r for r in self.routes if r.route_id != chosen.route_id]

        return self.explainer.explain(
            chosen=chosen,
            alternatives=alternatives,
            scores=scores,
            breakdowns=breakdowns,
            weights=BALANCED_WEIGHTS,
            pareto_front_ids=pareto_ids,
            shipment_origin="Shanghai",
            shipment_destination="Rotterdam",
        )

    def test_explanation_contains_route_id(self):
        text = self._generate_explanation(0)
        assert "R1" in text

    def test_explanation_contains_origin_destination(self):
        text = self._generate_explanation(0)
        assert "Shanghai" in text
        assert "Rotterdam" in text

    def test_explanation_contains_score_breakdown(self):
        text = self._generate_explanation(0)
        assert "Score Breakdown" in text or "SCORE BREAKDOWN" in text
        assert "Cost" in text
        assert "Transit Time" in text

    def test_explanation_contains_runner_up(self):
        text = self._generate_explanation(0)
        assert "Runner-up" in text or "RUNNER-UP" in text

    def test_explanation_warns_about_high_risk(self):
        """R3 has high congestion (0.60) and geopolitical (0.70) risk."""
        text = self._generate_explanation(0)
        assert "R3" in text
        # Should mention high risk
        assert "risk" in text.lower() or "ALERT" in text

    def test_explanation_mentions_pareto(self):
        text = self._generate_explanation(0)
        assert "Pareto" in text or "pareto" in text or "dominated" in text.lower()

    def test_explanation_is_substantial(self):
        """Explanation should be detailed enough to be useful."""
        text = self._generate_explanation(0)
        assert len(text) > 200  # at least a few paragraphs

    def test_explanation_with_two_routes(self):
        """Should work with only 2 routes."""
        self.routes = [self.r1, self.r2]
        text = self._generate_explanation(0)
        assert "R1" in text
        assert "R2" in text
