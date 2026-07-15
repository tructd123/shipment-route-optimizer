"""Tests for the route recommender."""

import pytest

from src.models import Leg, Route, Shipment
from src.recommender import RouteRecommender
from src.scoring import WEIGHT_PROFILES


# ── Helpers ───────────────────────────────────────────────────────────────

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


def _make_shipment(routes: list[Route]) -> Shipment:
    return Shipment(
        shipment_id="TEST",
        origin="A",
        destination="B",
        cargo_type="general",
        routes=routes,
    )


# ── Tests ─────────────────────────────────────────────────────────────────

class TestRouteRecommender:
    def test_recommends_dominant_route(self):
        """A route that is best on all metrics should always be chosen."""
        r_best = _make_route("BEST", 100, 5, 0.01, 0.05, 0.02)
        r_bad = _make_route("BAD", 9000, 45, 0.50, 0.80, 0.90)
        shipment = _make_shipment([r_best, r_bad])
        rec = RouteRecommender().recommend(shipment)
        assert rec.chosen_route.route_id == "BEST"

    def test_cost_profile_chooses_cheapest(self):
        """With cost-focused profile, the cheapest route should win."""
        r_cheap = _make_route("CHEAP", 1000, 40, 0.30, 0.40, 0.30)
        r_fast = _make_route("FAST", 8000, 8, 0.05, 0.10, 0.05)
        shipment = _make_shipment([r_cheap, r_fast])
        rec = RouteRecommender(profile="cost_focused").recommend(shipment)
        assert rec.chosen_route.route_id == "CHEAP"

    def test_speed_profile_chooses_fastest(self):
        """With speed-focused profile, the fastest route should win."""
        r_cheap = _make_route("CHEAP", 1000, 40, 0.30, 0.40, 0.30)
        r_fast = _make_route("FAST", 8000, 8, 0.05, 0.10, 0.05)
        shipment = _make_shipment([r_cheap, r_fast])
        rec = RouteRecommender(profile="speed_focused").recommend(shipment)
        assert rec.chosen_route.route_id == "FAST"

    def test_different_profiles_can_give_different_results(self):
        """For routes with trade-offs, different profiles may choose differently."""
        r1 = _make_route("R1", 1000, 30, 0.10, 0.20, 0.10)
        r2 = _make_route("R2", 5000, 10, 0.05, 0.10, 0.05)
        shipment = _make_shipment([r1, r2])
        rec_cost = RouteRecommender(profile="cost_focused").recommend(shipment)
        rec_speed = RouteRecommender(profile="speed_focused").recommend(shipment)
        assert rec_cost.chosen_route.route_id == "R1"
        assert rec_speed.chosen_route.route_id == "R2"

    def test_recommendation_has_explanation(self):
        """Recommendation should include a non-empty explanation."""
        r1 = _make_route("R1", 2000, 15, 0.10, 0.20, 0.10)
        r2 = _make_route("R2", 4000, 25, 0.20, 0.40, 0.30)
        shipment = _make_shipment([r1, r2])
        rec = RouteRecommender().recommend(shipment)
        assert len(rec.explanation) > 50
        assert rec.chosen_route.route_id in rec.explanation

    def test_pareto_front_ids_populated(self):
        """Recommendation should include Pareto front info."""
        r1 = _make_route("R1", 100, 20, 0.10, 0.20, 0.10)
        r2 = _make_route("R2", 500, 5, 0.10, 0.20, 0.10)
        shipment = _make_shipment([r1, r2])
        rec = RouteRecommender().recommend(shipment)
        assert len(rec.pareto_front_ids) >= 1

    def test_all_scores_populated(self):
        """All routes should have scores in the recommendation."""
        r1 = _make_route("R1", 2000, 15, 0.10, 0.20, 0.10)
        r2 = _make_route("R2", 4000, 25, 0.20, 0.40, 0.30)
        r3 = _make_route("R3", 3000, 20, 0.15, 0.30, 0.20)
        shipment = _make_shipment([r1, r2, r3])
        rec = RouteRecommender().recommend(shipment)
        assert set(rec.all_scores.keys()) == {"R1", "R2", "R3"}

    def test_empty_routes_raises(self):
        """Should raise if shipment has no routes."""
        shipment = _make_shipment([])
        with pytest.raises(ValueError, match="no routes"):
            RouteRecommender().recommend(shipment)

    def test_invalid_profile_raises(self):
        with pytest.raises(ValueError, match="Unknown profile"):
            RouteRecommender(profile="nonexistent")

    def test_recommend_all(self):
        """recommend_all should return one Recommendation per shipment."""
        s1 = _make_shipment([_make_route("R1", 1000, 10, 0.1, 0.2, 0.1)])
        s2 = _make_shipment([_make_route("R2", 2000, 20, 0.2, 0.3, 0.2)])
        s2.shipment_id = "TEST2"
        recs = RouteRecommender().recommend_all([s1, s2])
        assert len(recs) == 2

    def test_tie_break_is_deterministic(self):
        """Fully identical routes → stable choice via lexicographic route_id."""
        r_b = _make_route("B", 3000, 20, 0.15, 0.25, 0.15)
        r_a = _make_route("A", 3000, 20, 0.15, 0.25, 0.15)
        shipment = _make_shipment([r_b, r_a])
        rec = RouteRecommender().recommend(shipment)
        assert rec.chosen_route.route_id == "A"
