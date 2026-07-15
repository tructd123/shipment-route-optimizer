"""Tests for batch evaluation utilities."""

from src.evaluation import evaluate_dataset, format_evaluation_report
from src.models import Leg, Route, Shipment


def _make_route(
    route_id: str,
    cost: float,
    time: float,
    delay: float = 0.1,
    congestion: float = 0.2,
    geopolitical: float = 0.1,
    archetype: str = "balanced",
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
        archetype=archetype,
    )


def test_evaluate_dataset_basic():
    s1 = Shipment(
        "S1", "A", "B", "general",
        [
            _make_route("R1", 100, 5, 0.01, 0.05, 0.02, "premium_safe"),
            _make_route("R2", 9000, 45, 0.5, 0.8, 0.9, "risky_shortcut"),
        ],
    )
    s2 = Shipment(
        "S2", "A", "C", "general",
        [
            _make_route("R3", 1000, 40, 0.3, 0.4, 0.3, "cheap_slow"),
            _make_route("R4", 8000, 8, 0.05, 0.1, 0.05, "fast_expensive"),
        ],
    )
    report = evaluate_dataset([s1, s2], profile="balanced")
    assert report.n_shipments == 2
    assert report.pareto_compliance == 1.0
    assert report.determinism_ok is True
    assert sum(report.stability_counts.values()) == 2
    text = format_evaluation_report(report)
    assert "EVALUATION" in text
    assert "Pareto" in text
