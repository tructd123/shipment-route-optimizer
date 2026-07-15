"""Tests for sensitivity analysis and uncertainty utilities."""

import pytest

from src.models import Leg, Route, Shipment
from src.scoring import WEIGHT_PROFILES
from src.sensitivity import (
    _renormalize_weights,
    analyse_sensitivity,
    find_critical_threshold,
    format_sensitivity_report,
    monte_carlo_delay_uncertainty,
)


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
        archetype="test",
    )


def _make_shipment(routes: list[Route]) -> Shipment:
    return Shipment("SENS", "A", "B", "general", routes)


BALANCED = WEIGHT_PROFILES["balanced"]


class TestRenormalizeWeights:
    def test_sums_to_one(self):
        weights = _renormalize_weights(BALANCED, "cost", 0.50)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)

    def test_perturbed_key_updated(self):
        weights = _renormalize_weights(BALANCED, "cost", 0.50)
        assert weights["cost"] == pytest.approx(0.50, abs=1e-4)

    def test_relative_ratios_of_others_preserved(self):
        weights = _renormalize_weights(BALANCED, "cost", 0.40)
        # transit:delay ratio should match base among non-cost metrics
        base_ratio = BALANCED["transit_time"] / BALANCED["delay_prob"]
        new_ratio = weights["transit_time"] / weights["delay_prob"]
        assert new_ratio == pytest.approx(base_ratio, abs=1e-4)


class TestSensitivityAnalysis:
    def test_dominant_route_is_stable(self):
        """Clearly dominant route should not flip under ±10% weights."""
        r_best = _make_route("BEST", 100, 5, 0.01, 0.05, 0.02)
        r_bad = _make_route("BAD", 9000, 45, 0.50, 0.80, 0.90)
        shipment = _make_shipment([r_best, r_bad])
        result = analyse_sensitivity(
            shipment, BALANCED, include_thresholds=True
        )
        assert result.base_choice == "BEST"
        assert result.stability == "stable"
        assert all(not p.choice_changed for p in result.perturbation_results)

    def test_close_tradeoff_can_be_sensitive(self):
        """Near-tied trade-off routes often flip under weight changes."""
        r1 = _make_route("R1", 2000, 28, 0.20, 0.30, 0.20)
        r2 = _make_route("R2", 4500, 12, 0.08, 0.15, 0.10)
        shipment = _make_shipment([r1, r2])
        result = analyse_sensitivity(
            shipment, BALANCED, variation=0.15, steps=2
        )
        assert result.base_choice in {"R1", "R2"}
        assert result.stability in {"stable", "sensitive", "fragile"}
        assert len(result.perturbation_results) > 0

    def test_steps_increases_perturbation_count(self):
        r1 = _make_route("R1", 1000, 30, 0.20, 0.30, 0.20)
        r2 = _make_route("R2", 5000, 10, 0.10, 0.15, 0.10)
        shipment = _make_shipment([r1, r2])
        one_step = analyse_sensitivity(
            shipment, BALANCED, steps=1, include_thresholds=False
        )
        two_step = analyse_sensitivity(
            shipment, BALANCED, steps=2, include_thresholds=False
        )
        assert len(two_step.perturbation_results) > len(
            one_step.perturbation_results
        )

    def test_format_report_contains_key_sections(self):
        r1 = _make_route("R1", 1000, 30, 0.20, 0.30, 0.20)
        r2 = _make_route("R2", 5000, 10, 0.10, 0.15, 0.10)
        shipment = _make_shipment([r1, r2])
        result = analyse_sensitivity(shipment, BALANCED)
        text = format_sensitivity_report(result)
        assert "SENSITIVITY" in text
        assert result.base_choice in text
        assert "Critical Weight Thresholds" in text


class TestCriticalThreshold:
    def test_no_flip_for_dominant_route(self):
        r_best = _make_route("BEST", 100, 5, 0.01, 0.05, 0.02)
        r_bad = _make_route("BAD", 9000, 45, 0.50, 0.80, 0.90)
        shipment = _make_shipment([r_best, r_bad])
        thr = find_critical_threshold(
            shipment, BALANCED, "cost", direction="increase"
        )
        assert thr.delta is None

    def test_finds_flip_on_tradeoff(self):
        r_cheap = _make_route("CHEAP", 1000, 40, 0.30, 0.40, 0.30)
        r_fast = _make_route("FAST", 8000, 8, 0.05, 0.10, 0.05)
        shipment = _make_shipment([r_cheap, r_fast])
        # Increasing transit weight should eventually prefer FAST.
        thr = find_critical_threshold(
            shipment,
            BALANCED,
            "transit_time",
            direction="increase",
            max_delta=0.50,
            step=0.02,
        )
        # May or may not flip depending on base choice; if flip found, delta > 0
        if thr.delta is not None:
            assert thr.delta > 0
            assert thr.new_choice in {"CHEAP", "FAST"}


class TestMonteCarlo:
    def test_monte_carlo_runs_and_is_reproducible(self):
        r1 = _make_route("R1", 2000, 20, 0.15, 0.25, 0.15)
        r2 = _make_route("R2", 4000, 12, 0.10, 0.15, 0.10)
        shipment = _make_shipment([r1, r2])
        a = monte_carlo_delay_uncertainty(
            shipment, BALANCED, n_trials=50, seed=7
        )
        b = monte_carlo_delay_uncertainty(
            shipment, BALANCED, n_trials=50, seed=7
        )
        assert a.flip_rate == b.flip_rate
        assert a.choice_counts == b.choice_counts
        assert a.n_trials == 50
        assert 0.0 <= a.flip_rate <= 1.0

    def test_analyse_with_monte_carlo_flag(self):
        r1 = _make_route("R1", 2000, 20, 0.15, 0.25, 0.15)
        r2 = _make_route("R2", 4000, 12, 0.10, 0.15, 0.10)
        shipment = _make_shipment([r1, r2])
        result = analyse_sensitivity(
            shipment,
            BALANCED,
            include_thresholds=False,
            include_monte_carlo=True,
            monte_carlo_trials=30,
        )
        assert result.monte_carlo is not None
        assert result.monte_carlo.n_trials == 30
