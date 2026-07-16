"""Data models for the Shipment Route Optimization & Recommendation System shipment route optimization system.

Defines the core domain objects: Leg, Route, Shipment, and Recommendation.
All models use dataclasses for clean structure and support JSON serialization.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Leg:
    """A single segment (leg) within a shipping route.

    Attributes:
        origin: Starting hub/port for this leg.
        destination: Ending hub/port for this leg.
        mode: Transport mode — one of "sea", "air", "road", "rail".
        cost: Cost for this leg in USD.
        transit_time: Duration of this leg in days.
        delay_prob: Probability of delay on this leg, in [0, 1].
    """

    origin: str
    destination: str
    mode: str
    cost: float
    transit_time: float
    delay_prob: float

    def __post_init__(self) -> None:
        if self.mode not in ("sea", "air", "road", "rail"):
            raise ValueError(
                f"Invalid transport mode '{self.mode}'. "
                "Must be one of: sea, air, road, rail."
            )
        if not 0.0 <= self.delay_prob <= 1.0:
            raise ValueError(
                f"delay_prob must be in [0, 1], got {self.delay_prob}"
            )


@dataclass
class Route:
    """A complete shipping route from origin to destination.

    Consists of one or more legs and carries aggregated metrics
    for scoring and comparison.

    Attributes:
        route_id: Unique identifier for this route.
        legs: Ordered list of legs forming the route.
        total_cost: Sum of costs across all legs (USD).
        total_transit_time: Sum of transit times across all legs (days).
        avg_delay_prob: Average delay probability across legs, in [0, 1].
        congestion_risk: Congestion risk indicator, in [0, 1].
        geopolitical_risk: Geopolitical risk indicator, in [0, 1].
        archetype: Trade-off archetype label used when generating the route
            (e.g. ``cheap_slow``, ``fast_expensive``). Empty if unknown.
    """

    route_id: str
    legs: list[Leg]
    total_cost: float
    total_transit_time: float
    avg_delay_prob: float
    congestion_risk: float
    geopolitical_risk: float
    archetype: str = ""

    @property
    def summary_hub_path(self) -> str:
        """Return a human-readable path string, e.g. 'Shanghai → Singapore → Rotterdam'."""
        if not self.legs:
            return ""
        hubs = [self.legs[0].origin]
        for leg in self.legs:
            hubs.append(leg.destination)
        return " → ".join(hubs)

    @property
    def metrics(self) -> dict[str, float]:
        """Return all scorable metrics as a dict."""
        return {
            "cost": self.total_cost,
            "transit_time": self.total_transit_time,
            "delay_prob": self.avg_delay_prob,
            "congestion_risk": self.congestion_risk,
            "geopolitical_risk": self.geopolitical_risk,
        }


@dataclass
class Shipment:
    """A shipment request with multiple route options.

    Attributes:
        shipment_id: Unique identifier for the shipment.
        origin: Origin city/port.
        destination: Destination city/port.
        cargo_type: Type of cargo (e.g., "electronics", "perishable").
        routes: List of candidate routes for this shipment.
    """

    shipment_id: str
    origin: str
    destination: str
    cargo_type: str
    routes: list[Route]


@dataclass
class ScoreBreakdown:
    """Detailed breakdown of how a route's score was computed.

    Attributes:
        raw_values: Original metric values.
        normalized_values: Metrics after min-max normalization to [0, 1].
        weighted_contributions: Each metric's weighted contribution to the final score.
        total_score: The final aggregated score (lower is better).
    """

    raw_values: dict[str, float]
    normalized_values: dict[str, float]
    weighted_contributions: dict[str, float]
    total_score: float


@dataclass
class Recommendation:
    """The output of the recommendation engine.

    Attributes:
        shipment_id: Which shipment this recommendation is for.
        chosen_route: The recommended Route object.
        chosen_score: The final weighted score of the chosen route.
        all_scores: Mapping of route_id → total score for every candidate.
        all_breakdowns: Mapping of route_id → ScoreBreakdown for every candidate.
        pareto_front_ids: List of route_ids that lie on the Pareto front.
        explanation: Human-readable explanation of the recommendation.
        weights_used: The weight profile used for scoring.
    """

    shipment_id: str
    chosen_route: Route
    chosen_score: float
    all_scores: dict[str, float]
    all_breakdowns: dict[str, ScoreBreakdown]
    pareto_front_ids: list[str]
    explanation: str
    weights_used: dict[str, float]


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def shipment_to_dict(shipment: Shipment) -> dict[str, Any]:
    """Convert a Shipment (with nested Routes and Legs) to a plain dict."""
    return asdict(shipment)


def shipment_from_dict(data: dict[str, Any]) -> Shipment:
    """Reconstruct a Shipment from a plain dict (e.g., loaded from JSON)."""
    routes = []
    for route_data in data["routes"]:
        legs = [Leg(**leg) for leg in route_data["legs"]]
        route = Route(
            route_id=route_data["route_id"],
            legs=legs,
            total_cost=route_data["total_cost"],
            total_transit_time=route_data["total_transit_time"],
            avg_delay_prob=route_data["avg_delay_prob"],
            congestion_risk=route_data["congestion_risk"],
            geopolitical_risk=route_data["geopolitical_risk"],
            archetype=route_data.get("archetype", ""),
        )
        routes.append(route)
    return Shipment(
        shipment_id=data["shipment_id"],
        origin=data["origin"],
        destination=data["destination"],
        cargo_type=data["cargo_type"],
        routes=routes,
    )


def load_shipments(path: str) -> list[Shipment]:
    """Load a list of Shipments from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [shipment_from_dict(s) for s in raw]


def save_shipments(shipments: list[Shipment], path: str) -> None:
    """Save a list of Shipments to a JSON file."""
    data = [shipment_to_dict(s) for s in shipments]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
