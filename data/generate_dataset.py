"""Synthetic dataset generator for Shipment Route Optimization & Recommendation System.

Generates 30 shipments with 3–5 route options each, covering realistic
trade-off scenarios between cost, transit time, and risk.

Trade-off archetypes injected per route:
    - cheap_slow:      Low cost, high transit time, moderate risk
    - fast_expensive:  High cost, low transit time, low risk
    - balanced:        Moderate across all metrics
    - risky_shortcut:  Low cost, low time, HIGH risk
    - premium_safe:    High cost, moderate time, very low risk
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

# Allow running as a script from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import Leg, Route, Shipment, shipment_to_dict

# ── Seed for reproducibility ──────────────────────────────────────────────
SEED = 42
random.seed(SEED)

# ── Realistic shipping corridors ──────────────────────────────────────────
CORRIDORS: list[dict] = [
    {"origin": "Shanghai", "destination": "Rotterdam", "cargo": "electronics",
     "hubs": [["Singapore", "Suez Canal"], ["Busan", "Suez Canal"], ["Hong Kong", "Cape of Good Hope"], ["Colombo", "Piraeus"]]},
    {"origin": "Mumbai", "destination": "New York", "cargo": "textiles",
     "hubs": [["Colombo", "Suez Canal", "Algeciras"], ["Jebel Ali", "Gibraltar"], ["Singapore", "Cape of Good Hope"], ["Mundra", "Suez Canal", "Valencia"]]},
    {"origin": "Sao Paulo", "destination": "Hamburg", "cargo": "agricultural",
     "hubs": [["Santos", "Las Palmas"], ["Buenos Aires", "Dakar"], ["Itajai", "Lisbon"], ["Paranagua", "Tanger Med"]]},
    {"origin": "Los Angeles", "destination": "Tokyo", "cargo": "machinery",
     "hubs": [["Honolulu"], ["Vancouver", "Busan"], ["Long Beach", "Yokohama"], ["Seattle", "Kobe"]]},
    {"origin": "Dubai", "destination": "London", "cargo": "luxury_goods",
     "hubs": [["Jebel Ali", "Piraeus", "Felixstowe"], ["Salalah", "Algeciras", "Southampton"], ["Jeddah", "Genoa"], ["Muscat", "Suez Canal", "Antwerp"]]},
    {"origin": "Ho Chi Minh City", "destination": "Los Angeles", "cargo": "garments",
     "hubs": [["Singapore", "Busan"], ["Hong Kong", "Yokohama"], ["Cai Mep", "Kaohsiung"], ["Laem Chabang", "Shanghai"]]},
    {"origin": "Sydney", "destination": "Dubai", "cargo": "raw_materials",
     "hubs": [["Melbourne", "Singapore"], ["Brisbane", "Colombo"], ["Fremantle", "Jebel Ali"], ["Port Kelang"]]},
    {"origin": "Busan", "destination": "Felixstowe", "cargo": "auto_parts",
     "hubs": [["Shanghai", "Singapore", "Suez Canal"], ["Yokohama", "Colombo", "Piraeus"], ["Ningbo", "Port Said"], ["Kaohsiung", "Tanjung Pelepas", "Jeddah"]]},
    {"origin": "Chennai", "destination": "Mombasa", "cargo": "pharmaceuticals",
     "hubs": [["Colombo"], ["Tuticorin", "Salalah"], ["Visakhapatnam"], ["Mundra", "Jebel Ali"]]},
    {"origin": "Shenzhen", "destination": "Vancouver", "cargo": "consumer_electronics",
     "hubs": [["Busan"], ["Kaohsiung", "Yokohama"], ["Hong Kong"], ["Xiamen", "Shanghai"]]},
]

# ── Archetype definitions ─────────────────────────────────────────────────
# Each archetype defines base ranges for metrics.  Actual values are
# jittered within these ranges to add realism.

ARCHETYPES = {
    "cheap_slow": {
        "cost_range": (1800, 3200),
        "time_range": (30, 45),
        "delay_range": (0.15, 0.35),
        "congestion_range": (0.25, 0.50),
        "geopolitical_range": (0.10, 0.35),
    },
    "fast_expensive": {
        "cost_range": (5500, 9000),
        "time_range": (8, 18),
        "delay_range": (0.05, 0.15),
        "congestion_range": (0.10, 0.30),
        "geopolitical_range": (0.05, 0.20),
    },
    "balanced": {
        "cost_range": (3000, 5500),
        "time_range": (18, 30),
        "delay_range": (0.10, 0.25),
        "congestion_range": (0.15, 0.40),
        "geopolitical_range": (0.10, 0.25),
    },
    "risky_shortcut": {
        "cost_range": (2000, 3500),
        "time_range": (12, 22),
        "delay_range": (0.30, 0.55),
        "congestion_range": (0.45, 0.75),
        "geopolitical_range": (0.50, 0.85),
    },
    "premium_safe": {
        "cost_range": (6000, 10000),
        "time_range": (15, 28),
        "delay_range": (0.03, 0.10),
        "congestion_range": (0.05, 0.20),
        "geopolitical_range": (0.02, 0.10),
    },
}

ARCHETYPE_NAMES = list(ARCHETYPES.keys())

# ── Transport modes by leg distance (heuristic) ──────────────────────────
MODES = ["sea", "air", "road", "rail"]


def _rand(lo: float, hi: float) -> float:
    """Uniformly sample a float in [lo, hi], rounded to 2 decimals."""
    return round(random.uniform(lo, hi), 2)


def _choose_mode(archetype_name: str, is_long_haul: bool) -> str:
    """Pick a transport mode consistent with corridor length and archetype.

    Long-haul international corridors are mostly sea; air appears more often
    for speed-focused archetypes; road/rail remain last-mile style options.
    """
    if archetype_name == "fast_expensive":
        weights = [0.35, 0.45, 0.10, 0.10]  # more air
    elif archetype_name == "cheap_slow":
        weights = [0.80, 0.02, 0.10, 0.08]  # almost always sea
    elif is_long_haul:
        weights = [0.70, 0.10, 0.10, 0.10]
    else:
        weights = [0.50, 0.15, 0.20, 0.15]
    return random.choices(MODES, weights=weights, k=1)[0]


def _generate_legs(
    origin: str,
    destination: str,
    hubs: list[str],
    archetype: dict,
    archetype_name: str,
) -> list[Leg]:
    """Generate legs along the hub chain for a single route."""
    chain = [origin] + hubs + [destination]
    n_legs = len(chain) - 1
    is_long_haul = n_legs >= 2

    # Distribute total cost and time across legs.
    total_cost = _rand(*archetype["cost_range"])
    total_time = _rand(*archetype["time_range"])

    # Random splits that sum to 1
    cost_splits = [random.random() for _ in range(n_legs)]
    time_splits = [random.random() for _ in range(n_legs)]
    cost_sum = sum(cost_splits)
    time_sum = sum(time_splits)

    legs: list[Leg] = []
    for i in range(n_legs):
        leg_cost = round(total_cost * cost_splits[i] / cost_sum, 2)
        leg_time = round(total_time * time_splits[i] / time_sum, 1)
        leg_delay = _rand(*archetype["delay_range"])
        mode = _choose_mode(archetype_name, is_long_haul)
        legs.append(Leg(
            origin=chain[i],
            destination=chain[i + 1],
            mode=mode,
            cost=leg_cost,
            transit_time=max(0.5, leg_time),  # at least half a day
            delay_prob=leg_delay,
        ))
    return legs


def _generate_route(
    route_id: str,
    origin: str,
    destination: str,
    hubs: list[str],
    archetype_name: str,
) -> Route:
    """Generate a single route from an archetype."""
    arch = ARCHETYPES[archetype_name]
    legs = _generate_legs(origin, destination, hubs, arch, archetype_name)

    return Route(
        route_id=route_id,
        legs=legs,
        total_cost=round(sum(l.cost for l in legs), 2),
        total_transit_time=round(sum(l.transit_time for l in legs), 1),
        avg_delay_prob=round(sum(l.delay_prob for l in legs) / len(legs), 3),
        congestion_risk=_rand(*arch["congestion_range"]),
        geopolitical_risk=_rand(*arch["geopolitical_range"]),
        archetype=archetype_name,
    )


def generate_dataset(n_shipments: int = 30) -> list[Shipment]:
    """Generate the full synthetic dataset.

    Each shipment is assigned a random corridor.  Routes are generated
    from a mix of archetypes to ensure meaningful trade-offs.

    Args:
        n_shipments: Number of shipments to generate.

    Returns:
        A list of Shipment objects.
    """
    shipments: list[Shipment] = []

    for i in range(n_shipments):
        corridor = CORRIDORS[i % len(CORRIDORS)]

        # Each shipment gets 3–5 routes with different archetypes.
        n_routes = random.randint(3, 5)

        # Always include at least one of each extreme to create trade-offs.
        chosen_archetypes = ["cheap_slow", "fast_expensive", "balanced"]
        while len(chosen_archetypes) < n_routes:
            chosen_archetypes.append(random.choice(ARCHETYPE_NAMES))
        random.shuffle(chosen_archetypes)

        # Select hub chains for each route (cycle through available hubs).
        hub_options = corridor["hubs"]

        routes: list[Route] = []
        for j in range(n_routes):
            route_id = f"R{i+1:03d}_{j+1}"
            hubs = hub_options[j % len(hub_options)]
            archetype_name = chosen_archetypes[j]
            route = _generate_route(
                route_id=route_id,
                origin=corridor["origin"],
                destination=corridor["destination"],
                hubs=hubs,
                archetype_name=archetype_name,
            )
            routes.append(route)

        shipment = Shipment(
            shipment_id=f"S{i+1:03d}",
            origin=corridor["origin"],
            destination=corridor["destination"],
            cargo_type=corridor["cargo"],
            routes=routes,
        )
        shipments.append(shipment)

    return shipments


def main() -> None:
    """Generate dataset and save to data/shipments.json."""
    shipments = generate_dataset(30)

    # Ensure output directory exists.
    out_dir = Path(__file__).resolve().parent
    out_path = out_dir / "shipments.json"

    data = [shipment_to_dict(s) for s in shipments]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    # Print summary.
    total_routes = sum(len(s.routes) for s in shipments)
    print(f"[OK] Generated {len(shipments)} shipments with {total_routes} routes total.")
    print(f"     Saved to: {out_path}")

    # Quick stats.
    all_costs = [r.total_cost for s in shipments for r in s.routes]
    all_times = [r.total_transit_time for s in shipments for r in s.routes]
    print(f"     Cost range:  ${min(all_costs):,.0f} - ${max(all_costs):,.0f}")
    print(f"     Time range:  {min(all_times):.1f} - {max(all_times):.1f} days")


if __name__ == "__main__":
    main()
