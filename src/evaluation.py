"""Batch evaluation utilities for Shipment Route Optimization & Recommendation System recommendations.

Computes decision-quality metrics over a full dataset:
    - Pareto compliance
    - Profile agreement / switch rate
    - Sensitivity stability distribution
    - Archetype win rates (trade-off coverage)
    - Determinism check
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from src.models import Shipment
from src.recommender import RouteRecommender
from src.scoring import WEIGHT_PROFILES
from src.sensitivity import analyse_sensitivity


@dataclass
class EvaluationReport:
    """Aggregated evaluation metrics across a shipment dataset."""

    n_shipments: int
    n_routes: int
    profile: str
    pareto_compliance: float
    determinism_ok: bool
    stability_counts: dict[str, int] = field(default_factory=dict)
    archetype_wins: dict[str, int] = field(default_factory=dict)
    profile_choices: dict[str, dict[str, int]] = field(default_factory=dict)
    profile_switch_rate: float = 0.0
    mean_score_gap: float = 0.0
    details: list[str] = field(default_factory=list)


def evaluate_dataset(
    shipments: list[Shipment],
    profile: str = "balanced",
    run_sensitivity: bool = True,
    compare_profiles: bool = True,
) -> EvaluationReport:
    """Evaluate recommendation quality on a list of shipments.

    Args:
        shipments: Full dataset.
        profile: Primary weight profile for compliance / stability metrics.
        run_sensitivity: Whether to run weight sensitivity on each shipment.
        compare_profiles: Whether to compare choices across all profiles.

    Returns:
        EvaluationReport with aggregate metrics.
    """
    if not shipments:
        raise ValueError("Cannot evaluate an empty shipment list.")

    recommender = RouteRecommender(profile=profile)
    n_routes = sum(len(s.routes) for s in shipments)

    # ── Pareto compliance + score gaps + archetype wins ───────────────
    on_pareto = 0
    gaps: list[float] = []
    archetype_wins: Counter[str] = Counter()
    recommendations = []

    for shipment in shipments:
        rec = recommender.recommend(shipment)
        recommendations.append(rec)
        if rec.chosen_route.route_id in rec.pareto_front_ids:
            on_pareto += 1

        others = [
            s for rid, s in rec.all_scores.items()
            if rid != rec.chosen_route.route_id
        ]
        if others:
            gaps.append(min(others) - rec.chosen_score)

        arch = rec.chosen_route.archetype or "unknown"
        archetype_wins[arch] += 1

    pareto_compliance = on_pareto / len(shipments)
    mean_gap = sum(gaps) / len(gaps) if gaps else 0.0

    # ── Determinism: same input → same output ─────────────────────────
    determinism_ok = True
    for shipment, first in zip(shipments, recommendations):
        second = recommender.recommend(shipment)
        if second.chosen_route.route_id != first.chosen_route.route_id:
            determinism_ok = False
            break
        if abs(second.chosen_score - first.chosen_score) > 1e-9:
            determinism_ok = False
            break

    # ── Sensitivity stability ─────────────────────────────────────────
    stability_counts: Counter[str] = Counter()
    if run_sensitivity:
        for shipment in shipments:
            result = analyse_sensitivity(
                shipment,
                recommender.weights,
                include_thresholds=False,
                include_monte_carlo=False,
            )
            stability_counts[result.stability] += 1

    # ── Cross-profile comparison ──────────────────────────────────────
    profile_choices: dict[str, dict[str, int]] = {}
    switch_rate = 0.0
    if compare_profiles:
        per_shipment_choices: list[set[str]] = [
            set() for _ in shipments
        ]
        for pname in WEIGHT_PROFILES:
            rec_by_profile = RouteRecommender(profile=pname)
            wins: Counter[str] = Counter()
            for i, shipment in enumerate(shipments):
                choice = rec_by_profile.recommend(shipment).chosen_route.route_id
                wins[choice] += 1
                per_shipment_choices[i].add(choice)
            profile_choices[pname] = dict(wins)

        n_switched = sum(
            1 for choices in per_shipment_choices if len(choices) > 1
        )
        switch_rate = n_switched / len(shipments)

    details = [
        f"Pareto compliance ({profile}): {on_pareto}/{len(shipments)} "
        f"({pareto_compliance:.1%})",
        f"Mean score gap (#1 vs #2): {mean_gap:.4f}",
        f"Determinism: {'OK' if determinism_ok else 'FAILED'}",
        f"Profile switch rate (any profile disagrees): {switch_rate:.1%}",
    ]

    return EvaluationReport(
        n_shipments=len(shipments),
        n_routes=n_routes,
        profile=profile,
        pareto_compliance=round(pareto_compliance, 4),
        determinism_ok=determinism_ok,
        stability_counts=dict(stability_counts),
        archetype_wins=dict(archetype_wins),
        profile_choices=profile_choices,
        profile_switch_rate=round(switch_rate, 4),
        mean_score_gap=round(mean_gap, 4),
        details=details,
    )


def format_evaluation_report(report: EvaluationReport) -> str:
    """Format an EvaluationReport as readable text."""
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("[EVALUATION] Shipment Route Optimization & Recommendation System Dataset Report")
    lines.append("=" * 72)
    lines.append(
        f"   Shipments: {report.n_shipments} | Routes: {report.n_routes} "
        f"| Primary profile: {report.profile}"
    )
    lines.append("")
    for detail in report.details:
        lines.append(f"   - {detail}")

    if report.stability_counts:
        lines.append("")
        lines.append("   Sensitivity stability distribution:")
        for key in ("stable", "sensitive", "fragile"):
            count = report.stability_counts.get(key, 0)
            pct = count / report.n_shipments if report.n_shipments else 0
            lines.append(f"      {key:<12s} {count:>3d} ({pct:.1%})")

    if report.archetype_wins:
        lines.append("")
        lines.append("   Winning route archetypes (trade-off coverage):")
        total = sum(report.archetype_wins.values())
        for arch, count in sorted(
            report.archetype_wins.items(), key=lambda x: -x[1]
        ):
            pct = count / total if total else 0
            lines.append(f"      {arch:<18s} {count:>3d} ({pct:.1%})")

    if report.profile_choices:
        lines.append("")
        lines.append(
            "   Unique winning route-ids per profile "
            f"(switch rate={report.profile_switch_rate:.1%}):"
        )
        for pname, wins in report.profile_choices.items():
            n_unique = len(wins)
            lines.append(f"      {pname:<18s} {n_unique} distinct winners")

    lines.append("")
    lines.append("=" * 72)
    return "\n".join(lines)
