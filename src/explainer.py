"""Human-readable explanation generator for route recommendations.

Produces structured, natural-language explanations that a logistics
operator can understand — covering why a route was chosen, how it
compares to alternatives, and any risk warnings.
"""

from __future__ import annotations

from src.models import Route, ScoreBreakdown

# ── Metric display config ─────────────────────────────────────────────────

METRIC_LABELS: dict[str, str] = {
    "cost": "Cost",
    "transit_time": "Transit Time",
    "delay_prob": "Delay Probability",
    "congestion_risk": "Congestion Risk",
    "geopolitical_risk": "Geopolitical Risk",
}

METRIC_UNITS: dict[str, str] = {
    "cost": "$",
    "transit_time": " days",
    "delay_prob": "%",
    "congestion_risk": "",
    "geopolitical_risk": "",
}


def _format_metric(key: str, value: float) -> str:
    """Format a raw metric value for display."""
    if key == "cost":
        return f"${value:,.0f}"
    if key == "transit_time":
        return f"{value:.1f} days"
    if key == "delay_prob":
        return f"{value * 100:.0f}%"
    # Risk scores — show as decimal
    return f"{value:.2f}"


class RouteExplainer:
    """Generates human-readable explanations for route recommendations.

    The explanation includes:
        1. A summary of the chosen route and its score.
        2. A detailed score breakdown per metric.
        3. A comparison with the runner-up route.
        4. Trade-off highlights.
        5. Risk warnings for dominated or risky routes.
    """

    def explain(
        self,
        chosen: Route,
        alternatives: list[Route],
        scores: dict[str, float],
        breakdowns: dict[str, ScoreBreakdown],
        weights: dict[str, float],
        pareto_front_ids: list[str],
        shipment_origin: str,
        shipment_destination: str,
    ) -> str:
        """Generate the full explanation text.

        Args:
            chosen: The recommended route.
            alternatives: All other candidate routes.
            scores: route_id → total score mapping.
            breakdowns: route_id → ScoreBreakdown mapping.
            weights: Weight profile used for scoring.
            pareto_front_ids: Route IDs on the Pareto front.
            shipment_origin: Origin city/port.
            shipment_destination: Destination city/port.

        Returns:
            Multi-line explanation string.
        """
        lines: list[str] = []

        # ── Header ────────────────────────────────────────────────────
        lines.append(
            f"[SHIPMENT] {shipment_origin} -> {shipment_destination}"
        )
        lines.append("")

        # ── Chosen route summary ──────────────────────────────────────
        archetype_note = (
            f", archetype={chosen.archetype}" if chosen.archetype else ""
        )
        lines.append(
            f"[RECOMMENDED] {chosen.route_id} "
            f"(via {chosen.summary_hub_path}{archetype_note})"
        )
        lines.append(
            f"   Score: {scores[chosen.route_id]:.4f} / 1.0000  "
            f"(lower is better)"
        )
        lines.append("")

        # ── Score breakdown ───────────────────────────────────────────
        bd = breakdowns[chosen.route_id]
        lines.append("[SCORE BREAKDOWN]")
        for key in bd.raw_values:
            raw_str = _format_metric(key, bd.raw_values[key])
            norm = bd.normalized_values[key]
            contrib = bd.weighted_contributions[key]
            w = weights[key]
            label = METRIC_LABELS[key]
            lines.append(
                f"   - {label:<22s} {raw_str:>12s}  "
                f"(norm: {norm:.2f} x w={w:.2f} -> {contrib:.4f})"
            )
        lines.append("")

        # ── Comparison with runner-up ─────────────────────────────────
        sorted_routes = sorted(scores.items(), key=lambda x: x[1])
        if len(sorted_routes) >= 2:
            runner_up_id = (
                sorted_routes[1][0]
                if sorted_routes[0][0] == chosen.route_id
                else sorted_routes[0][0]
            )
            runner_up_score = scores[runner_up_id]
            score_gap = runner_up_score - scores[chosen.route_id]

            runner_up_route = next(
                (r for r in alternatives if r.route_id == runner_up_id), None
            )

            lines.append(
                f"[RUNNER-UP] {runner_up_id} "
                f"(score: {runner_up_score:.4f}, gap: +{score_gap:.4f})"
            )

            if runner_up_route:
                lines.extend(
                    self._compare_routes(chosen, runner_up_route, breakdowns)
                )
            lines.append("")

        # ── Trade-off highlight ───────────────────────────────────────
        trade_off_text = self._highlight_tradeoffs(
            chosen, alternatives, breakdowns, weights
        )
        if trade_off_text:
            lines.append("[WHY THIS ROUTE?]")
            lines.append(f"   {trade_off_text}")
            lines.append("")

        # ── Pareto & risk warnings ────────────────────────────────────
        dominated_routes = [
            r for r in alternatives
            if r.route_id not in pareto_front_ids
        ]
        if dominated_routes:
            ids = ", ".join(r.route_id for r in dominated_routes)
            lines.append(
                f"[WARNING] Dominated routes (worse on all metrics vs. at least "
                f"one alternative): {ids}"
            )

        # High-risk warnings
        high_risk = [
            r for r in [chosen] + alternatives
            if r.geopolitical_risk > 0.6 or r.congestion_risk > 0.6
        ]
        if high_risk:
            for r in high_risk:
                warnings: list[str] = []
                if r.geopolitical_risk > 0.6:
                    warnings.append(
                        f"geopolitical risk {r.geopolitical_risk:.2f}"
                    )
                if r.congestion_risk > 0.6:
                    warnings.append(
                        f"congestion risk {r.congestion_risk:.2f}"
                    )
                warn_str = " and ".join(warnings)
                lines.append(
                    f"[ALERT] {r.route_id} has high {warn_str}"
                )

        if chosen.route_id in pareto_front_ids:
            lines.append("")
            lines.append(
                f"[OK] {chosen.route_id} is on the Pareto front "
                f"(not dominated by any other route)."
            )

        return "\n".join(lines)

    # ── Private helpers ───────────────────────────────────────────────────

    def _compare_routes(
        self,
        chosen: Route,
        runner_up: Route,
        breakdowns: dict[str, ScoreBreakdown],
    ) -> list[str]:
        """Generate comparison lines between chosen and runner-up."""
        lines: list[str] = []
        chosen_metrics = chosen.metrics
        runner_metrics = runner_up.metrics

        better_on: list[str] = []
        worse_on: list[str] = []

        for key in chosen_metrics:
            c_val = chosen_metrics[key]
            r_val = runner_metrics[key]
            label = METRIC_LABELS[key]
            if c_val < r_val:
                diff = r_val - c_val
                better_on.append(
                    f"{label} ({_format_metric(key, diff)} better)"
                )
            elif c_val > r_val:
                diff = c_val - r_val
                worse_on.append(
                    f"{label} ({_format_metric(key, diff)} worse)"
                )

        if better_on:
            lines.append(
                f"   [+] Better than {runner_up.route_id} on: "
                + ", ".join(better_on)
            )
        if worse_on:
            lines.append(
                f"   [-] Worse than {runner_up.route_id} on: "
                + ", ".join(worse_on)
            )
        return lines

    def _highlight_tradeoffs(
        self,
        chosen: Route,
        alternatives: list[Route],
        breakdowns: dict[str, ScoreBreakdown],
        weights: dict[str, float],
    ) -> str:
        """Generate a one-line trade-off summary."""
        all_routes = [chosen] + alternatives
        chosen_metrics = chosen.metrics

        # Find where the chosen route ranks on each metric.
        rankings: dict[str, int] = {}
        for key in chosen_metrics:
            sorted_vals = sorted(r.metrics[key] for r in all_routes)
            rank = sorted_vals.index(chosen_metrics[key]) + 1
            rankings[key] = rank

        best_metrics = [
            METRIC_LABELS[k] for k, rank in rankings.items() if rank == 1
        ]
        worst_rank_key = max(rankings, key=rankings.get)  # type: ignore[arg-type]
        worst_rank = rankings[worst_rank_key]

        n_routes = len(all_routes)
        parts: list[str] = []

        if best_metrics:
            parts.append(
                f"{chosen.route_id} ranks #1 on {', '.join(best_metrics)}"
            )

        if worst_rank == n_routes and n_routes > 2:
            label = METRIC_LABELS[worst_rank_key]
            raw = _format_metric(worst_rank_key, chosen_metrics[worst_rank_key])
            if parts:
                parts.append(
                    f"Despite ranking last on {label} ({raw}), "
                    f"its strength on other criteria outweighs this"
                )
            else:
                parts.append(
                    f"{chosen.route_id} ranks last on {label} ({raw}) but "
                    f"wins overall due to strengths on other criteria"
                )
        elif worst_rank > 1:
            label = METRIC_LABELS[worst_rank_key]
            if parts:
                parts.append(
                    f"While not the best on {label} "
                    f"(rank #{worst_rank}/{n_routes}), "
                    f"overall balance makes it the top choice"
                )
            else:
                parts.append(
                    f"{chosen.route_id} is not best on {label} "
                    f"(rank #{worst_rank}/{n_routes}) but offers the "
                    f"best overall balance"
                )

        if chosen.archetype:
            parts.append(f"Trade-off archetype: {chosen.archetype}")

        if not parts:
            return (
                f"{chosen.route_id} provides the best overall balance "
                f"across all criteria."
            )

        return ". ".join(parts) + "."
