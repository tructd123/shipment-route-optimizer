"""CLI entry point for Shipment Route Optimization & Recommendation System — Shipment Route Optimizer.

Usage examples:
    python main.py --shipment-id S001
    python main.py --all --profile speed_focused
    python main.py --shipment-id S005 --sensitivity --monte-carlo
    python main.py --evaluate
    python main.py --all --output results.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.evaluation import evaluate_dataset, format_evaluation_report
from src.models import Shipment, load_shipments
from src.recommender import RouteRecommender
from src.scoring import WEIGHT_PROFILES
from src.sensitivity import analyse_sensitivity, format_sensitivity_report

# Default dataset path.
DEFAULT_DATA = str(Path(__file__).resolve().parent / "data" / "shipments.json")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="safiri",
        description=(
            "Shipment Route Optimization & Recommendation System — Recommend optimal shipment routes based on "
            "multi-criteria weighted scoring."
        ),
    )
    parser.add_argument(
        "--shipment-id",
        type=str,
        default=None,
        help="ID of a single shipment to evaluate (e.g. S001).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all shipments in the dataset.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="balanced",
        choices=list(WEIGHT_PROFILES.keys()),
        help="Weight profile to use (default: balanced).",
    )
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Run sensitivity analysis on selected shipment(s).",
    )
    parser.add_argument(
        "--monte-carlo",
        action="store_true",
        help="Include Monte Carlo delay uncertainty in sensitivity analysis.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run batch evaluation metrics on the dataset (uses --profile).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=DEFAULT_DATA,
        help="Path to the dataset JSON file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Write results to a file instead of stdout.",
    )
    return parser


def _run_single(
    shipment: Shipment,
    recommender: RouteRecommender,
    run_sensitivity: bool,
    run_monte_carlo: bool = False,
) -> str:
    """Run recommendation (and optional sensitivity) for one shipment."""
    rec = recommender.recommend(shipment)
    output_lines = [
        "=" * 72,
        rec.explanation,
        "",
    ]

    # Summary table of all routes.
    output_lines.append("[ALL ROUTES COMPARED]")
    output_lines.append(
        f"   {'Route':<12s} {'Archetype':<16s} {'Cost':>10s} {'Time':>8s} "
        f"{'Delay':>7s} {'Congest':>8s} {'GeoPol':>7s} {'Score':>8s} {'Pareto':>7s}"
    )
    output_lines.append("   " + "-" * 90)
    for route in shipment.routes:
        rid = route.route_id
        score = rec.all_scores[rid]
        on_pareto = "Y" if rid in rec.pareto_front_ids else ""
        chosen_marker = " <<" if rid == rec.chosen_route.route_id else ""
        arch = route.archetype or "-"
        output_lines.append(
            f"   {rid:<12s} {arch:<16s} ${route.total_cost:>8,.0f} "
            f"{route.total_transit_time:>7.1f}d "
            f"{route.avg_delay_prob:>6.0%} "
            f"{route.congestion_risk:>7.2f} "
            f"{route.geopolitical_risk:>6.2f} "
            f"{score:>8.4f} {on_pareto:>5s}{chosen_marker}"
        )
    output_lines.append("")

    if run_sensitivity:
        sens_result = analyse_sensitivity(
            shipment,
            recommender.weights,
            include_monte_carlo=run_monte_carlo,
        )
        output_lines.append(format_sensitivity_report(sens_result))
        output_lines.append("")

    return "\n".join(output_lines)


def main(argv: list[str] | None = None) -> None:
    """Main entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.shipment_id and not args.all and not args.evaluate:
        parser.error("Specify --shipment-id <ID>, --all, or --evaluate.")

    # Load dataset.
    data_path = Path(args.data)
    if not data_path.exists():
        print(
            f"[ERROR] Dataset not found at {data_path}.\n"
            f"   Run 'python data/generate_dataset.py' first.",
            file=sys.stderr,
        )
        sys.exit(1)

    shipments = load_shipments(str(data_path))
    recommender = RouteRecommender(profile=args.profile)

    results: list[str] = []

    # Standalone batch evaluation mode.
    if args.evaluate:
        report = evaluate_dataset(shipments, profile=args.profile)
        results.append(format_evaluation_report(report))
        if not args.shipment_id and not args.all:
            full_output = "\n".join(results)
            if args.output:
                Path(args.output).write_text(full_output, encoding="utf-8")
                print(f"[OK] Results written to {args.output}")
            else:
                print(full_output)
            return

    # Select shipments to process for recommendations.
    if args.all:
        selected = shipments
    elif args.shipment_id:
        selected = [
            s for s in shipments if s.shipment_id == args.shipment_id
        ]
        if not selected:
            print(
                f"[ERROR] Shipment '{args.shipment_id}' not found in dataset.",
                file=sys.stderr,
            )
            sys.exit(1)
    else:
        selected = []

    if selected:
        header = (
            f"Shipment Route Optimization & Recommendation System - Route Recommendations\n"
            f"Profile: {args.profile} | Weights: {recommender.weights}\n"
            f"{'=' * 72}\n"
        )
        results.append(header)
        for shipment in selected:
            results.append(
                _run_single(
                    shipment,
                    recommender,
                    args.sensitivity,
                    run_monte_carlo=args.monte_carlo,
                )
            )

        # Summary stats.
        if args.all and len(selected) > 1:
            results.append("=" * 72)
            results.append(f"[SUMMARY] {len(selected)} shipments evaluated")
            results.append(f"   Profile: {args.profile}")

            if args.sensitivity:
                stabilities = []
                for s in selected:
                    sr = analyse_sensitivity(
                        s,
                        recommender.weights,
                        include_thresholds=False,
                        include_monte_carlo=False,
                    )
                    stabilities.append(sr.stability)
                stable = stabilities.count("stable")
                sensitive = stabilities.count("sensitive")
                fragile = stabilities.count("fragile")
                results.append(
                    f"   Stability: {stable} stable, "
                    f"{sensitive} sensitive, {fragile} fragile"
                )

    full_output = "\n".join(results)

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(full_output, encoding="utf-8")
        print(f"[OK] Results written to {out_path}")
    else:
        print(full_output)


if __name__ == "__main__":
    main()
