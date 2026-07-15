"""Route recommender — the main orchestrator.

Takes a Shipment, scores all candidate routes, selects the best one,
and generates a human-readable explanation.
"""

from __future__ import annotations

from src.explainer import RouteExplainer
from src.models import Recommendation, Shipment
from src.scoring import (
    WEIGHT_PROFILES,
    find_pareto_front,
    score_routes,
    select_best_route_id,
)


class RouteRecommender:
    """Recommend the optimal shipping route for a given shipment.

    Pipeline:
        1. Score all candidate routes using weighted multi-criteria scoring.
        2. Identify the Pareto front.
        3. Select the route with the lowest (best) weighted score.
        4. Generate a human-readable explanation.

    Attributes:
        weights: Weight profile dict (metric name → weight).
        profile_name: Name of the active weight profile.
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        profile: str = "balanced",
    ) -> None:
        """Initialize the recommender.

        Args:
            weights: Custom weight dict. If None, uses a named profile.
            profile: Name of a built-in profile (ignored if weights given).

        Raises:
            ValueError: If the profile name is unknown and no weights given.
        """
        if weights is not None:
            self.weights = weights
            self.profile_name = "custom"
        else:
            if profile not in WEIGHT_PROFILES:
                raise ValueError(
                    f"Unknown profile '{profile}'. "
                    f"Choose from: {list(WEIGHT_PROFILES.keys())}"
                )
            self.weights = WEIGHT_PROFILES[profile]
            self.profile_name = profile

        self._explainer = RouteExplainer()

    def recommend(self, shipment: Shipment) -> Recommendation:
        """Produce a recommendation for a single shipment.

        Args:
            shipment: A Shipment object with at least one route.

        Returns:
            A Recommendation with the chosen route, scores, breakdown,
            and explanation.

        Raises:
            ValueError: If the shipment has no routes.
        """
        if not shipment.routes:
            raise ValueError(
                f"Shipment {shipment.shipment_id} has no routes to evaluate."
            )

        # 1. Score all routes.
        breakdowns = score_routes(shipment.routes, self.weights)
        all_scores = {
            rid: bd.total_score for rid, bd in breakdowns.items()
        }

        # 2. Identify Pareto front.
        pareto = find_pareto_front(shipment.routes)
        pareto_ids = [r.route_id for r in pareto]

        # 3. Select best route (lowest score, deterministic tie-break).
        best_id = select_best_route_id(shipment.routes, all_scores)
        best_route = next(
            r for r in shipment.routes if r.route_id == best_id
        )
        best_score = all_scores[best_id]

        # 4. Generate explanation.
        alternatives = [
            r for r in shipment.routes if r.route_id != best_id
        ]
        explanation = self._explainer.explain(
            chosen=best_route,
            alternatives=alternatives,
            scores=all_scores,
            breakdowns=breakdowns,
            weights=self.weights,
            pareto_front_ids=pareto_ids,
            shipment_origin=shipment.origin,
            shipment_destination=shipment.destination,
        )

        return Recommendation(
            shipment_id=shipment.shipment_id,
            chosen_route=best_route,
            chosen_score=best_score,
            all_scores=all_scores,
            all_breakdowns=breakdowns,
            pareto_front_ids=pareto_ids,
            explanation=explanation,
            weights_used=self.weights,
        )

    def recommend_all(
        self, shipments: list[Shipment]
    ) -> list[Recommendation]:
        """Produce recommendations for a list of shipments.

        Args:
            shipments: List of Shipment objects.

        Returns:
            List of Recommendation objects, one per shipment.
        """
        return [self.recommend(s) for s in shipments]
