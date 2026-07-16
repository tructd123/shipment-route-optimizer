"""Streamlit interactive demo for Shipment Route Optimization & Recommendation System.

Launch with:
    streamlit run app.py

Workflow:
    1. Select shipment / profile in the sidebar.
    2. (Optional) check Customize weights and adjust sliders.
    3. Click **Apply & recalculate** to score the models.
    4. View recommendation, comparison table, and explanation in the main view.
"""

from __future__ import annotations

from pathlib import Path

# pyrefly: ignore [missing-import]
import streamlit as st

from src.models import load_shipments
from src.recommender import RouteRecommender
from src.scoring import WEIGHT_PROFILES, METRIC_KEYS
from src.sensitivity import analyse_sensitivity, format_sensitivity_report

DATA_PATH = Path(__file__).resolve().parent / "data" / "shipments.json"


@st.cache_data
def _load_data():
    if not DATA_PATH.exists():
        return []
    return load_shipments(str(DATA_PATH))


def _default_weights(profile: str) -> dict[str, float]:
    return dict(WEIGHT_PROFILES[profile])


def _init_session() -> None:
    if "applied" not in st.session_state:
        st.session_state.applied = False
    if "result" not in st.session_state:
        st.session_state.result = None
    if "applied_cfg" not in st.session_state:
        st.session_state.applied_cfg = None


def _run_recommendation(
    shipment,
    profile: str,
    use_custom: bool,
    raw_weights: dict[str, float],
    run_sens: bool,
    run_mc: bool,
) -> dict:
    """Execute scoring pipeline and package results for display."""
    if use_custom:
        total = sum(raw_weights.values()) or 1.0
        weights = {k: raw_weights[k] / total for k in METRIC_KEYS}
        recommender = RouteRecommender(weights=weights)
        profile_label = "custom"
    else:
        recommender = RouteRecommender(profile=profile)
        weights = dict(recommender.weights)
        profile_label = profile

    rec = recommender.recommend(shipment)

    sens_text = None
    stability = None
    if run_sens:
        sens = analyse_sensitivity(
            shipment,
            weights,
            include_monte_carlo=run_mc,
        )
        stability = sens.stability
        sens_text = format_sensitivity_report(sens)

    rows = []
    for route in shipment.routes:
        rows.append({
            "route_id": route.route_id,
            "archetype": route.archetype or "-",
            "cost_usd": route.total_cost,
            "transit_days": route.total_transit_time,
            "delay_prob": route.avg_delay_prob,
            "congestion": route.congestion_risk,
            "geopolitical": route.geopolitical_risk,
            "score": rec.all_scores[route.route_id],
            "pareto": route.route_id in rec.pareto_front_ids,
            "chosen": route.route_id == rec.chosen_route.route_id,
        })

    bd = rec.all_breakdowns[rec.chosen_route.route_id]
    breakdown_rows = [
        {
            "metric": key,
            "raw": bd.raw_values[key],
            "normalized": bd.normalized_values[key],
            "weight": weights[key],
            "contribution": bd.weighted_contributions[key],
        }
        for key in METRIC_KEYS
    ]

    return {
        "shipment_id": shipment.shipment_id,
        "origin": shipment.origin,
        "destination": shipment.destination,
        "cargo_type": shipment.cargo_type,
        "n_routes": len(shipment.routes),
        "profile_label": profile_label,
        "weights": {k: round(v, 4) for k, v in weights.items()},
        "chosen_id": rec.chosen_route.route_id,
        "chosen_score": rec.chosen_score,
        "chosen_archetype": rec.chosen_route.archetype,
        "chosen_path": rec.chosen_route.summary_hub_path,
        "pareto_size": len(rec.pareto_front_ids),
        "on_pareto": rec.chosen_route.route_id in rec.pareto_front_ids,
        "explanation": rec.explanation,
        "rows": rows,
        "breakdown_rows": breakdown_rows,
        "stability": stability,
        "sens_text": sens_text,
    }


def main() -> None:
    st.set_page_config(
        page_title="Shipment Route Optimization & Recommendation System — Route Recommender",
        page_icon="📦",
        layout="wide",
    )
    _init_session()

    st.title("Shipment Route Optimization & Recommendation System — Shipment Route Recommender")
    st.caption(
        "Multi-criteria decision support: cost, time, delay risk, "
        "congestion, and geopolitical risk."
    )

    with st.expander("How to use", expanded=True):
        st.markdown(
            """
1. In the **sidebar**, select **Shipment** and **Weight profile**.
2. To use custom weights: check **Customize weights**, then adjust the sliders.
3. **Required:** click the blue **Apply & recalculate** button.
4. The main view will update with the recommended route, score breakdown, and explanation.

> Changing sliders or shipments will **not** automatically run the model.
> You must click **Apply & recalculate** to apply the new parameters to the scoring pipeline.
            """
        )

    shipments = _load_data()
    if not shipments:
        st.error(
            f"Dataset not found at `{DATA_PATH}`. "
            "Run `python data/generate_dataset.py` first."
        )
        return

    shipment_by_id = {s.shipment_id: s for s in shipments}
    shipment_ids = list(shipment_by_id.keys())

    # ── Sidebar controls (outside form so checkbox/sliders update live) ─
    st.sidebar.header("1. Parameters")
    selected_id = st.sidebar.selectbox("Shipment", shipment_ids)
    profile = st.sidebar.selectbox(
        "Weight profile",
        list(WEIGHT_PROFILES.keys()),
        index=0,
    )
    use_custom = st.sidebar.checkbox(
        "Customize weights",
        value=False,
        help="Enable to use sliders instead of fixed profiles.",
    )

    st.sidebar.markdown("**Weights** (will be normalized to sum to 1.0 when applied)")
    defaults = _default_weights(profile)
    raw: dict[str, float] = {}
    for key in METRIC_KEYS:
        raw[key] = st.sidebar.slider(
            key,
            min_value=0.0,
            max_value=1.0,
            value=float(defaults[key]),
            step=0.01,
            disabled=not use_custom,
            key=f"w_{key}",
        )

    if use_custom:
        preview_total = sum(raw.values()) or 1.0
        preview = {k: round(raw[k] / preview_total, 3) for k in METRIC_KEYS}
        st.sidebar.caption(f"Normalized preview: {preview}")
    else:
        st.sidebar.caption(
            f"Using profile `{profile}`: "
            f"{ {k: round(v, 2) for k, v in defaults.items()} }"
        )

    st.sidebar.header("2. Optional analysis")
    run_sens = st.sidebar.checkbox("Sensitivity analysis", value=False)
    run_mc = st.sidebar.checkbox(
        "Monte Carlo delay noise",
        value=False,
        disabled=not run_sens,
        help="Only available when Sensitivity analysis is enabled.",
    )

    st.sidebar.header("3. Run model")
    st.sidebar.warning("Remember to click the button below after changing parameters.")
    apply = st.sidebar.button(
        "Apply & recalculate",
        type="primary",
        use_container_width=True,
    )

    # ── Apply → run model ─────────────────────────────────────────────
    if apply:
        shipment = shipment_by_id[selected_id]
        with st.spinner("Recalculating recommendation..."):
            st.session_state.result = _run_recommendation(
                shipment=shipment,
                profile=profile,
                use_custom=use_custom,
                raw_weights=raw,
                run_sens=run_sens,
                run_mc=run_mc and run_sens,
            )
            st.session_state.applied = True
            st.session_state.applied_cfg = {
                "shipment_id": selected_id,
                "profile": profile if not use_custom else "custom",
                "use_custom": use_custom,
                "run_sens": run_sens,
                "run_mc": run_mc and run_sens,
            }
        st.sidebar.success("✓ Applied — results updated.")
        st.toast("Recommendation recalculated.", icon="✅")

    # ── First visit: show default result so page is not empty ─────────
    if not st.session_state.applied:
        first = shipment_by_id[shipment_ids[0]]
        st.session_state.result = _run_recommendation(
            shipment=first,
            profile="balanced",
            use_custom=False,
            raw_weights=_default_weights("balanced"),
            run_sens=False,
            run_mc=False,
        )
        st.session_state.applied = True
        st.session_state.applied_cfg = {
            "shipment_id": first.shipment_id,
            "profile": "balanced",
            "use_custom": False,
            "run_sens": False,
            "run_mc": False,
        }

    result = st.session_state.result
    cfg = st.session_state.applied_cfg or {}

    # Pending changes hint
    pending = (
        selected_id != cfg.get("shipment_id")
        or (not use_custom and profile != cfg.get("profile") and cfg.get("profile") != "custom")
        or use_custom != cfg.get("use_custom")
    )
    if pending and st.session_state.applied:
        st.warning(
            "Sidebar parameters are **different** from the displayed results. "
            "Click **Apply & recalculate** to run the model again."
        )

    st.success(
        f"**Displaying applied results:** "
        f"shipment `{result['shipment_id']}` · "
        f"profile `{result['profile_label']}` · "
        f"weights `{result['weights']}`"
    )

    # ── Results ───────────────────────────────────────────────────────
    st.subheader(
        f"{result['shipment_id']}: {result['origin']} → {result['destination']}"
    )
    st.write(
        f"**Cargo:** {result['cargo_type']} | "
        f"**Route options:** {result['n_routes']}"
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.success(
            f"Recommended: **{result['chosen_id']}**  \n"
            f"Score: **{result['chosen_score']:.4f}** (lower is better)"
        )
        if result["chosen_archetype"]:
            st.caption(f"Archetype: `{result['chosen_archetype']}`")
        st.write(f"Path: {result['chosen_path']}")
    with col2:
        st.metric("Pareto front size", result["pareto_size"])
        st.metric("On Pareto front?", "Yes" if result["on_pareto"] else "No")
    with col3:
        st.metric(
            "Sensitivity",
            result["stability"].upper() if result["stability"] else "—",
        )
        st.caption("Enable Sensitivity and Apply to view.")

    st.markdown("### Route comparison")
    st.dataframe(result["rows"], use_container_width=True)

    st.markdown("### Score breakdown (chosen route)")
    st.dataframe(result["breakdown_rows"], use_container_width=True)

    st.markdown("### Applied weights (after renormalization)")
    st.json(result["weights"])

    st.markdown("### Explanation")
    st.code(result["explanation"], language=None)

    if result["sens_text"]:
        st.markdown("### Sensitivity analysis")
        st.write(f"**Stability:** `{result['stability']}`")
        st.code(result["sens_text"], language=None)


if __name__ == "__main__":
    main()
