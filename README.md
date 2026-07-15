# Safiri AI — Shipment Route Optimization & Recommendation System

A decision-support system that recommends the most suitable shipment route by
evaluating multiple competing factors (cost, transit time, delay probability,
congestion risk, geopolitical risk) and providing **explainable recommendations**.

## Features

- **Multi-criteria weighted scoring** with configurable weight profiles
- **Deterministic tie-break** when routes share the same score
- **Pareto front detection** to filter dominated routes
- **Human-readable explanations** for every recommendation
- **Sensitivity analysis** (weight perturbation + critical thresholds)
- **Monte Carlo delay uncertainty** (optional)
- **Batch evaluation** (Pareto compliance, stability, archetype coverage)
- **Synthetic dataset** with 30 shipments × 3–5 routes and named trade-off archetypes
- **Streamlit demo** for interactive exploration

## Quick Start

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the synthetic dataset
python data/generate_dataset.py

# 4. Get a recommendation for a single shipment
python main.py --shipment-id S001

# 5. Evaluate all shipments
python main.py --all

# 6. Use a different weight profile
python main.py --shipment-id S001 --profile speed_focused

# 7. Run with sensitivity analysis (+ optional Monte Carlo)
python main.py --shipment-id S001 --sensitivity
python main.py --shipment-id S001 --sensitivity --monte-carlo

# 8. Batch evaluation report
python main.py --evaluate

# 9. Save results to file
python main.py --all --output results.txt

# 10. Interactive demo
streamlit run app.py

# 11. Tests
pytest tests/ -v
```

## Weight Profiles

| Profile | Cost | Transit | Delay | Congestion | Geopolitical |
|---------|------|---------|-------|------------|-------------|
| `balanced` (default) | 0.30 | 0.25 | 0.20 | 0.15 | 0.10 |
| `cost_focused` | 0.50 | 0.20 | 0.15 | 0.10 | 0.05 |
| `speed_focused` | 0.15 | 0.45 | 0.20 | 0.15 | 0.05 |
| `safety_focused` | 0.15 | 0.15 | 0.30 | 0.20 | 0.20 |

## Project Structure

```
Safiri_AI/
├── data/
│   ├── generate_dataset.py     # Synthetic dataset generator
│   └── shipments.json          # Generated dataset
├── src/
│   ├── models.py               # Data models (Leg, Route, Shipment, etc.)
│   ├── scoring.py              # Scoring engine + Pareto + tie-break
│   ├── recommender.py          # Orchestrator
│   ├── explainer.py            # Explanation generator
│   ├── sensitivity.py          # Sensitivity + Monte Carlo
│   └── evaluation.py           # Batch evaluation metrics
├── tests/
│   ├── test_scoring.py
│   ├── test_recommender.py
│   ├── test_explainer.py
│   ├── test_sensitivity.py
│   └── test_evaluation.py
├── app.py                      # Streamlit interactive demo
├── main.py                     # CLI entry point
├── requirements.txt
└── README.md
```

## How It Works

1. **Normalization**: All metrics are min-max normalized to [0, 1] *within each shipment*
2. **Weighted scoring**: `Score = Σ(weight_i × normalized_i)` — lower is better
3. **Tie-break**: equal scores → lower cost → lower time → … → route_id
4. **Pareto front**: Dominated routes are identified and flagged
5. **Selection**: Route with the lowest weighted score is recommended
6. **Explanation**: Natural-language trade-off analysis is generated
7. **Sensitivity**: Weight ±variation, critical flip thresholds, optional MC delay noise

## Trade-off Archetypes

Each generated route is tagged with an archetype for evaluation/reporting:

| Archetype | Intent |
|-----------|--------|
| `cheap_slow` | Low cost, long transit |
| `fast_expensive` | High cost, short transit |
| `balanced` | Mid-range on all metrics |
| `risky_shortcut` | Cheap/fast but high risk |
| `premium_safe` | Expensive, very low risk |

## License

Academic project — Safiri AI.
