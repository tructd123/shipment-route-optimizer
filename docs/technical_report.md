# Technical Report 

**Multi-criteria shipment route recommendation system with explanations**

| Field | Value |
|-------|-------|
| Project | Shipment Route Optimization & Recommendation System |
| Document version | 1.0 |
| Date | 2026-07-15 |
| Scope | Approach, design decisions, and system limitations |
| Audience | Reviewers, implementers, logistics analysts |

---

## Table of Contents

1. [Executive summary](#1-executive-summary)
2. [Problem and scope](#2-problem-and-scope)
3. [Approach](#3-approach)
4. [System architecture](#4-system-architecture)
5. [Design decisions](#5-design-decisions)
6. [Synthetic data](#6-synthetic-data)
7. [Evaluation method](#7-evaluation-method)
8. [Experimental results on the dataset](#8-experimental-results-on-the-dataset)
9. [System limitations](#9-system-limitations)
10. [Future work](#10-future-work)
11. [Conclusion](#11-conclusion)

---

## 1. Executive summary

Shipment Route Optimization & Recommendation System is a **Decision Support System (DSS)** for multi-criteria shipment route selection. It does **not** perform pathfinding or automated freight booking. Instead, it focuses on evaluating and recommending the most suitable option from a **set of routes that are already provided**. Specifically, the system:

1. **Evaluates** every route against five competing criteria (cost, transit time, delay probability, congestion risk, geopolitical risk).
2. **Recommends** one route using a **weighted multi-criteria aggregate score**.
3. **Explains** the choice in structured language, comparing against the runner-up and flagging Pareto-dominated or high-risk routes.
4. **Analyses sensitivity** and optionally runs **Monte Carlo** noise on delay estimates to show whether the decision is stable or fragile.

Within the system’s scope, a route is considered **optimal** when it attains the **lowest aggregate score** under the current weight vector after **Min–Max normalization**. “Optimal” is **relative**: it depends on the set of alternatives being compared and on the user’s priority configuration.

---

## 2. Problem and scope

### 2.1. Core requirements (from the assignment)

| # | Requirement | How the Proposed System Addresses This Challenge |
|---|-------------|----------------------------|
| R1 | Evaluate multiple route options | Scoring engine + comparison table (CLI/UI) |
| R2 | Recommend a route by criteria | Weighted score + weight profiles |
| R3 | Explain the decision | Template-based explainer |
| R4 | Balance multiple objectives | Weights + Pareto front + sensitivity |

### 2.2. In scope

- Multi-criteria ranking over a **given set of routes**
- Synthetic dataset with deliberately designed trade-offs
- Explainability, Pareto analysis, sensitivity, batch evaluation
- CLI and Streamlit demo

### 2.3. Out of scope

- Network pathfinding (shortest path / vehicle routing)
- Machine learning forecasts of delay/cost from real data
- Real-time freight / risk APIs
- Multi-shipment combinatorial optimization (fleet, capacity, time windows)

Clear scope boundaries keep the system focused on **decision quality and explainability**—the heart of the assignment.

---

## 3. Approach

### 3.1. Method overview

The system adopts **Weighted Multi-Criteria Scoring** rather than learning-to-rank models or evolutionary multi-objective optimizers (e.g. NSGA-II). The candidate set per shipment is small (3–5 routes), and **transparency and explainability** of the decision process are primary requirements. The method is combined with:

- **Min–max normalization** to map heterogeneous units onto [0, 1]
- **Pareto optimality** as a validation / context layer (not a replacement for scoring)
- **Template-based natural language** to explain trade-offs
- **Sensitivity analysis** to measure robustness under preference changes and estimate noise

Processing pipeline:

```
Shipment (routes)
      │
      ▼
 Normalization bounds (per shipment)
      │
      ▼
 Weighted score  →  ScoreBreakdown (per route)
      │
      ▼
 Pareto front detection
      │
      ▼
 Select best (lowest score + tie-break)
      │
      ▼
 Explanation + optional Sensitivity / Monte Carlo
```

### 3.2. Scoring formula

Let $x_k(r)$ be the raw value of metric $k$ for route $r$, and let $\min_k$, $\max_k$ be the minimum and maximum of that metric among all routes of the **same shipment**. The metric set is:

$$\mathcal{M} = \{\mathrm{cost},\; \mathrm{transit\_time},\; \mathrm{delay\_prob},\; \mathrm{congestion\_risk},\; \mathrm{geopolitical\_risk}\}.$$

All metrics are **minimize** objectives (lower is better).

**Step 1 — Min–Max normalization**

If $\max_k \neq \min_k$:

$$\mathrm{norm}_k(r) = \frac{x_k(r) - \min_k}{\max_k - \min_k}$$

If $\max_k = \min_k$ (all routes share the same value on metric $k$):

$$\mathrm{norm}_k(r) = 0$$

(so that metric contributes no discrimination).

**Step 2 — Weighted aggregate score**

$$\mathrm{Score}(r) = \sum_{k \in \mathcal{M}} w_k \cdot \mathrm{norm}_k(r)$$

subject to:

$$\sum_{k \in \mathcal{M}} w_k = 1, \qquad w_k \geq 0$$

**Step 3 — Select the recommended route**

$$r^{\star} = \arg\min_{r \in R} \mathrm{Score}(r)$$

where $R$ is the set of candidate routes for the shipment. **Lower score is better.**

Minima and maxima are computed **per shipment**, not over the full dataset—so normalization reflects the **relative** relationship among competing options in the same decision problem.

### 3.3. Pareto front

Route \(A\) **dominates** route \(B\) if \(A\) is no worse than \(B\) on every metric and strictly better on at least one metric.

- A **dominated** route is never a rational choice if only the observed metrics matter.
- A weighted sum with \(w_k > 0\) always returns a **Pareto-optimal** point in metric space; the Pareto front mainly supports **explanation and verification**, not a hard filter before scoring.

### 3.4. Why not other approaches?

| Alternative | Why it is not the core method |
|-------------|-------------------------------|
| Multi-objective evolutionary (NSGA-II, …) | Complex, hard to explain; candidate set is already small (3–5 routes) |
| Pure rule-based (“if risk > 0.5 discard”) | Rigid; poor continuous cost–time–risk balancing |
| ML ranking / learning-to-rank | Needs “correct route” labels; synthetic data has no operator ground truth |
| Single-metric optimize | Contradicts the multi-objective requirement |

Weighted Multi-Criteria Scoring is chosen because it is **transparent, explainable, and maps directly to business preference**.

---

## 4. System architecture

### 4.1. Modules and responsibilities

| Module | File | Role |
|--------|------|------|
| Data models | `src/models.py` | `Leg`, `Route`, `Shipment`, `Recommendation`, JSON I/O |
| Dataset generator | `data/generate_dataset.py` | Synthetic data + trade-off archetypes |
| Scoring | `src/scoring.py` | Normalize, weighted score, Pareto, tie-break |
| Recommender | `src/recommender.py` | End-to-end orchestrator |
| Explainer | `src/explainer.py` | Structured natural-language explanations |
| Sensitivity | `src/sensitivity.py` | Weight noise, critical thresholds, Monte Carlo delay |
| Evaluation | `src/evaluation.py` | Batch metrics over the dataset |
| CLI | `main.py` | Command-line interface |
| Demo UI | `app.py` | Interactive Streamlit app |
| Tests | `tests/` | Scenario tests for scoring, recommend, explain, sensitivity, evaluation |

### 4.2. Core data models

- **`Leg`**: one segment (origin → destination, mode, cost, time, delay_prob).
- **`Route`**: ordered legs + aggregated metrics + `archetype` label.
  - `total_cost`, `total_transit_time`: **sum** over legs.
  - `avg_delay_prob`: **mean** delay probability across legs.
  - `congestion_risk`, `geopolitical_risk`: route-level values (from archetype at generation time).
- **`Shipment`**: origin, destination, cargo_type, list of routes.
- **`Recommendation`**: chosen route, scores, breakdowns, Pareto IDs, explanation, weights.

### 4.3. Usage interfaces

```bash
# Recommend for one shipment
python main.py --shipment-id S001 --profile balanced

# Sensitivity + Monte Carlo
python main.py --shipment-id S001 --sensitivity --monte-carlo

# Batch evaluation
python main.py --evaluate

# Demo UI
streamlit run app.py
```

---

## 5. Design decisions

### 5.1. Contextual optimality

**Decision:** The system does **not** assume a single globally best route for every situation. Instead, **weight profiles** encode different operating strategies (cost minimization, speed priority, safety priority, etc.).

| Profile | Business meaning |
|---------|------------------|
| `balanced` | Default balance (cost 0.30, time 0.25, delay 0.20, …) |
| `cost_focused` | Prefer lower cost |
| `speed_focused` | Prefer shorter transit time |
| `safety_focused` | Prefer lower delay and risk |

**Rationale:** Logistics operators change priorities by cargo type (perishable vs bulk), SLA, and risk appetite. Preference must be **configurable** and **explainable**.

### 5.2. Min–max normalization per shipment

**Decision:** Normalize within each shipment’s option set.

**Rationale:**

- Heterogeneous units (USD vs days vs probabilities) cannot be summed raw.
- Comparing “which option is best among the available choices” matters more than absolute scales across the whole network.
- Edge case: all routes share the same value on a metric → `norm = 0` (no discrimination on that metric).

**Implication:** Scores are only **relative within a shipment**; raw scores must not be compared across S001 and S002 as absolute quality.

### 5.3. Deterministic tie-break on equal scores

**Decision:** When multiple routes share the same `Score`, prefer in order:

1. Lower `total_cost`  
2. Lower `total_transit_time`  
3. Lower `avg_delay_prob`  
4. Lower `congestion_risk`  
5. Lower `geopolitical_risk`  
6. Lexicographically smaller `route_id`  

**Rationale:** Avoid dependence on dict/list order (non-determinism). Cost-first tie-break matches common operational practice; the final step guarantees reproducibility.

### 5.4. Pareto as an explanation layer, not a hard gate

**Decision:** Score all routes; use Pareto to:

- Label dominated routes in the output
- Confirm the recommendation lies on the Pareto front
- Provide operator warnings

**Rationale:** With a positive-weight weighted sum, the optimum is already Pareto-optimal. Hard-filtering before scoring does not change the winner but discards “why was route X eliminated?” information.

### 5.5. Template-based explainability (no LLM)

**Decision:** The explanation module uses **template-based explanation** rather than an LLM, combined with numeric comparisons:

- Route summary + score  
- Per-metric contribution breakdown  
- Runner-up comparison (better/worse per criterion)  
- Highlight best / weakest ranks  
- High-risk alerts (> 0.6) and dominated routes  
- Archetype label when available  

**Rationale:** Outputs are deterministic, testable, and reproducible across runs; no external API; suitable for academic/demo and logistics audit; avoids black-box language models inventing reasons.

### 5.6. Sensitivity and uncertainty

**Decision:** Three analysis layers:

| Layer | Mechanism | Purpose |
|-------|-----------|---------|
| Weight perturbation | ±`variation` (multi-step), renormalize remaining weights | Does a small preference shift flip the choice? |
| Critical threshold | Smallest delta that flips the decision per metric | “How much more cost weight until another route wins?” |
| Monte Carlo delay | Relative ±20% noise on `avg_delay_prob` | Robustness when delay estimates are uncertain |

Stability labels: **stable** / **sensitive** / **fragile** by how often perturbations flip the recommendation.

**Rationale:** The assignment highlights sensitivity and uncertainty. The system not only “picks a route” but also reports **how trustworthy that pick is under parameter change**.

### 5.7. Synthetic data with archetypes

**Decision:** Not pure random generation; each route is tagged with a **trade-off archetype**:

| Archetype | Design intent |
|-----------|---------------|
| `cheap_slow` | Low cost, long transit, moderate risk |
| `fast_expensive` | High cost, short transit, low risk |
| `balanced` | Mid-range on all dimensions |
| `risky_shortcut` | Relatively cheap/fast but high risk |
| `premium_safe` | Expensive, very low risk |

Each shipment always includes at least `cheap_slow`, `fast_expensive`, and `balanced` so trade-offs are meaningful.

**Rationale:** Supports scenario testing, explanations, and **trade-off coverage** reporting (which archetypes win under each profile).

### 5.8. Aggregating leg metrics to the route

| Route metric | Aggregation | Design rationale |
|--------------|-------------|------------------|
| Cost | Sum | Linear cost accumulation |
| Transit time | Sum | Sequential legs (not parallel) |
| Delay probability | Mean leg delay | Simple, explainable proxy; avoids complex dependence models |
| Congestion / geo risk | Sampled by archetype (route-level) | Corridor/region-level risk, not only per leg |

**Why mean for delay:** \(1 - \prod(1-p_i)\) is more accurate under independent leg delays, but requires independence assumptions and is harder to communicate. The mean is a stable proxy for relative ranking.

### 5.9. Technology choices

- **Python 3.10+**, type hints, dataclasses, Google-style docstrings  
- No mandatory ML stack; core needs standard library + pytest  
- Streamlit for demo; pandas/plotly reserved for visualization  

**Rationale:** Fewer dependencies, easy to grade, reproducible (fixed seed `42` when generating data).

---

## 6. Synthetic data

### 6.1. Scale

- **30 shipments**
- **3–5 routes per shipment** (~120+ routes; seed-42 generation: **124 routes**)
- **10 international corridors** cycled (e.g. Shanghai→Rotterdam, Mumbai→New York, …)
- Diverse cargo types (electronics, pharma-like, garments, …)—metadata only; no cargo-specific scoring rules yet

### 6.2. Building trade-offs

1. Select illustrative real-world corridors and hub chains.  
2. Assign an archetype → sample cost/time/delay/risk in predefined ranges.  
3. Allocate cost/time across legs with normalized random splits.  
4. Bias transport mode by archetype (e.g. more air for `fast_expensive`; sea for `cheap_slow`).  
5. Persist portable JSON (`data/shipments.json`).

### 6.3. Reproducibility

`SEED = 42` in the generator ensures the dataset can be regenerated across runs (same generator version).

---

## 7. Evaluation method

Because this is a **decision** problem, there is no single “correct route” label. Evaluation uses:

### 7.1. Metrics

| Metric | Meaning | Measurement |
|--------|---------|-------------|
| **Determinism** | Same input → same output | Run recommend twice and match |
| **Pareto compliance** | Recommendation lies on the Pareto front | % of shipments |
| **Profile switch rate** | Changing profile changes the route | % of shipments where profiles disagree |
| **Sensitivity stability** | Distribution of stable/sensitive/fragile | Weight ±10% (and multi-step) |
| **Archetype win rate** | Trade-off coverage | Distribution of winning archetypes |
| **Mean score gap** | Distance between #1 and #2 | Mean (score_2 − score_1) |
| **Scenario unit tests** | Expected behaviours | Dominant route; cost vs speed; Pareto; explanation content |

### 7.2. Scenario unit tests

- A route that dominates on all metrics is always selected.  
- `cost_focused` vs `speed_focused` on a clear trade-off choose differently.  
- Normalization edge cases (min=max, single route).  
- Sensitivity: dominated-style extremes stay stable; renormalized weights sum to 1.  
- Monte Carlo: reproducible with a fixed seed.

Run: `pytest tests/` — all tests should pass before demos.

---

## 8. Experimental results on the dataset

Figures below come from `python main.py --evaluate` with the **balanced** profile on the seed-42 dataset (30 shipments, 124 routes). They illustrate system behaviour; they are **not** industrial benchmarks.

| Indicator | Value (balanced) |
|-----------|------------------|
| Pareto compliance | **100%** (30/30) |
| Determinism | **OK** |
| Mean score gap (#1 vs #2) | ~0.10 |
| Profile switch rate (4 profiles) | **~93%** of shipments |
| Stability: stable / sensitive / fragile | ~47% / ~30% / ~23% |
| Winning archetypes (balanced) | `fast_expensive` majority (~80%), then `balanced`, `premium_safe` |

### Interpretation

1. **100% Pareto compliance** matches theory for a positive-weight weighted sum.  
2. **High switch rate** shows real trade-offs: different preferences → different decisions.  
3. **~53%** of shipments are sensitive or fragile: many decisions sit near a boundary; operators should read the sensitivity report before locking preferences.  
4. Under **Balanced**, the system tends to prefer **faster, safer** routes (`fast_expensive`). This is a **direct consequence** of assigning more total weight to time and risk (~0.70) than to cost (0.30)—not an algorithmic bias error. A `cost_focused` profile shifts selections toward cheaper options.

---

## 9. System limitations

### 9.1. Methodological limitations

| Limitation | Detail | Impact |
|------------|--------|--------|
| **Subjective weights** | Weights chosen by designer/operator, not learned from data | Two organizations may “optimize” differently on the same options |
| **Weighted Sum Scalarization** | Linear weighted sum only represents solutions on the **convex** part of the Pareto front | Some non-convex compromise solutions may never win even if reasonable |
| **Normalization over the current option set** | Scores depend on the present alternatives | Adding/removing an option can change rankings—**Rank Reversal** |
| **No non-linear utility / hard constraints** | e.g. “delay > 0.3 is unacceptable” is not hard-coded | Business hard rules need extra filtering |

### 9.2. Data limitations

| Limitation | Detail |
|------------|--------|
| **Synthetic** | Does not reflect real freight rates, schedules, or geopolitical risk |
| **Risk assigned by archetype** | Congestion/geo not derived from real hub/political maps |
| **Mean leg delay** | Ignores delay correlation across legs and bottleneck effects |
| **Illustrative modes** | Heuristic mode bias by archetype; not true mode optimization |
| **Cargo type not in scoring** | Metadata only; no automatic “perishable → higher time/delay weight” rule |

### 9.3. Functional limitations

| Limitation | Detail |
|------------|--------|
| **No pathfinding** | Only ranks given routes; does not invent new paths |
| **No capacity / booking / multi-shipment** | Decision unit = one independent shipment |
| **Simple Monte Carlo** | Only noisifies `avg_delay_prob`; no full joint cost/time/risk uncertainty |
| **Discrete critical thresholds** | Fixed step sweeps (e.g. 0.01), not closed-form solutions |
| **Fixed explanation templates** | Not personalized by operator role; fixed phrasing |
| **No human baseline evaluation** | Not compared to real logistics experts’ choices |

### 9.4. Technical / operational limitations

- Streamlit demo needs extra dependencies; core CLI runs independently.  
- No persisted user preferences, auth, or production audit logs.  
- No HTTP API; external integration needs an extra service layer.  
- Advanced visualization (radar charts, Pareto scatter) is not required in the core.

### 9.5. Risks of misinterpretation

1. Treating a lower score on shipment A vs B as “A is better” — **wrong** (scores are relative within a shipment).  
2. Treating a recommendation as “absolutely optimal” without reading the weight profile — **missing context**.  
3. Ignoring **fragile/sensitive** labels and applying the choice mechanically — decisions may not hold under small preference or delay-estimate shifts.

---

## 10. Future work

The following are **not required** for the current assignment but address stated limitations:

1. **Hard constraints:** drop routes that violate SLA (max time, max risk) before scoring.  
2. **Cargo-aware profiles:** map `cargo_type` → default weights.  
3. **Richer delay aggregation:** \(1-\prod(1-p_i)\) or bottleneck max; compare ranking impact.  
4. **Hub-linked geo risk:** lookup tables by port/corridor (Suez, Cape, …).  
5. **Interactive Pareto UI:** let operators pick a point on the front instead of one recommendation only.  
6. **Weight calibration:** expert elicitation or inverse optimization from historical decisions.  
7. **Human A/B evaluation:** measure explanation usefulness and agreement rates.

---

## 11. Conclusion

Shipment Route Optimization & Recommendation System implements a **transparent, reproducible, and verifiable** decision-support process for multi-criteria shipment routing by combining multi-criteria scoring, data normalization, Pareto analysis, explanation, and sensitivity assessment:

- **Approach:** Weighted Multi-Criteria Scoring + Min–Max normalization + Pareto context + template explanation + sensitivity/uncertainty analysis.  
- **Key design decisions:** contextual optimality via configurable preference; per-shipment normalization; deterministic tie-break; archetype-tagged synthetic data; no LLM/external API dependency.  
- **Main limitations:** subjective weights, Weighted Sum Scalarization, synthetic data, no pathfinding, simplified uncertainty models.

The design meets the goal of an **explainable Decision Support System**, while openly acknowledging limits of data, scalarization method, and functional scope—and while demonstrating awareness of trade-offs, conflicting objectives, and sensitivity in logistics decisions.

---

## Appendix A — Requirement ↔ module mapping

| Assignment requirement | Module / artifact |
|------------------------|-------------------|
| Evaluate multiple routes | `src/scoring.py`, CLI comparison table |
| Recommend by criteria | `src/recommender.py`, weight profiles |
| Explain preference | `src/explainer.py` |
| Define “optimal” | Sections 3 & 5.1 of this report; `WEIGHT_PROFILES` |
| Synthetic dataset 20–50 × 3–5 | `data/generate_dataset.py`, `shipments.json` |
| Trade-offs / sensitivity | Archetypes + `src/sensitivity.py` |
| Evaluation | `src/evaluation.py`, `tests/`, Sections 7–8 |

## Appendix B — Quick conventions

- Currency: **USD**  
- Time: **days**  
- Probabilities / risk: **[0, 1]**  
- Score: approximately **[0, 1]**, **lower is better**  
- Generator seed: **42**  
- Risk alert threshold in explainer: **> 0.6**

## Appendix C — Commands to reproduce results

```bash
pip install -r requirements.txt
python data/generate_dataset.py
pytest tests/ -v
python main.py --evaluate
python main.py --shipment-id S001 --sensitivity --monte-carlo
```

