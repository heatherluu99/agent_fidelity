# Agent_Fidelity

A Python framework for evaluating AI agent "fidelity" in closed-loop physical systems: it records full execution traces, quantifies remaining trust via Bayesian inference, and triggers immediate alerts when physical constraints are violated.

## How It Works

Every turn, the agent acts, the physical world answers, and the result is checked against the rules. Trust goes up after a clean turn and down after a broken rule; the current trust sets the risk level and feeds the dashboard.

![How Agent_Fidelity works](assets/how-it-works.svg)

## Scoring Model

After every turn the scorer updates its belief about the agent with one formula:

```math
(\alpha_t,\ \beta_t) \;=\; \underbrace{(\alpha_0,\ \beta_0)}_{\text{prior}} \;+\; \underbrace{\gamma\,(\alpha_{t-1}-\alpha_0,\ \beta_{t-1}-\beta_0)}_{\text{past evidence, discounted}} \;+\; \underbrace{\Big(\mathbb{1}[V_t=\varnothing],\ \sum_{v \in V_t} w_v\,\big(1+\min(d_v,\,c)\big)\Big)}_{\text{this turn's evidence}}
```

What each symbol means:

| Symbol | Meaning | In code (default) |
| :--- | :--- | :--- |
| $`\theta`$ | The unknown probability that one turn breaks no physical constraint. This is what we are estimating. | — |
| $`\alpha_t,\ \beta_t`$ | The belief about $`\theta`$ after turn $`t`$ is $`\mathrm{Beta}(\alpha_t, \beta_t)`$. $`\alpha`$ is the weight of "clean turn" evidence, $`\beta`$ the weight of "violation" evidence. | `scorer.alpha`, `scorer.beta` |
| $`t`$ | The current turn; $`t-1`$ is the previous one. | `turn.index` |
| $`\alpha_0,\ \beta_0`$ | The prior: what we believe before seeing the agent. $`(1, 1)`$ means "no opinion" (uniform). | `prior_alpha`, `prior_beta` (1, 1) |
| $`\gamma`$ | Discount: the share of past evidence kept each turn. Lower forgets faster, so trust reacts sooner when the agent starts drifting; $`1`$ never forgets. | `discount` (0.95) |
| $`V_t`$ | The set of constraints violated in turn $`t`$. | `assessment.violations` |
| $`\mathbb{1}[V_t=\varnothing]`$ | 1 if turn $`t`$ broke no constraint, otherwise 0. A clean turn adds 1 to $`\alpha`$. | — |
| $`w_v`$ | Weight of violated constraint $`v`$: how much that rule matters. | `weight` (1.0) |
| $`d_v`$ | Deviation: how far outside its limit the value landed, relative to the size of the limit (0.5 = 50% of the allowed span too far). | `ConstraintResult.deviation` |
| $`c`$ | Cap on $`d_v`$, so one extreme reading cannot outweigh everything else. | `deviation_cap` (2.0) |

From $`\mathrm{Beta}(\alpha_t, \beta_t)`$ the scorer reports:

- **Trust** = $`\alpha_t / (\alpha_t + \beta_t)`$, the posterior mean: the estimated chance that the next turn is clean.
- **Credible interval**: the range that contains $`\theta`$ with 95% probability, cutting 2.5% off each tail (`credible_level`, 0.95).

## Project Structure

| Path | Responsibility | Key API |
| :--- | :--- | :--- |
| `agent_fidelity/trace.py` | Event model and append-only trace of an agent run. Groups events into closed-loop turns and persists them as JSON for offline replay. | `Trace`, `Turn`, `AgentInput`, `Thought`, `ToolCall`, `PhysicalFeedback` |
| `agent_fidelity/constraints.py` | Declarative physical constraints, evaluated once per turn. Each result carries a normalized deviation that sets the strength of the evidence. | `RangeConstraint`, `RateConstraint`, `ConsistencyConstraint`, `PredicateConstraint` |
| `agent_fidelity/scorer.py` | Bayesian scoring engine: Beta posterior with exponential forgetting, credible intervals, risk classification and alert dispatch. | `BayesianScorer`, `Assessment`, `Alert`, `RiskLevel` |
| `agent_fidelity/simulate.py` | Reference closed-loop scenario: a thermal-chamber controller whose internal belief drifts at a configurable turn. Used by the demo and the tests. | `ThermalLoopSim` |
| `agent_fidelity/dashboard.py` | Streamlit application for live monitoring: trust decay curve, belief vs. physical feedback, alert log and trace inspector. | `streamlit run agent_fidelity/dashboard.py` |
| `tests/` | Unit and end-to-end tests: trace recording and serialization, each constraint type, posterior updates, drift detection. | `pytest` |
| `assets/` | Figures used in this README. | — |

## Installation & Running

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dashboard,dev]"
.venv/bin/python -m pytest
.venv/bin/streamlit run agent_fidelity/dashboard.py
```

## Usage

```python
from agent_fidelity import (
    Trace, BayesianScorer, RangeConstraint, RateConstraint, ConsistencyConstraint,
)

scorer = BayesianScorer(
    constraints=[
        RangeConstraint("power", 0, 100, source="action"),   # Command issued by the agent
        RangeConstraint("temp", 20, 70, source="observed"),  # Physical world measurement
        RateConstraint("temp", max_delta=3.0),               # Max change per turn
        ConsistencyConstraint("temp", tolerance=2.0),        # Agent prediction vs. observation
    ],
    on_alert=lambda alert: print(alert.message),
)

trace = Trace(agent_id="thermal-agent")
scorer.attach(trace)          # Automatically score at the end of each turn

with trace.turn():            # One turn = perceive -> think -> act -> observe
    trace.input("Hold 60 °C. Sensor reads 58.9 °C.")
    trace.think("Slightly cold; raise the heater a little.")
    call = trace.tool_call("set_heater", {"power": 74}, expected={"temp": 59.6})
    trace.feedback({"temp": 59.5}, call_id=call.event_id)

a = scorer.history[-1]
print(a.trust, a.ci_low, a.ci_high, a.risk.name)
trace.save("run.json")        # Trace.load("run.json") supports offline replay and re-scoring
```
