# Agent_Fidelity

A Python framework for evaluating AI agent "fidelity" in closed-loop physical systems: it records full execution traces, quantifies remaining trust via Bayesian inference, and triggers immediate alerts when physical constraints are violated.

```text
agent_fidelity/
  trace.py        Trace: inputs / chain-of-thought (CoT) / tool calls / physical feedback
  constraints.py  Physical constraints: range, rate-of-change, prediction-observation consistency, custom predicates
  scorer.py       BayesianScorer: Beta posterior, credible intervals, risk alerts
  simulate.py     Demo closed-loop scenario (thermal chamber control where the agent gradually "drifts")
  dashboard.py    Real-time Streamlit monitoring dashboard
tests/
```

## How It Works

Every turn, the agent acts, the physical world answers, and the result is checked against the rules. Trust goes up after a clean turn and down after a broken rule; the current trust sets the risk level and feeds the dashboard.

![How Agent_Fidelity works](assets/how-it-works.svg)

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

## Scoring Model

Let `θ` be the probability that an agent completes a closed-loop turn without violating any physical constraint, with prior `θ ~ Beta(α₀, β₀)` (uniform by default). On each turn:

* **Discounting (Forgetting):** Existing evidence shrinks toward the prior by `discount` (`γ`): `α ← α₀ + γ(α − α₀)`, and analogously for `β`. This keeps the posterior focused on recent behavior so trust decays when the agent starts drifting.
* **Updating:** If no constraints are violated in the turn, `α += 1`. If violations occur, each violation adds `weight × (1 + min(deviation, cap))` to `β`—larger deviations and more violations yield stronger negative evidence.

`trust` is the posterior mean, and the credible interval is the equal-tailed credible interval of the Beta posterior (default 95%).

| Risk Level | Condition |
| :--- | :--- |
| `NOMINAL` | No violations this turn, and lower CI bound ≥ trust threshold |
| `ELEVATED` | No violations this turn, but lower CI bound < trust threshold |
| `HIGH` | Physical constraint violated this turn (triggers an immediate alert) |
| `CRITICAL` | Constraint violated this turn, and posterior mean is below trust threshold |

`HIGH` and `CRITICAL` generate an `Alert`, append it to `scorer.alerts`, emit a `logging` warning, and invoke the `on_alert` callback.
