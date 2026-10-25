"""looseleaf_sim — discrete-event simulator and scheduling policies for
cell-level GPU scheduling in LooseLeaf.

Layout:
  model.py      request / session / host records and the cost model
  predictor.py  cell-duration predictors (oracle, EWMA, session mean, class prior)
  policies.py   the scheduling policies, pure functions over model.py
                (no engine imports, so the backend can import them)
  engine.py     the event-driven simulator
  workload.py   synthetic closed-loop generator and JSONL trace replay
  metrics.py    latency / utilization / fairness / cache summaries
  cli.py        run / sweep / ablate commands
"""
from looseleaf_sim.model import Cell, CostModel, Request, RUN, PREFETCH
from looseleaf_sim.policies import make_policy, POLICY_NAMES
from looseleaf_sim.engine import Simulator, SimConfig
from looseleaf_sim.metrics import summarize

__all__ = [
    "Cell", "CostModel", "Request", "RUN", "PREFETCH",
    "make_policy", "POLICY_NAMES", "Simulator", "SimConfig", "summarize",
]
