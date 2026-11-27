"""looseleaf_sim — discrete-event simulator and scheduling policies for
cell-level GPU scheduling in LooseLeaf.

Layout:
  model.py          request / session / host records, the cost model, SchedState
  features.py       static cell features (AST): loop trip counts, work counts, sizes
  predictor.py      runtime predictors: oracle, EWMA, session mean, class prior,
                    loop-steps hint, learned (GPU-trained MLP), hybrid
  prefetch_gate.py  cold-prefetch admission: off / always / selective
  policies.py       the scheduling policies, pure functions over model.py
                    (no engine imports, so the backend can import them)
  engine.py         the event-driven simulator (residency, GPU sharing, monitor)
  workload.py       synthetic and corpus-driven closed-loop users, JSONL replay
  metrics.py        latency / utilization / fairness / cache / predictor summaries
  monitor.py        the event-log format shared with the testbed
  cli.py            run / sweep / ablate / gates commands
"""
from looseleaf_sim.model import Cell, CostModel, Request, RUN, PREFETCH
from looseleaf_sim.policies import make_policy, POLICY_NAMES
from looseleaf_sim.prefetch_gate import make_gate, GATE_NAMES
from looseleaf_sim.predictor import make_predictor
from looseleaf_sim.engine import Simulator, SimConfig
from looseleaf_sim.metrics import summarize

__all__ = [
    "Cell", "CostModel", "Request", "RUN", "PREFETCH",
    "make_policy", "POLICY_NAMES", "make_gate", "GATE_NAMES", "make_predictor",
    "Simulator", "SimConfig", "summarize",
]
