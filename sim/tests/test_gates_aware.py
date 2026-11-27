"""Prefetch gates and the v2 LooseLeaf-aware policy."""
from __future__ import annotations

from conftest import PREFETCH, RUN, cell

from looseleaf_sim.model import (
    BUSY, IDLE, RESERVED, CostModel, HostState, Request, SchedState, SessionState,
)
from looseleaf_sim.policies import make_policy
from looseleaf_sim.predictor import OraclePredictor
from looseleaf_sim.prefetch_gate import SelectiveGate, make_gate


def _state(hosts, sessions, *, usage=None, queued=(), pf=None, now=100.0, reserve=0):
    usage = usage or {}
    return SchedState(now=now, hosts=hosts, sessions=sessions, cost=CostModel(),
                      predictor=OraclePredictor(), usage=lambda u: usage.get(u, 0.0),
                      priority={}, reserve=reserve, queued_run_sessions=set(queued),
                      prefetch_stats=pf or {})


def _req(rid, kind, c, sid, user, arrival):
    return Request(rid=rid, kind=kind, cell=c, session=sid, user=user, arrival=arrival)


def _host(statuses):
    """One host whose slots are held by sessions in the given statuses
    (``None`` = a free slot)."""
    h = HostState("h0", len(statuses))
    sessions = {}
    for i, st in enumerate(statuses):
        if st is None:
            continue
        s = SessionState(sid=f"v{i}", user=f"vu{i}", home_host="h0", worker_host="h0",
                         status=st, loaded_bytes=(i + 1) * 10**8, last_access=float(i))
        sessions[s.sid] = s
        h.sessions.add(s.sid)
    return {"h0": h}, sessions


# ----------------------------------------------------------------------
# gates
# ----------------------------------------------------------------------
def test_off_and_always_gates():
    hosts, sessions = _host([None, None])
    p = _req(1, PREFETCH, cell("a"), "sp", "up", 1.0)
    st = _state(hosts, sessions)
    assert make_policy("fifo", gate=make_gate("off")).next([p], st) is None
    assert make_policy("fifo", gate=make_gate("always")).next([p], st).mode == "spawn"


def test_selective_gate_blocks_while_runs_are_queued():
    hosts, sessions = _host([None, None])
    p = _req(1, PREFETCH, cell("a"), "sp", "up", 1.0)
    pol = make_policy("sjf", gate=make_gate("selective"))
    assert pol.next([p], _state(hosts, sessions)).mode == "spawn"
    assert pol.next([p], _state(hosts, sessions, queued={"someone"})) is None


def test_selective_gate_blocks_at_high_demand():
    hosts, sessions = _host([BUSY, BUSY, BUSY, None])        # 3/4 busy = 0.75 → allowed
    p = _req(1, PREFETCH, cell("a"), "sp", "up", 1.0)
    pol = make_policy("sjf", gate=SelectiveGate(max_busy_frac=0.75))
    assert pol.next([p], _state(hosts, sessions)) is not None
    pol = make_policy("sjf", gate=SelectiveGate(max_busy_frac=0.5))
    assert pol.next([p], _state(hosts, sessions)) is None


def test_selective_gate_needs_useful_speculation():
    hosts, sessions = _host([None])
    p = _req(1, PREFETCH, cell("a"), "sp", "spammer", 1.0)
    pol = make_policy("sjf", gate=make_gate("selective"))
    assert pol.next([p], _state(hosts, sessions, pf={"spammer": [1, 10]})) is None
    assert pol.next([p], _state(hosts, sessions, pf={"spammer": [8, 10]})) is not None
    # fewer than three prefetches: benefit of the doubt
    assert pol.next([p], _state(hosts, sessions, pf={"spammer": [0, 2]})) is not None


def test_selective_gate_never_displaces_a_reserved_worker():
    hosts, sessions = _host([RESERVED])
    p = _req(1, PREFETCH, cell("a"), "sp", "up", 1.0)
    st = _state(hosts, sessions)
    assert make_policy("sjf", gate=make_gate("always")).next([p], st).victim == "v0"
    assert make_policy("sjf", gate=make_gate("selective")).next([p], st) is None
    hosts, sessions = _host([IDLE])
    assert make_policy("sjf", gate=make_gate("selective")).next([p], _state(hosts, sessions)).victim == "v0"


def test_runs_ignore_the_gate():
    hosts, sessions = _host([RESERVED])
    r = _req(1, RUN, cell("a"), "sr", "ur", 1.0)
    st = _state(hosts, sessions, queued={"x"})
    assert make_policy("sjf", gate=make_gate("off")).next([r], st).victim == "v0"


# ----------------------------------------------------------------------
# aware v2
# ----------------------------------------------------------------------
def test_aware_v2_is_sjf_across_buckets():
    hosts, sessions = _host([IDLE])
    long_ = _req(1, RUN, cell("long", exec_s=60.0), "sa", "light", 0.0)
    short = _req(2, RUN, cell("short", exec_s=1.0), "sb", "heavy", 50.0)
    st = _state(hosts, sessions, usage={"heavy": 1000.0, "light": 0.0}, now=60.0)
    assert make_policy("aware").next([long_, short], st).request is short


def test_aware_v2_fair_tiebreak_inside_a_bucket():
    hosts, sessions = _host([IDLE])
    a = _req(1, RUN, cell("a", exec_s=10.0), "sa", "heavy", 0.0)
    b = _req(2, RUN, cell("b", exec_s=11.0), "sb", "light", 5.0)   # same log2 bucket as a
    st = _state(hosts, sessions, usage={"heavy": 500.0, "light": 3.0}, now=10.0)
    assert make_policy("aware").next([a, b], st).request is b
    assert make_policy("aware", fair_tiebreak=False).next([a, b], st).request is a
    assert make_policy("aware", bucket_base=1.0).next([a, b], st).request is a   # exact SJF


def test_aware_v2_starvation_guard():
    hosts, sessions = _host([IDLE])
    old = _req(1, RUN, cell("old", exec_s=20.0), "so", "uo", 0.0)
    new = _req(2, RUN, cell("new", exec_s=1.0), "sn", "un", 199.0)
    pol = make_policy("aware", w_cost=0.0, age_factor=4.0, age_floor_s=30.0)
    # old waited 100 s < 4*20+30 = 110 → plain SJF picks the short one
    assert pol.next([old, new], _state(hosts, sessions, now=100.0)).request is new
    # waited 200 s > 110 → aged, goes first
    assert pol.next([old, new], _state(hosts, sessions, now=200.0)).request is old


def test_aware_v2_runs_before_prefetches_and_uses_selective_gate():
    hosts, sessions = _host([IDLE])
    p = _req(1, PREFETCH, cell("p", exec_s=0.1), "sp", "up", 0.0)
    r = _req(2, RUN, cell("r", exec_s=50.0), "sr", "ur", 50.0)
    st = _state(hosts, sessions, now=60.0)
    pol = make_policy("aware")
    assert pol.gate.name == "selective"
    assert pol.next([p, r], st).request is r


def test_aware_v2_prefers_cheap_start_across_hosts():
    hosts, sessions = _host([IDLE])
    hosts["h1"] = HostState("h1", 1)
    big = _req(1, RUN, cell("big", restore_bytes=4 * 10**9), "sb", "ub", 1.0)
    sessions["sb"] = SessionState("sb", "ub", home_host="h0")
    d = make_policy("aware").next([big], _state(hosts, sessions))
    assert d.host == "h0" and d.mode == "evict"


def test_policies_with_gates_keep_engine_invariants():
    from looseleaf_sim.engine import SimConfig, Simulator
    from looseleaf_sim.workload import SyntheticWorkload, make_profiles
    for name in ("sjf", "aware", "fifo"):
        for gate in ("always", "selective"):
            cfg = SimConfig(hosts=(("h0", 2), ("h1", 2)), duration_s=900.0, warmup_s=0.0,
                            check_invariants=True, seed=4, monitor_interval_s=10.0)
            wl = SyntheticWorkload(make_profiles(10, think_mean_s=5.0, spec_users=1, spec_per_min=20.0), seed=4)
            res = Simulator(cfg, make_policy(name, gate=make_gate(gate)), wl).run()
            done = [r for r in res.requests if r.kind == RUN and r.finished is not None]
            assert done, (name, gate)
            assert len(res.timeseries) == 91
            assert all(row["free"] >= 0 for row in res.timeseries)


def test_interactive_reserve_holds_back_long_runs_only():
    hosts, sessions = _host([None, IDLE])             # 1 free + 1 evictable = 2 available
    long_ = _req(1, RUN, cell("long", exec_s=60.0), "sl", "ul", 1.0)
    short = _req(2, RUN, cell("short", exec_s=1.0), "ss", "us", 2.0)

    def st(k):
        s = _state(hosts, sessions)
        s.interactive_reserve, s.long_threshold_s = k, 10.0
        return s
    assert make_policy("fifo").next([long_], st(1)).request is long_   # 2 available > 1
    assert make_policy("fifo").next([long_], st(2)) is None              # would eat the reserve
    assert make_policy("fifo").next([long_, short], st(2)).request is short
    assert make_policy("aware").next([long_], st(2)) is None


def test_interactive_reserve_in_engine_keeps_short_cells_fast():
    from looseleaf_sim.engine import SimConfig, Simulator
    from looseleaf_sim.metrics import summarize
    from looseleaf_sim.workload import SyntheticWorkload, make_profiles

    def go(k):
        cfg = SimConfig(hosts=(("h0", 4),), duration_s=3600.0, warmup_s=300.0, seed=6,
                        interactive_reserve=k, long_threshold_s=10.0)
        wl = SyntheticWorkload(make_profiles(14, think_mean_s=15.0, p_training=0.3), seed=6)
        return summarize(Simulator(cfg, make_policy("fifo"), wl, predictor=OraclePredictor()).run())
    base, held = go(0), go(1)
    assert held["start_p95_inference"] < base["start_p95_inference"]
    assert held["start_p95_training"] > base["start_p95_training"]


def test_aware_v2_hrrn_prefers_short_but_ages_long():
    hosts, sessions = _host([IDLE])
    long_ = _req(1, RUN, cell("long", exec_s=20.0), "sl", "ul", 0.0)
    short = _req(2, RUN, cell("short", exec_s=1.0), "ss", "us", 9.0)
    pol = make_policy("aware", age_mode="hrrn", w_cost=0.0)
    # t=10: long ratio (10+20)/20 = 1.5, short (1+1)/1 = 2.0 -> short first
    assert pol.next([long_, short], _state(hosts, sessions, now=10.0)).request is short
    # t=100: long (100+20)/20 = 6.0 beats a fresh short arriving at 99.5 (1.5)
    fresh = _req(3, RUN, cell("fresh", exec_s=1.0), "sf", "uf", 99.5)
    assert pol.next([long_, fresh], _state(hosts, sessions, now=100.0)).request is long_


def test_aware_v2_starvation_cap_overrides_interactive_reserve():
    hosts, sessions = _host([None, IDLE])                 # 2 available slots
    long_ = _req(1, RUN, cell("long", exec_s=60.0), "sl", "ul", 0.0)

    def st(now):
        s = _state(hosts, sessions, now=now)
        s.interactive_reserve, s.long_threshold_s = 2, 10.0
        return s
    pol = make_policy("aware")                            # aged after 8 x ~60 s + 30 s
    assert pol.next([long_], st(100.0)) is None           # young long run: held back by the reserve
    assert pol.next([long_], st(1000.0)).request is long_ # past the cap: served despite the reserve
