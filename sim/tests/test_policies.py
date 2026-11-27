from __future__ import annotations

from conftest import PREFETCH, RUN, cell

from looseleaf_sim.model import (
    IDLE, RESERVED, CostModel, HostState, Request, SchedState, SessionState,
)
from looseleaf_sim.policies import make_policy
from looseleaf_sim.predictor import OraclePredictor


def _state(hosts, sessions, *, usage=None, priority=None, reserve=0, queued=(), pf=None, now=100.0):
    usage = usage or {}
    return SchedState(now=now, hosts=hosts, sessions=sessions, cost=CostModel(),
                      predictor=OraclePredictor(), usage=lambda u: usage.get(u, 0.0),
                      priority=priority or {}, reserve=reserve,
                      queued_run_sessions=set(queued), prefetch_stats=pf or {})


def _req(rid, kind, c, sid, user, arrival):
    return Request(rid=rid, kind=kind, cell=c, session=sid, user=user, arrival=arrival)


def _full_host(n_idle=1):
    """One host, n slots all held by idle sessions."""
    h = HostState("h0", n_idle)
    sessions = {}
    for i in range(n_idle):
        s = SessionState(sid=f"v{i}", user=f"vu{i}", home_host="h0", worker_host="h0",
                         status=IDLE, loaded_bytes=(i + 1) * 10**8, last_access=float(i))
        sessions[s.sid] = s
        h.sessions.add(s.sid)
    return {"h0": h}, sessions


def test_fifo_orders_by_arrival():
    hosts, sessions = _full_host(1)
    a = _req(1, RUN, cell("a", exec_s=50), "sa", "ua", 10.0)
    b = _req(2, RUN, cell("b", exec_s=1), "sb", "ub", 5.0)
    d = make_policy("fifo").next([a, b], _state(hosts, sessions))
    assert d.request is b and d.mode == "evict" and d.victim == "v0"


def test_sjf_orders_by_predicted_duration():
    hosts, sessions = _full_host(1)
    a = _req(1, RUN, cell("a", exec_s=50), "sa", "ua", 1.0)
    b = _req(2, RUN, cell("b", exec_s=1), "sb", "ub", 5.0)
    d = make_policy("sjf").next([a, b], _state(hosts, sessions))
    assert d.request is b


def test_fair_share_prefers_least_attained_user():
    hosts, sessions = _full_host(1)
    a = _req(1, RUN, cell("a"), "sa", "heavy", 1.0)
    b = _req(2, RUN, cell("b"), "sb", "light", 5.0)
    d = make_policy("fair").next([a, b], _state(hosts, sessions, usage={"heavy": 500.0, "light": 3.0}))
    assert d.request is b


def test_static_priority_then_fifo():
    hosts, sessions = _full_host(1)
    a = _req(1, RUN, cell("a"), "sa", "ua", 1.0)
    b = _req(2, RUN, cell("b"), "sb", "ub", 5.0)
    c = _req(3, RUN, cell("c"), "sc", "uc", 9.0)
    st = _state(hosts, sessions, priority={"ub": 5, "uc": 5})
    d = make_policy("priority").next([a, b, c], st)
    assert d.request is b


def test_greedy_dual_victim_order_idle_before_reserved_min_L():
    h = HostState("h0", 3)
    sessions = {
        "r": SessionState("r", "u", worker_host="h0", status=RESERVED, loaded_bytes=1, last_access=0),
        "big": SessionState("big", "u", worker_host="h0", status=IDLE, loaded_bytes=10**9, last_access=0),
        "small": SessionState("small", "u", worker_host="h0", status=IDLE, loaded_bytes=10**8, last_access=9),
    }
    h.sessions.update(sessions)
    st = _state({"h0": h}, sessions)
    assert [s.sid for s in st.victims("h0")] == ["small", "big", "r"]


def test_free_slot_beats_eviction_and_home_host_first():
    h0 = HostState("h0", 1)
    h1 = HostState("h1", 1)
    sessions = {"sa": SessionState("sa", "ua", home_host="h1")}
    a = _req(1, RUN, cell("a"), "sa", "ua", 1.0)
    d = make_policy("fifo").next([a], _state({"h0": h0, "h1": h1}, sessions))
    assert d.host == "h1" and d.mode == "spawn"


def test_reserve_gates_prefetch_spawn_and_evict():
    h = HostState("h0", 2)
    sessions = {"v": SessionState("v", "vu", worker_host="h0", status=IDLE)}
    h.sessions.add("v")
    p = _req(1, PREFETCH, cell("a"), "sp", "up", 1.0)
    st = _state({"h0": h}, sessions, reserve=1)
    assert make_policy("fifo").next([p], st) is None      # 1 free == reserve → no
    st = _state({"h0": h}, sessions, reserve=0)
    assert make_policy("fifo").next([p], st).mode == "spawn"
    h.sessions.add("w"); sessions["w"] = SessionState("w", "wu", worker_host="h0", status=IDLE)
    st = _state({"h0": h}, sessions, reserve=1)
    assert make_policy("fifo").next([p], st) is None      # would need eviction; reserve forbids
    st = _state({"h0": h}, sessions, reserve=0)
    assert make_policy("fifo").next([p], st).mode == "evict"


def test_aware_v1_skips_victims_with_queued_runs_and_prefers_cheap_start():
    hosts, sessions = _full_host(2)                       # v0 (1e8), v1 (2e8) idle
    a = _req(1, RUN, cell("a"), "sa", "ua", 1.0)
    st = _state(hosts, sessions, queued={"v0"})
    d = make_policy("aware_v1").next([a], st)
    assert d.victim == "v1"                               # v0 has a run queued → skipped
    # locality: a local eviction (0.2 + 0.4 + 0.15) beats a remote free slot
    # (0.4 + 0.05 + 1e8/0.5e9 = 0.65 s) only when restore bytes are large enough
    h1 = HostState("h1", 1)
    hosts["h1"] = h1
    big = _req(2, RUN, cell("big", restore_bytes=4 * 10**9), "sb", "ub", 1.0)
    sessions["sb"] = SessionState("sb", "ub", home_host="h0")
    d = make_policy("aware_v1").next([big], _state(hosts, sessions))
    assert d.host == "h0" and d.mode == "evict"
    small = _req(3, RUN, cell("small", restore_bytes=10**6), "sc", "uc", 1.0)
    sessions["sc"] = SessionState("sc", "uc", home_host="h0")
    d = make_policy("aware_v1").next([small], _state(hosts, sessions))
    assert d.host == "h1" and d.mode == "spawn"


def test_aware_v1_gates_prefetch_by_usefulness():
    hosts, sessions = _full_host(1)
    p = _req(1, PREFETCH, cell("a"), "sp", "spammer", 1.0)
    st = _state(hosts, sessions, pf={"spammer": [1, 10]})
    assert make_policy("aware_v1").next([p], st) is None     # 10% useful → may not evict
    st = _state(hosts, sessions, pf={"spammer": [9, 10]})
    assert make_policy("aware_v1").next([p], st).mode == "evict"


def test_aware_v1_runs_before_prefetches_and_ages_waiters():
    hosts, sessions = _full_host(1)
    p = _req(1, PREFETCH, cell("p", exec_s=0.1), "sp", "up", 0.0)
    r = _req(2, RUN, cell("r", exec_s=50), "sr", "ur", 50.0)
    st = _state(hosts, sessions, now=60.0)
    assert make_policy("aware_v1").next([p, r], st).request is r
    old = _req(3, RUN, cell("old", exec_s=30), "so", "uo", 0.0)     # waited 60 s
    new = _req(4, RUN, cell("new", exec_s=30), "sn", "un", 59.0)
    assert make_policy("aware_v1").next([new, old], st).request is old


def test_default_policy_is_not_queueing():
    assert make_policy("default").queueing is False
    assert make_policy("fifo").queueing is True
