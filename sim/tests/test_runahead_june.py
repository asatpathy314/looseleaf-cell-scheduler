"""Run-ahead hold, next-cell warm, the JuNE-timed workload and their metrics."""
from __future__ import annotations

import pytest
from conftest import PREFETCH, RUN, cost_fast, runs

from looseleaf_sim.engine import SimConfig, Simulator
from looseleaf_sim.metrics import summarize
from looseleaf_sim.model import IDLE, Cell
from looseleaf_sim.monitor import request_from_row, request_row
from looseleaf_sim.policies import make_policy
from looseleaf_sim.predictor import OraclePredictor
from looseleaf_sim.runahead import RunAhead
from looseleaf_sim.workload import JuneWorkload, june_sessions


def kcell(cid: str, exec_s: float = 1.0, restore_bytes: int = 10**8) -> Cell:
    """A cell whose state is tracked by key, as corpus cells are."""
    return Cell(cell_id=cid, code_hash=cid, cls="inference", exec_s=exec_s,
                restore_bytes=restore_bytes, state_key=cid)


# One GPU. s1 runs a cell (cold start 0.5 s, done at 1.5 s) and asks for its
# next cell 50 ms after the first one ends; s2 has been queued since t = 1.
BURST = [(0.0, RUN, kcell("a1"), "s1", "u1"),
         (1.0, RUN, kcell("b1"), "s2", "u2"),
         (1.55, RUN, kcell("a2"), "s1", "u1")]


def _by_cell(res):
    return {r.cell.cell_id: r for r in runs(res)}


# ----------------------------------------------------------------------
# the decision rule
# ----------------------------------------------------------------------
def test_hold_modes():
    assert RunAhead("off").hold_for(gap=0.0, rerun=True) == 0.0
    assert RunAhead("always", 0.25).hold_for(gap=None, rerun=False) == 0.25
    burst = RunAhead("burst", 2.0, gap_s=2.0)
    assert burst.hold_for(gap=0.0, rerun=False) == 2.0
    assert burst.hold_for(gap=2.5, rerun=True) == 0.0
    assert burst.hold_for(gap=None, rerun=False) == 0.0          # a session's first run
    assert RunAhead("rerun", 2.0).hold_for(gap=30.0, rerun=True) == 2.0
    either = RunAhead("burst_or_rerun", 2.0)
    assert either.hold_for(gap=30.0, rerun=True) == 2.0 and either.hold_for(gap=30.0, rerun=False) == 0.0
    oracle = RunAhead("oracle", 2.0)
    assert 0.5 < oracle.hold_for(gap=None, rerun=False, next_gap=0.5) < 0.51
    assert oracle.hold_for(gap=0.0, rerun=True, next_gap=5.0) == 0.0
    with pytest.raises(ValueError):
        RunAhead("sometimes")


def test_hold_only_for_a_short_next_cell():
    ra = RunAhead("always", 0.25, next_max_s=2.0)
    assert ra.hold_for(gap=0.0, rerun=False, pred_next_s=0.5) == 0.25
    assert ra.hold_for(gap=0.0, rerun=False, pred_next_s=30.0) == 0.0
    assert ra.name == "always:0.25<=2s"


# ----------------------------------------------------------------------
# the engine
# ----------------------------------------------------------------------
def test_without_a_hold_the_queue_takes_the_worker_between_two_cells(build):
    sim, _ = build(BURST, slots=1)
    res = sim.run()
    r = _by_cell(res)
    # s1's worker is evicted for s2 the moment its first cell ends
    assert abs(r["b1"].started - 2.2) < 1e-9          # 1.5 + evict 0.2 + spawn 0.4 + restore 0.1
    assert not r["a2"].warm_hit and not r["a2"].hold_hit
    assert abs(r["a2"].started - 3.9) < 1e-9          # waits for s2, then cold-starts again
    assert abs(r["a2"].gap_before - 0.05) < 1e-9 and r["a1"].gap_before is None
    assert res.holds == 0 and res.evictions == 2


def test_a_hold_keeps_the_worker_for_the_next_cell(build):
    sim, _ = build(BURST, slots=1, hold_mode="always", hold_s=0.25)
    res = sim.run()
    r = _by_cell(res)
    assert r["a2"].warm_hit and r["a2"].hold_hit
    assert abs(r["a2"].started - 1.65) < 1e-9         # warm worker, restores a2's state (0.1 s)
    # s2 waits for the second cell and for the hold that follows it
    assert abs(r["b1"].started - (2.65 + 0.25 + 0.7)) < 1e-9
    assert res.hold_hits == 1 and res.holds == 3      # after a1, a2 and b1
    assert abs(res.hold_slot_s - (0.05 + 0.25 + 0.25)) < 1e-9
    assert res.evictions == 1


def test_a_hold_expires_and_frees_the_worker(build):
    sim, _ = build(BURST[:2], slots=1, hold_mode="always", hold_s=0.25)
    res = sim.run()
    r = _by_cell(res)
    assert abs(r["b1"].started - (1.5 + 0.25 + 0.7)) < 1e-9
    assert res.hold_hits == 0


def test_burst_mode_needs_a_short_gap_first(build):
    # a1 is the session's first run: no rhythm observed yet, so no hold
    sim, _ = build(BURST, slots=1, hold_mode="burst", hold_s=0.25)
    res = sim.run()
    assert not _by_cell(res)["a2"].warm_hit


def test_rerun_is_recognised_by_code_hash(build):
    c = kcell("a1")
    edited = Cell(cell_id="a1", code_hash="a1-v2", cls="inference", exec_s=1.0, restore_bytes=10**8, state_key="a1")
    sim, _ = build([(0.0, RUN, c, "s1", "u1"), (10.0, RUN, c, "s1", "u1"), (20.0, RUN, edited, "s1", "u1")])
    r1, r2, r3 = runs(sim.run())
    assert not r1.rerun and r2.rerun and not r3.rerun
    assert abs(r2.gap_before - 8.5) < 1e-9


def test_next_cell_warm_uses_the_idle_worker_and_reserves_nothing(build):
    a1, a2 = kcell("a1"), kcell("a2")
    sim, wl = build([(0.0, RUN, a1, "s1", "u1"), (5.0, RUN, a2, "s1", "u1")], slots=1, runahead_warm=True)
    # the frontend's hint rides on the run request
    orig = sim.new_request

    def with_hint(kind, c, sid, user, t, **kw):
        req = orig(kind, c, sid, user, t, **kw)
        if kind == RUN and c.cell_id == "a1":
            req.next_hint = a2
        return req

    sim.new_request = with_hint
    res = sim.run()
    r = _by_cell(res)
    assert res.runahead_warms == 1
    assert r["a2"].started == 5.0 and r["a2"].restore_s == 0.0      # state was already there
    pre = [p for p in res.requests if p.kind == PREFETCH]
    assert len(pre) == 1 and pre[0].runahead and abs(pre[0].finished - 1.6) < 1e-9
    assert res.sessions["s1"].status == IDLE


def test_next_cell_warm_does_not_shield_the_worker(build):
    a1, a2 = kcell("a1"), kcell("a2")
    sim, _ = build([(0.0, RUN, a1, "s1", "u1"), (3.0, RUN, kcell("b1"), "s2", "u2")], slots=1, runahead_warm=True)
    orig = sim.new_request

    def with_hint(kind, c, sid, user, t, **kw):
        req = orig(kind, c, sid, user, t, **kw)
        if kind == RUN and c.cell_id == "a1":
            req.next_hint = a2
        return req

    sim.new_request = with_hint
    res = sim.run()
    # warmed at 1.5-1.6 s, back to IDLE, so s2 evicts it at once at t = 3
    assert abs(_by_cell(res)["b1"].started - 3.7) < 1e-9


# ----------------------------------------------------------------------
# JuNE sessions and the workload
# ----------------------------------------------------------------------
def _june(session="s", n=12):
    """a, b, c run in a burst, then b is edited and re-run after a pause; repeated."""
    out, t = [], 0.0
    for i in range(n // 4):
        for cellname, pos, kind, gap in (("a", 0, "rerun" if i else "first_old", 30.0),
                                         ("b", 1, "rerun" if i else "first_old", 0.5),
                                         ("c", 2, "rerun" if i else "new", 0.0),
                                         ("b", 1, "edited", 20.0)):
            t += gap
            out.append({"session": session, "cell": cellname, "pos": pos, "t": round(t, 3),
                        "service_s": 1.0, "kind": kind})
            t += 1.0
    return out


def _corpus():
    rows = []
    for tid, fam, exec_s in (("t-train", "mlp_train", 8.0), ("t-inf", "inference", 0.5), ("t-pre", "preprocess", 0.2)):
        for v in range(3):
            rows.append({"template_id": tid, "family": fam, "cell_id": f"{tid}-v{v}", "exec_s": exec_s,
                         "restore_bytes": 50 << 20, "defs_bytes": 0, "cls": "training" if "train" in fam else "other",
                         "features": []})
    return rows


def test_june_sessions_gaps_and_thinning():
    runs_ = _june(n=8)
    sess = june_sessions(runs_, min_runs=1)["s"]
    assert [x["cell"] for x in sess] == ["a", "b", "c", "b", "a", "b", "c", "b"]
    # gap = request minus the previous run's finish; the first run has none
    assert [round(x["gap"], 3) for x in sess[:4]] == [0.0, 0.5, 0.0, 20.0]
    capped = june_sessions(runs_, min_runs=1, max_gap_s=10.0)["s"]
    assert max(x["gap"] for x in capped) == 10.0
    # thinning keeps whole cells and stretches the gaps across the dropped ones
    thin = june_sessions(runs_ * 1, p_gpu=0.5, label_seed=3, min_runs=1)
    kept = thin.get("s", [])
    assert len(kept) < len(sess)
    assert {x["cell"] for x in kept} < {"a", "b", "c"}
    assert june_sessions(runs_, min_runs=100) == {}


def _june_sim(seed=0, **cfg_kw):
    cfg = SimConfig(hosts=(("h0", 2),), cost=cost_fast(), duration_s=600.0, warmup_s=0.0,
                    check_invariants=True, **cfg_kw)
    wl = JuneWorkload(_june("s1", 40) + _june("s2", 40), _corpus(), n_users=3, seed=seed, min_runs=4, exec_cv=0.0)
    return Simulator(cfg, make_policy("fifo"), wl, predictor=OraclePredictor())


def test_june_workload_is_deterministic_and_closed_loop():
    a, b = _june_sim(seed=1).run(), _june_sim(seed=1).run()
    key = lambda res: [(r.kind, r.user, r.cell.cell_id, r.cell.code_hash, round(r.first_arrival, 6))  # noqa: E731
                       for r in res.requests]
    assert key(a) == key(b)
    assert key(a) != key(_june_sim(seed=2).run())
    by_user: dict = {}
    for r in runs(a):
        by_user.setdefault(r.user, []).append(r)
    assert set(by_user) == {"u0", "u1", "u2"}
    for rs in by_user.values():
        for prev, nxt in zip(rs, rs[1:]):
            # the next run is requested only after the previous one finished
            assert nxt.first_arrival >= prev.finished + 0.05 - 1e-9


def test_june_workload_edits_change_the_code_and_only_edits_prefetch():
    res = _june_sim(seed=0).run()
    rs = [r for r in runs(res) if r.user == "u0"]
    last: dict = {}
    seen_edit = seen_rerun = 0
    for r in rs:
        kind = r.june_kind
        if kind == "rerun":
            assert last[r.cell.cell_id] == r.cell.code_hash and r.rerun
            seen_rerun += 1
        elif kind == "edited":
            assert last[r.cell.cell_id] != r.cell.code_hash and not r.rerun
            seen_edit += 1
        last[r.cell.cell_id] = r.cell.code_hash
    assert seen_edit > 3 and seen_rerun > 3
    # an edit prefetch precedes exactly the runs of edited (or new) cells
    pre = [p for p in res.requests if p.kind == PREFETCH and p.user == "u0" and not p.runahead]
    edited_runs = [r for r in rs if r.june_kind in ("edited", "new") and r.june_gap is not None]
    assert len(pre) == len(edited_runs)
    for p, r in zip(pre, edited_runs):
        assert p.cell.cell_id == r.cell.cell_id and p.first_arrival < r.first_arrival
    # the hint is the nearest known cell below
    hinted = [r for r in rs if r.next_hint is not None]
    assert hinted and all(h.next_hint.cell_id != h.cell.cell_id for h in hinted)


def test_june_workload_without_prefetch_and_with_oracle_hold():
    cfg = SimConfig(hosts=(("h0", 1),), cost=cost_fast(), duration_s=600.0, warmup_s=0.0, check_invariants=True,
                    prefetch=False, hold_mode="oracle", hold_s=2.0)
    wl = JuneWorkload(_june("s1", 40) + _june("s2", 40), _corpus(), n_users=3, seed=0, min_runs=4, prefetch=False)
    res = Simulator(cfg, make_policy("fifo"), wl, predictor=OraclePredictor()).run()
    assert not [p for p in res.requests if p.kind == PREFETCH]
    assert res.holds > 0 and res.hold_hits == res.holds          # the oracle only holds for runs that come


# ----------------------------------------------------------------------
# metrics and the event log
# ----------------------------------------------------------------------
def test_burst_metrics(build):
    sim, _ = build(BURST, slots=1, hold_mode="always", hold_s=0.25)
    s = summarize(sim.run())
    assert s["hold"] == "always:0.25"
    assert s["holds"] == 3 and s["hold_hits"] == 1 and abs(s["hold_hit_rate"] - 1 / 3) < 1e-9
    assert abs(s["burst_run_frac"] - 1 / 3) < 1e-9               # a2 of three runs
    assert s["burst_cold_rate"] == 0.0 and abs(s["burst_start_mean"] - 0.1) < 1e-9
    assert s["bursts"] == 1 and s["burst_len_mean"] == 2
    assert abs(s["burst_delay_mean"] - (0.5 + 0.1)) < 1e-9       # a1 waited 0.5 s, a2 0.1 s
    off = summarize(build(BURST, slots=1)[0].run())
    assert off["hold"] == "off" and off["burst_cold_rate"] == 1.0
    assert off["burst_delay_mean"] > s["burst_delay_mean"]
    assert off["other_start_mean"] < s["other_start_mean"]       # s2 pays for s1's hold


def test_event_log_round_trips_the_run_ahead_fields(build):
    sim, _ = build(BURST, slots=1, hold_mode="always", hold_s=0.25)
    res = sim.run()
    a2 = _by_cell(res)["a2"]
    row = request_row(a2)
    assert row["hold_hit"] is True and abs(row["gap_before"] - 0.05) < 1e-9 and row["rerun"] is False
    back = request_from_row(row)
    assert back.hold_hit and abs(back.gap_before - 0.05) < 1e-9 and not back.rerun
    assert request_from_row(request_row(_by_cell(res)["a1"])).gap_before is None


# ----------------------------------------------------------------------
# the Paperweight prefetch gate
# ----------------------------------------------------------------------
def _paperweight(build, t_prefetch: float, min_idle_s: float = 30.0):
    """One GPU. s1 runs a cell (worker idle from t = 1.5 s); s2 edits a cell
    at ``t_prefetch`` and runs it 5 s later."""
    from looseleaf_sim.prefetch_gate import make_gate
    b = kcell("b1")
    items = [(0.0, RUN, kcell("a1"), "s1", "u1"), (t_prefetch, PREFETCH, b, "s2", "u2"),
             (t_prefetch + 5.0, RUN, b, "s2", "u2")]
    sim, _ = build(items, slots=1)
    sim.policy.gate = make_gate("paperweight", min_idle_s=min_idle_s)
    res = sim.run()
    return res, _by_cell(res)["b1"]


def test_paperweight_does_not_evict_a_worker_that_just_went_idle(build):
    res, r = _paperweight(build, t_prefetch=10.0)
    # s1's worker has been idle 8.5 s: the prefetch waits, the run pays the cold start
    assert not r.prefetch_hit and abs(r.start_latency - 0.7) < 1e-9
    assert res.evictions == 1                      # by the run, not by the prefetch


def test_paperweight_lets_a_prefetch_evict_a_long_idle_worker(build):
    res, r = _paperweight(build, t_prefetch=40.0)
    assert r.prefetch_hit and r.start_latency == 0.0
    assert res.evictions == 1


def test_paperweight_always_uses_a_free_slot(build):
    from looseleaf_sim.prefetch_gate import make_gate
    b = kcell("b1")
    sim, _ = build([(0.0, RUN, kcell("a1"), "s1", "u1"), (2.0, PREFETCH, b, "s2", "u2"), (7.0, RUN, b, "s2", "u2")],
                   slots=2)
    sim.policy.gate = make_gate("paperweight", min_idle_s=1e9)
    res = sim.run()
    assert _by_cell(res)["b1"].prefetch_hit and res.evictions == 0
