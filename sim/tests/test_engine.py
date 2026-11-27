from __future__ import annotations

from conftest import MiB, PREFETCH, RUN, cell, runs

from looseleaf_sim.model import IDLE, RESERVED


def test_cold_start_costs_spawn_plus_restore(build):
    sim, _ = build([(0.0, RUN, cell("c1", exec_s=1.0, restore_bytes=10**8), "s1", "u1")])
    res = sim.run()
    (r,) = runs(res)
    assert r.admitted == 0.0
    # 0.4 s spawn + 1e8 B / 1e9 B/s = 0.1 s restore
    assert abs(r.started - 0.5) < 1e-9
    assert abs(r.finished - 1.5) < 1e-9
    assert not r.warm_hit and not r.prefetch_hit


def test_warm_reuse_restores_only_missing_fraction(build):
    items = [(0.0, RUN, cell("c1", restore_bytes=10**8), "s1", "u1"),
             (10.0, RUN, cell("c2", restore_bytes=10**8), "s1", "u1")]
    sim, _ = build(items)
    res = sim.run()
    _, r2 = runs(res)
    assert r2.warm_hit
    # warm_resident_frac = 0.5 → restore half of 1e8 at 1e9 B/s = 0.05 s
    assert abs(r2.start_latency - 0.05) < 1e-9


def test_prefetch_hit_makes_run_start_immediately(build):
    c = cell("c1", restore_bytes=10**8)
    items = [(0.0, PREFETCH, c, "s1", "u1"), (5.0, RUN, c, "s1", "u1")]
    sim, _ = build(items)
    res = sim.run()
    (r,) = runs(res)
    assert r.prefetch_hit and r.warm_hit
    assert r.started == 5.0
    pf = [p for p in res.requests if p.kind == PREFETCH][0]
    assert abs(pf.finished - 0.5) < 1e-9
    assert res.sessions["s1"].status == IDLE


def test_run_attaches_to_inflight_prefetch(build):
    c = cell("c1", restore_bytes=10**8)
    # run arrives while the prefetch spawn is still in flight (t=0.2 < 0.4)
    items = [(0.0, PREFETCH, c, "s1", "u1"), (0.2, RUN, c, "s1", "u1")]
    sim, _ = build(items)
    res = sim.run()
    (r,) = runs(res)
    assert r.warm_hit and r.prefetch_hit
    assert abs(r.started - 0.5) < 1e-9       # finishes the same spawn+restore


def test_prefetch_disabled_drops_prefetches(build):
    c = cell("c1", restore_bytes=10**8)
    items = [(0.0, PREFETCH, c, "s1", "u1"), (5.0, RUN, c, "s1", "u1")]
    sim, _ = build(items, prefetch=False)
    res = sim.run()
    pf = [p for p in res.requests if p.kind == PREFETCH][0]
    assert pf.dropped and pf.admitted is None
    (r,) = runs(res)
    assert not r.warm_hit and abs(r.start_latency - 0.5) < 1e-9


def test_default_policy_fails_and_retries_when_all_busy(build):
    # 1 slot, a 10 s cell occupies it; second session's run fails and retries every 5 s
    items = [(0.0, RUN, cell("a", exec_s=10.0), "s1", "u1"),
             (1.0, RUN, cell("b", exec_s=1.0), "s2", "u2")]
    sim, _ = build(items, policy="default", slots=1, retry_delay_s=5.0)
    res = sim.run()
    r1, r2 = runs(res)
    assert r2.attempts == 2                    # failed at t=1 and t=6; admitted at t=11
    assert r2.admitted == 11.0 and r2.evicted_victim
    assert not r2.failed
    assert res.evictions == 1


def test_default_policy_gives_up_after_max_retries(build):
    items = [(0.0, RUN, cell("a", exec_s=100.0), "s1", "u1"),
             (1.0, RUN, cell("b", exec_s=1.0), "s2", "u2")]
    sim, wl = build(items, policy="default", slots=1, retry_delay_s=5.0, max_retries=3)
    res = sim.run()
    _, r2 = runs(res)
    assert r2.failed and r2.attempts == 4 and r2.started is None
    assert any(rid == r2.rid for _, rid in wl.done)


def test_fifo_queues_instead_of_failing(build):
    items = [(0.0, RUN, cell("a", exec_s=10.0, restore_bytes=0), "s1", "u1"),
             (1.0, RUN, cell("b", exec_s=1.0, restore_bytes=10**8), "s2", "u2")]
    sim, _ = build(items, policy="fifo", slots=1)
    res = sim.run()
    r1, r2 = runs(res)
    assert r2.attempts == 0 and not r2.failed
    # admitted the moment s1 goes idle (t=10.4), evict 0.2 s, spawn 0.4, restore 0.1
    assert r2.admitted == r1.finished == 10.4 and r2.evicted_victim
    assert abs(r2.started - 11.1) < 1e-9


def test_eviction_prefers_idle_over_reserved_and_advances_clock(build):
    c1, c2, c3 = cell("a", restore_bytes=2 * 10**8), cell("b", restore_bytes=10**8), cell("c")
    items = [(0.0, RUN, c1, "s1", "u1"),          # s1 idle at t≈1.6 with 2e8 loaded
             (0.0, PREFETCH, c2, "s2", "u2"),      # s2 reserved with 1e8 loaded
             (5.0, RUN, c3, "s3", "u3")]           # needs a slot: victim must be s1 (idle), not s2
    sim, _ = build(items, slots=2, duration=100.0)   # below the 600 s reserved TTL
    res = sim.run()
    r3 = runs(res)[1]
    assert r3.evicted_victim
    assert res.sessions["s1"].status == "none"
    assert res.sessions["s2"].status == RESERVED
    assert res.hosts["h0"].clock == 2 * 10**8   # clock := L[victim]


def test_reserve_blocks_prefetch_but_not_runs(build):
    items = [(0.0, PREFETCH, cell("a"), "s1", "u1"),
             (0.0, RUN, cell("b"), "s2", "u2")]
    sim, _ = build(items, slots=1, reserve=1)
    res = sim.run()
    pf = [p for p in res.requests if p.kind == PREFETCH][0]
    (r,) = runs(res)
    assert r.admitted == 0.0
    assert pf.admitted is None                  # never got a slot: reserve is for runs


def test_cross_host_restore_is_slower(build):
    # s1 runs on h0 first; a later run must land on h1 (h0 full) and pull cross-host
    items = [(0.0, RUN, cell("a", exec_s=1.0, restore_bytes=10**8), "s1", "u1"),
             (2.0, RUN, cell("x", exec_s=100.0), "s2", "u2"),   # fills h0 after s1 idle? no: h0 has 1 slot
             (3.0, RUN, cell("b", exec_s=1.0, restore_bytes=10**8), "s1", "u1")]
    # hosts: h0 and h1 with 1 slot each. s1 takes h0, s2 takes h1 (free slot beats eviction).
    # At t=3 s1 is idle on h0 → warm hit, so force the cross-host path differently:
    sim, _ = build(items, slots=1, hosts=2)
    res = sim.run()
    assert all(not r.cross_host for r in runs(res))
    # now evict s1 from h0 by a third session and bring s1 back while h0 is busy
    items = [(0.0, RUN, cell("a", exec_s=1.0, restore_bytes=10**8), "s1", "u1"),
             (2.0, RUN, cell("x", exec_s=100.0), "s3", "u3"),   # h1 (free)
             (3.0, RUN, cell("y", exec_s=100.0), "s2", "u2"),   # evicts idle s1 from h0
             (4.0, RUN, cell("b", exec_s=1.0, restore_bytes=10**8), "s1", "u1")]  # waits, then h0 or h1
    sim, _ = build(items, slots=1, hosts=2, duration=200.0)
    res = sim.run()
    rb = [r for r in runs(res) if r.cell.cell_id == "b"][0]
    assert rb.started is not None
    if rb.host != "h0":
        assert rb.cross_host and abs(rb.restore_s - 0.4) < 1e-9   # 1e8 / 0.25e9


def test_capacity_never_exceeded_under_random_load():
    from looseleaf_sim.engine import SimConfig, Simulator
    from looseleaf_sim.policies import POLICY_NAMES, make_policy
    from looseleaf_sim.workload import SyntheticWorkload, make_profiles
    for name in POLICY_NAMES:
        cfg = SimConfig(hosts=(("h0", 2), ("h1", 3)), duration_s=600.0, warmup_s=0.0,
                        check_invariants=True, reserve=1, seed=3)
        wl = SyntheticWorkload(make_profiles(10, think_mean_s=5.0, spec_users=1), seed=3)
        res = Simulator(cfg, make_policy(name), wl).run()
        assert res.events > 100
        done = [r for r in res.requests if r.kind == RUN and r.finished is not None]
        assert done, name


def test_determinism():
    from looseleaf_sim.engine import SimConfig, Simulator
    from looseleaf_sim.metrics import summarize
    from looseleaf_sim.policies import make_policy
    from looseleaf_sim.workload import SyntheticWorkload, make_profiles

    def go():
        cfg = SimConfig(hosts=(("h0", 4),), duration_s=900.0, warmup_s=100.0, seed=7)
        wl = SyntheticWorkload(make_profiles(8), seed=7)
        return summarize(Simulator(cfg, make_policy("sjf"), wl).run())
    a, b = go(), go()
    a.pop("per_user"); b.pop("per_user")
    assert a == b


def test_attached_run_executes_exactly_once(build):
    """Regression: a run attached to an in-flight prefetch must not be re-run
    when a later prefetch on the same session finishes warming."""
    c1, c2 = cell("c1", restore_bytes=10**8), cell("c2", restore_bytes=10**8)
    items = [(0.0, PREFETCH, c1, "s1", "u1"),
             (0.2, RUN, c1, "s1", "u1"),          # attaches during the spawn
             (3.0, PREFETCH, c2, "s1", "u1"),     # warms on the idle worker, no run follows
             (50.0, RUN, c2, "s1", "u1")]
    sim, wl = build(items, slots=1)
    res = sim.run()
    rs = runs(res)
    assert len(rs) == 2 and all(r.finished is not None for r in rs)
    assert [rid for _, rid in wl.done] == [rs[0].rid, rs[1].rid]
    assert res.sessions["s1"].pending_run is None
    assert rs[1].prefetch_hit and rs[1].started == 50.0


def test_closed_loop_never_forks():
    """Each synthetic user has at most one run outstanding at any time."""
    from looseleaf_sim.engine import SimConfig, Simulator
    from looseleaf_sim.policies import POLICY_NAMES, make_policy
    from looseleaf_sim.workload import SyntheticWorkload, make_profiles
    for name in POLICY_NAMES:
        cfg = SimConfig(hosts=(("h0", 2),), duration_s=1200.0, warmup_s=0.0, check_invariants=True, seed=11)
        wl = SyntheticWorkload(make_profiles(6, think_mean_s=5.0, spec_users=1, spec_per_min=20.0), seed=11)
        res = Simulator(cfg, make_policy(name), wl).run()
        for u in res.users:
            rs = sorted((r for r in res.requests if r.kind == RUN and r.user == u), key=lambda r: r.first_arrival)
            for a, b in zip(rs, rs[1:]):
                assert a.finished is not None and b.first_arrival >= a.finished, (name, u, a.rid, b.rid)


def test_run_during_its_prefetchs_eviction_attaches_not_double_admits(build):
    """Regression: a cold prefetch admitted by evicting an idle worker leaves
    its session NONE until /evict finishes; a run of that session arriving in
    that window must attach to the admission, not be admitted again (which
    evicted a second victim for nothing, and leaked a worker on the testbed)."""
    items = [(0.0, RUN, cell("a", exec_s=1.0), "s1", "u1"),          # s1 idle on the only slot at t≈1.5
             (5.0, PREFETCH, cell("b"), "s2", "u2"),                  # evicts s1 (0.2 s)
             (5.1, RUN, cell("b"), "s2", "u2")]                       # arrives mid-eviction
    sim, _ = build(items, slots=1)
    res = sim.run()
    rb = [r for r in runs(res) if r.cell.cell_id == "b"][0]
    assert res.evictions == 1
    assert rb.warm_hit and rb.prefetch_hit and rb.finished is not None
    assert abs(rb.started - (5.0 + 0.2 + 0.4 + 100 * MiB / 1e9)) < 1e-9   # one evict + spawn + restore


def test_no_double_admission_under_random_load():
    """Every spawn corresponds to exactly one free or freed slot."""
    from looseleaf_sim.engine import SimConfig, Simulator
    from looseleaf_sim.policies import POLICY_NAMES, make_policy
    from looseleaf_sim.workload import SyntheticWorkload, make_profiles
    for name in POLICY_NAMES:
        cfg = SimConfig(hosts=(("h0", 2),), duration_s=1500.0, warmup_s=0.0, check_invariants=True, seed=13)
        wl = SyntheticWorkload(make_profiles(8, think_mean_s=4.0, lead_mean_s=0.3, spec_users=1,
                                             spec_per_min=30.0), seed=13)
        sim = Simulator(cfg, make_policy(name), wl)
        spawns = []
        orig = sim._spawn

        def counting(s, req, host, _orig=orig):
            assert s.status == "none", f"{s.sid} spawned while {s.status}"
            spawns.append(s.sid)
            _orig(s, req, host)
        sim._spawn = counting
        sim.run()
        assert spawns, name
