"""JuNE -> per-run records for the prefetch study.

JuNE (JetBrains-Research/JuNE on Hugging Face, Apache-2.0) logs 20 people
solving two data-science tasks in Jupyter for a working day each: every
cell execution with its timestamp, cell id, position and source. It has no
keystroke or focus events, so an *edit* is visible only as a change of a
cell's source between two of its executions.

This script turns the raw event log into one record per code-cell run:

  session, user, expert, task, cell (stable id), pos (position in the
  notebook), t (request time, seconds from the session's first run),
  service_s (time the kernel spent on it), kind, idle_s, same_as_prev,
  d_pos

``kind`` says what LooseLeaf's edit-triggered prefetch could have seen:

  edited     the cell ran before and its source changed since  -> prefetch
  new        first run of a cell the user created in the session -> prefetch
  rerun      the cell ran before with identical source          -> no edit, no prefetch
  first_old  first run of a cell that was already in the notebook (the
             task template); whether it was edited first is unknown

``idle_s`` is the time from the session's last activity (previous request,
or previous finish if later) to this request; 0 when the kernel was still
busy (the user queued the run). The records carry no cell source.

    curl -L -o data/external/june/june.parquet \
      https://huggingface.co/datasets/JetBrains-Research/JuNE/resolve/main/data/train-00000-of-00001.parquet
    uv run --no-project --with pandas --with pyarrow python eval/june_extract.py
      -> data/june_runs.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The study's own logging-check cell (run repeatedly while setting up).
SETUP_MARKERS = ("mining_extension", "check_logging")


def _norm(src) -> str:
    if not isinstance(src, str):
        return ""
    return "\n".join(line.rstrip() for line in src.strip().splitlines())


def extract(parquet_path: str) -> list:
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    df["ts"] = pd.to_datetime(df["time"])
    df = df.sort_values(["session_id", "ts", "action_id"]).reset_index(drop=True)
    out: list = []
    for sid, g in df.groupby("session_id", sort=False):
        user = g["user_id"].iloc[0]
        expert = bool(g["expert"].iloc[0])
        task = "DA" if str(g["notebook_name"].iloc[0]).startswith("task1") else "ML"
        created = set(g.loc[g["event"] == "create", "cell_index"].dropna())
        # finish times per cell, consumed first-in-first-out by its executes
        fins: dict = {}
        for r in g[g["event"] == "finished_execute"].itertuples():
            fins.setdefault(r.cell_index, []).append(r.ts)
        fin_ptr: dict = {}
        last_src: dict = {}
        runs: list = []
        for r in g[(g["event"] == "execute") & (g["cell_type"] == "code")].itertuples():
            src = _norm(r.cell_source)
            if not src or any(m in src for m in SETUP_MARKERS):
                continue
            # pair with the first unconsumed finish at or after the request
            lst = fins.get(r.cell_index, [])
            i = fin_ptr.get(r.cell_index, 0)
            while i < len(lst) and lst[i] < r.ts:
                i += 1
            fin = lst[i] if i < len(lst) else None
            fin_ptr[r.cell_index] = i + 1 if fin is not None else i
            h = hashlib.sha1(src.encode("utf-8", "replace")).hexdigest()[:12]
            if r.cell_index in last_src:
                kind = "rerun" if last_src[r.cell_index] == h else "edited"
            else:
                kind = "new" if r.cell_index in created else "first_old"
            last_src[r.cell_index] = h
            runs.append({"cell": r.cell_index, "pos": None if pd.isna(r.cell_num) else int(r.cell_num),
                         "req": r.ts, "fin": fin, "kind": kind, "loc": src.count("\n") + 1})
        if len(runs) < 5:
            continue
        t0 = runs[0]["req"]
        prev_fin = None      # when the kernel became free
        prev_req = None
        prev = None
        for x in runs:
            start = x["req"] if prev_fin is None or prev_fin <= x["req"] else prev_fin
            service = (x["fin"] - start).total_seconds() if x["fin"] is not None else None
            if service is not None and service < 0:
                service = 0.0
            if prev_req is None:
                idle = None
            else:
                last_act = prev_req if prev_fin is None or prev_fin < prev_req else prev_fin
                idle = max(0.0, (x["req"] - last_act).total_seconds())
            out.append({
                "session": sid[:8], "user": user, "expert": expert, "task": task,
                "cell": x["cell"][:10], "pos": x["pos"],
                "t": round((x["req"] - t0).total_seconds(), 3),
                "service_s": None if service is None else round(service, 3),
                "kind": x["kind"], "loc": x["loc"],
                "idle_s": None if idle is None else round(idle, 3),
                "same_as_prev": bool(prev is not None and prev["cell"] == x["cell"]),
                "d_pos": None if prev is None or prev["pos"] is None or x["pos"] is None else x["pos"] - prev["pos"],
            })
            if x["fin"] is not None:
                prev_fin = x["fin"] if prev_fin is None or x["fin"] > prev_fin else prev_fin
            prev_req = x["req"]
            prev = x
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", default=os.path.join(ROOT, "data", "external", "june", "june.parquet"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "june_runs.jsonl"))
    args = ap.parse_args(argv)
    rows = extract(args.parquet)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    sessions = {r["session"] for r in rows}
    print(f"{len(rows)} code-cell runs, {len(sessions)} sessions, {len({r['user'] for r in rows})} users -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
