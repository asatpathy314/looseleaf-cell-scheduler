"""Slide graphics: writes the SVGs for slides 3-5 and renders every SVG in this folder to PNG.

    python3 report/slides/build.py            # PNGs need Google Chrome (headless)
    python3 report/slides/build.py --preview  # also preview_*.png: each graphic on a 16:9 slide

rq_graphic.svg (slide 2) is drawn by hand and only rendered here. Slide 4
reads its numbers from results/june_stats.json (eval/june_analyze.py).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FONT = "'Helvetica Neue', Helvetica, Arial, sans-serif"
INK, INK2, GRID = "#1a1a1a", "#555", "#E1E5EA"
BLUE, ORANGE = "#2E75B6", "#D9730D"          # prefetch, the just-idle session (same on every slide)
SESS = {"A": "#C0504D", "B": "#D9730D", "C": "#2E9C8F", "D": "#7B5EA7", "E": "#5B6ABF", "F": "#3F8F5A", "G": "#A0522D"}
YELLOW, YELLOW_S = "#FBE6A2", "#B8962E"
PINK, PINK_S = "#F8C9C9", "#C0504D"
SKY, SKY_S = "#BDD7EE", "#2E75B6"
GREEN, GREEN_S = "#C6E0B4", "#548235"


def T(x, y, s, size, weight=400, fill=INK, anchor="start", extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}" {extra}>{s}</text>')


def badge(cx, cy, letter, r=24):
    return (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{SESS[letter]}"/>'
            + T(cx, cy + r * 0.38, letter, round(r * 1.15), 700, "#fff", "middle"))


def arrow_defs():
    out = []
    for name, col in (("k", INK), ("b", BLUE), ("g", "#8a8a8a")):
        out.append(f'<marker id="ah{name}" markerWidth="19" markerHeight="16" refX="16" refY="8" orient="auto" '
                   f'markerUnits="userSpaceOnUse"><path d="M0,0 L19,8 L0,16 z" fill="{col}"/></marker>')
    return "".join(out)


def svg(w, h, body, defs=""):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="{FONT}" fill="{INK}">\n'
            f'<defs>{arrow_defs()}{defs}</defs>\n' + "\n".join(body) + "\n</svg>\n")


# ---------------------------------------------------------------------------
# slide 3: the aware policy's order, as a queue sorted the way it serves it
# ---------------------------------------------------------------------------
def slide3():
    W, H = 1000, 830
    rows = [  # session, cold-start px, predicted-run px, note after the bar
        ("G", 56, 250, "clock"),
        ("E", 0, 70, "worker already warm"),
        ("B", 56, 110, "used 2 GPU-min"),
        ("D", 56, 110, "used 40 GPU-min"),
        ("C", 56, 0, "prefetch"),
    ]
    top, pitch, rh, x0, bh = 104, 140, 112, 172, 46
    defs, b = [], []
    for letter, col in list(SESS.items()) + [("key", "#8a8f96")]:
        defs.append(f'<pattern id="h{letter}" width="11" height="11" patternTransform="rotate(45)" '
                    f'patternUnits="userSpaceOnUse"><rect width="11" height="11" fill="{col}" opacity="0.22"/>'
                    f'<rect width="4.5" height="11" fill="{col}"/></pattern>')
    # key
    b.append(f'<rect x="548" y="34" width="46" height="26" rx="5" fill="url(#hkey)"/>' + T(606, 55, "cold start", 23, fill=INK2))
    b.append(f'<rect x="748" y="34" width="46" height="26" rx="5" fill="#8a8f96"/>' + T(806, 55, "predicted run", 23, fill=INK2))
    # served-first arrow
    b.append(T(38, 92, "first", 22, fill=INK2, anchor="middle"))
    b.append(f'<line x1="38" y1="106" x2="38" y2="{top + 4 * pitch + rh - 6}" stroke="#8a8a8a" stroke-width="3.5" marker-end="url(#ahg)"/>')
    b.append(T(38, top + 4 * pitch + rh + 28, "last", 22, fill=INK2, anchor="middle"))
    cys = []
    for i, (s, cold, run, note) in enumerate(rows):
        y = top + i * pitch
        cy = y + rh / 2
        cys.append(cy)
        if i != 3:                       # the two same-size requests share one card
            b.append(f'<rect x="76" y="{y}" width="904" height="{rh + (pitch if i == 2 else 0)}" rx="12" fill="#fff" '
                     f'stroke="#D3D8DE" stroke-width="2"/>')
        b.append(badge(128, cy, s))
        x = x0
        if cold:
            b.append(f'<rect x="{x}" y="{cy - bh / 2}" width="{cold}" height="{bh}" rx="6" fill="url(#h{s})"/>')
            x += cold + 3
        if run:
            b.append(f'<rect x="{x}" y="{cy - bh / 2}" width="{run}" height="{bh}" rx="6" fill="{SESS[s]}" opacity="0.88"/>')
            x += run
        if note == "clock":
            cx = x + 30
            b.append(f'<circle cx="{cx}" cy="{cy}" r="13" fill="none" stroke="{INK2}" stroke-width="2.5"/>'
                     f'<path d="M{cx},{cy - 8} V{cy} H{cx + 6}" fill="none" stroke="{INK2}" stroke-width="2.5" stroke-linecap="round"/>')
            b.append(T(cx + 22, cy + 8, "2 min", 22, fill=INK2))
        elif note == "prefetch":
            b.append(f'<rect x="{x0 - 8}" y="{cy - bh / 2 - 8}" width="{cold + 16}" height="{bh + 16}" rx="10" fill="none" '
                     f'stroke="{BLUE}" stroke-width="3" stroke-dasharray="9 6"/>')
            b.append(T(x0 + cold + 26, cy + 8, "prefetch", 24, 700, BLUE, extra='font-style="italic"'))
        elif note:
            b.append(T(x + 20, cy + 8, note, 21, fill=INK2))
    # reasons
    def reason(cy, title, sub):
        return T(604, cy - 4, title, 28, 700) + T(604, cy + 27, sub, 22, fill="#444")
    b.append(reason(cys[0], "Waited too long", "so nothing starves"))
    b.append(reason(cys[1], "Shortest first", "cold start + predicted run"))
    mid = (cys[2] + cys[3]) / 2
    b.append(f'<path d="M566,{cys[2]} h14 V{cys[3]} h-14" fill="none" stroke="#8a8a8a" stroke-width="3"/>')
    b.append(reason(mid, "Same size?", "lighter user goes first"))
    b.append(reason(cys[4], "Prefetches last", "a guess never delays a run"))
    return svg(W, H, b, "".join(defs))


# ---------------------------------------------------------------------------
# slide 4: why 30 s. JuNE: how likely an idle session is to run again soon
# ---------------------------------------------------------------------------
def slide4():
    st = json.load(open(os.path.join(ROOT, "results", "june_stats.json")))
    again = st["p_runs_again_within"]
    pts = [(t, again[f"idle_{t}s"]["10s"]) for t in (0, 2, 5, 10, 20, 30, 60)]
    pre = st["p_prefetched_run_within"]["10s"]
    W, H = 1000, 830
    X0, X1, Y0, Y1, TMAX, PMAX, GATE = 120, 940, 640, 110, 60.0, 0.6, 30
    x = lambda t: X0 + t / TMAX * (X1 - X0)
    y = lambda p: Y0 - p / PMAX * (Y0 - Y1)
    val = dict(pts)
    pct = lambda p: f"{100 * p:.0f}%"
    halo = 'paint-order="stroke" stroke="#fff" stroke-width="7" stroke-linejoin="round"'
    b = [T(X0, 62, "Chance of a run within the next 10 s", 28, 700)]
    b.append(f'<rect x="{X0}" y="{Y1}" width="{x(GATE) - X0}" height="{Y0 - Y1}" fill="{ORANGE}" opacity="0.08"/>')
    for p in (0.2, 0.4, 0.6):
        b.append(f'<line x1="{X0}" y1="{y(p):.1f}" x2="{X1}" y2="{y(p):.1f}" stroke="{GRID}" stroke-width="1.5"/>')
    for p in (0.0, 0.2, 0.4, 0.6):
        b.append(T(X0 - 14, y(p) + 8, pct(p), 22, fill=INK2, anchor="end"))
    b.append(f'<line x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}" stroke="#9aa0a6" stroke-width="2"/>')
    for t in range(0, 61, 10):
        b.append(f'<line x1="{x(t):.1f}" y1="{Y0}" x2="{x(t):.1f}" y2="{Y0 + 8}" stroke="#9aa0a6" stroke-width="2"/>')
        b.append(T(x(t), Y0 + 36, str(t), 22, fill=INK2, anchor="middle"))
    b.append(T((X0 + X1) / 2, Y0 + 80, "seconds since the session's last cell finished", 23, fill=INK2, anchor="middle"))
    # where the Paperweight rule stops protecting the worker
    b.append(f'<line x1="{x(GATE):.1f}" y1="{Y1 - 8}" x2="{x(GATE):.1f}" y2="{Y0}" stroke="{INK}" stroke-width="3"/>')
    b.append(T(x(GATE), Y1 - 18, "Paperweight lifts at 30 s", 24, 700, anchor="middle"))
    # prefetch reference
    yb = y(pre)
    b.append(f'<line x1="{X0}" y1="{yb:.1f}" x2="{X1}" y2="{yb:.1f}" stroke="{BLUE}" stroke-width="4"/>')
    b.append(f'<line x1="550" y1="{yb - 25:.1f}" x2="586" y2="{yb - 25:.1f}" stroke="{BLUE}" stroke-width="5" stroke-linecap="round"/>')
    b.append(T(596, yb - 17, f'prefetched run arrives: <tspan font-weight="700">{pct(pre)}</tspan>', 24))
    # idle-session curve
    d = " ".join(f"{x(t):.1f},{y(p):.1f}" for t, p in pts)
    b.append(f'<polyline points="{d}" fill="none" stroke="{ORANGE}" stroke-width="4.5" stroke-linejoin="round" stroke-linecap="round"/>')
    for t, p in pts:
        b.append(f'<circle cx="{x(t):.1f}" cy="{y(p):.1f}" r="8" fill="{ORANGE}" stroke="#fff" stroke-width="3"/>')
    b.append(T(x(0) + 20, y(val[0]) + 9, pct(val[0]), 26, 700, extra=halo))
    b.append(T(x(GATE) - 16, y(val[GATE]) + 36, pct(val[GATE]), 26, 700, anchor="end", extra=halo))
    b.append(T(X1 - 2, y(val[60]) - 18, pct(val[60]), 26, 700, anchor="end", extra=halo))
    b.append(f'<line x1="550" y1="{y(val[GATE]) - 53:.1f}" x2="586" y2="{y(val[GATE]) - 53:.1f}" stroke="{ORANGE}" stroke-width="5" stroke-linecap="round"/>')
    b.append(T(596, y(val[GATE]) - 45, "idle session runs again", 24))
    # what the two sides mean
    b.append(T(X0 + 20, 562, "Just used:", 25, 700) + T(X0 + 20, 594, "often runs again soon", 24))
    b.append(T(x(GATE) + 22, 562, "Idle for 30 s:", 25, 700) + T(x(GATE) + 22, 594, "only 1 in 5 runs again soon", 24))
    b.append(T(X0, 792, f"Source: JuNE notebook traces ({st['runs']:,} cell runs). Prefetch timing is modelled.", 20, fill=INK2))
    return svg(W, H, b)


# ---------------------------------------------------------------------------
# slide 5: one policy module, three places it runs
# ---------------------------------------------------------------------------
def slide5():
    W, H = 1000, 830
    b = []

    def box(x, y, w, h, fill, stroke, title, subs, tsize=28, dash=""):
        out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="13" fill="{fill}" stroke="{stroke}" stroke-width="3" {dash}/>']
        ty = y + h / 2 - 14 * len(subs) + 6
        out.append(T(x + w / 2, ty, title, tsize, 700, anchor="middle"))
        for i, s in enumerate(subs):
            out.append(T(x + w / 2, ty + 34 + 28 * i, s, 22, fill="#333", anchor="middle"))
        return "".join(out)

    # policy module
    b.append(f'<rect x="150" y="20" width="700" height="186" rx="14" fill="#FFF6D6" stroke="{YELLOW_S}" stroke-width="3"/>')
    b.append(T(500, 62, "Policy module", 30, 700, anchor="middle"))
    for i, (lab, items) in enumerate((("ordering", "FIFO · SJF · fair · priority · aware"),
                                      ("prefetch gate", "always · selective · paperweight"))):
        yy = 84 + i * 56
        b.append(f'<rect x="176" y="{yy}" width="648" height="44" rx="9" fill="#fff" stroke="{YELLOW_S}" stroke-width="2"/>')
        b.append(T(194, yy + 30, lab, 23, 700) + T(360, yy + 30, items, 23, fill="#333"))
    # the three places it runs
    for cx in (170, 500, 830):
        b.append(f'<line x1="{cx}" y1="206" x2="{cx}" y2="286" stroke="{INK}" stroke-width="4" marker-end="url(#ahk)"/>')
    b.append(T(518, 254, "same code", 23, 700, extra='font-style="italic"'))
    b.append(box(20, 292, 300, 164, SKY, SKY_S, "Simulator", ["discrete-event:", "hours of load in seconds"]))
    b.append(box(350, 292, 300, 164, GREEN, GREEN_S, "GPU testbed", ["same engine, real time:", "real cells on one GPU"]))
    b.append(box(680, 292, 300, 164, PINK, PINK_S, "LooseLeaf backend", ["admission queue", "behind a flag"]))
    # what drives them
    b.append(f'<rect x="20" y="566" width="630" height="244" rx="14" fill="none" stroke="#8a8f96" stroke-width="2.5" stroke-dasharray="10 7"/>')
    b.append(T(42, 603, "Workload", 26, 700))
    b.append(box(40, 622, 285, 168, YELLOW, YELLOW_S, "Measured GPU cells", ["419 PyTorch cells:", "run time, state size"], 25))
    b.append(box(345, 622, 285, 168, YELLOW, YELLOW_S, "JuNE traces", ["9,055 real cell runs:", "when, and which cell"], 25))
    for cx in (170, 500):
        b.append(f'<line x1="{cx}" y1="566" x2="{cx}" y2="462" stroke="{INK}" stroke-width="4" marker-end="url(#ahk)"/>')
    b.append(f'<rect x="680" y="622" width="300" height="168" rx="13" fill="#fff" stroke="#8a8f96" stroke-width="2.5" stroke-dasharray="10 7"/>')
    b.append(T(830, 688, "checked with", 21, fill=INK2, anchor="middle"))
    b.append(T(830, 722, "unit tests and a", 24, anchor="middle") + T(830, 752, "mock GPU pool", 24, anchor="middle"))
    b.append(f'<line x1="830" y1="622" x2="830" y2="462" stroke="#8a8a8a" stroke-width="3.5" stroke-dasharray="9 7" marker-end="url(#ahg)"/>')
    return svg(W, H, b)


SLIDES = {"s3_ordering": (slide3, "A queue that knows cold starts", "Short and cheap-to-start goes first; nobody waits forever."),
          "s4_paperweight": (slide4, "Paperweight", "A prefetch may evict only a worker that has been idle for 30 s."),
          "s5_pipeline": (slide5, "How we built it", "One policy module, three places it runs.")}

PREVIEW = """<!doctype html><html><head><style>
body{{margin:0;width:1280px;height:720px;background:#fff;font-family:Arial,Helvetica,sans-serif;color:#111;position:relative;overflow:hidden}}
h1{{position:absolute;left:56px;top:210px;width:400px;margin:0;font-size:34px;line-height:1.15}}
p{{position:absolute;left:56px;top:340px;width:400px;margin:0;font-size:25px;line-height:1.3}}
img{{position:absolute;left:512px;top:{top}px;width:748px}}
</style></head><body><h1>{title}</h1><p>{line}</p><img src="file://{svg}"></body></html>"""


def shot(html: str, w: int, h: int, out: str, scale: float, transparent: bool) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as fh:
        fh.write(html)
    cmd = [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--force-device-scale-factor={scale}",
           f"--window-size={w},{h}", f"--screenshot={out}", "file://" + fh.name]
    if transparent:
        cmd.insert(1, "--default-background-color=00000000")
    subprocess.run(cmd, check=True, capture_output=True)
    os.unlink(fh.name)


def main() -> int:
    for name, (fn, _, _) in SLIDES.items():
        open(os.path.join(HERE, name + ".svg"), "w").write(fn())
    if not os.path.exists(CHROME):
        print("SVGs written; Google Chrome not found, so no PNGs")
        return 0
    for f in sorted(os.listdir(HERE)):
        if not f.endswith(".svg"):
            continue
        path = os.path.join(HERE, f)
        w, h = (int(float(v)) for v in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', open(path).read()).groups())
        html = (f'<!doctype html><html><body style="margin:0;background:transparent">'
                f'<img src="file://{path}" width="{w}" height="{h}" style="display:block"></body></html>')
        shot(html, w, h, path[:-4] + ".png", 2, True)
        print("rendered", f[:-4] + ".png")
    if "--preview" in sys.argv:
        for name, (_, title, line) in SLIDES.items():
            path = os.path.join(HERE, name + ".svg")
            shot(PREVIEW.format(title=title, line=line, svg=path, top=48), 1280, 720,
                 os.path.join(HERE, "preview_" + name + ".png"), 1.5, False)
            print("rendered", "preview_" + name + ".png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
