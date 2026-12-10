"""PNG versions of viewer widgets, sized for the 14.12 slides.

Usage: python slides_figures.py   (reads ../assets/interval_{video,audio}_{length,count}.csv and
                                   ../assets/complementarity.csv, writes
                                   ../assets/slides_interval_{length,count}.png and
                                   ../assets/slides_venn_{a1,a2,b}.png and, from one_list.csv,
                                   ../assets/slides_one_list.png)

Venn: the three-set diagram of assets/complementarity.html (free output) with fixed regions
coloured instead of a clicked row: dark = right with audio + video, light = wrong; in brackets
the share within the group, as in the viewer.

Same content and colours as the viewer widgets: every column is a histogram turned on its
side, bar length = percentage, one common scale per table. Video and audio side by side,
squeezed vertically to fit under the slide title.
"""
import csv
import os

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "assets")
COLS = ["Predicted, raw", "Predicted, merged", "GT, raw", "GT, merged"]
COLOR = {"Predicted": "#257de0", "GT": "#f47230"}
FG, MUTED, LINE, TRACK = "#191919", "#666666", "#e5e7eb", "#f1f3f5"
plt.rcParams["font.family"] = "DejaVu Sans"


def read(name):
    with open(os.path.join(ASSETS, name + ".csv")) as f:
        rows = list(csv.DictReader(f))
    key = list(rows[0].keys())[0]
    return [(r[key], [float(r[c + " %"]) for c in COLS]) for r in rows]


def panel(fig, x0, w, rows, caption, row_h, top):
    """Draw one table of sideways histograms in figure inches; x0, w, top in inches."""
    W, H = fig.get_size_inches()
    ax = fig.add_axes([0, 0, 1, 1], facecolor="none")
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    vmax = max(max(v) for _, v in rows) or 1
    label_w = 0.55
    col_w = (w - label_w) / 4
    track_w = col_w - 0.38
    ax.text(x0, top, caption, fontsize=7.5, color=MUTED, va="top")
    y = top + 0.22
    for j, c in enumerate(COLS):
        cx = x0 + label_w + j * col_w
        ax.add_patch(Rectangle((cx, y + 0.03), 0.08, 0.08, color=COLOR[c.split(",")[0]], lw=0))
        ax.text(cx + 0.12, y, c.replace(", ", "\n"), fontsize=7, color=MUTED, va="top", fontweight="bold",
                linespacing=1.1)
    y += 0.27
    ax.plot([x0, x0 + w], [y, y], color=LINE, lw=0.8)
    for label, vals in rows:
        ax.text(x0 + label_w - 0.1, y + row_h / 2, label, fontsize=7, color=MUTED, va="center", ha="right")
        for j, (c, v) in enumerate(zip(COLS, vals)):
            cx = x0 + label_w + j * col_w
            bh = row_h * 0.62
            by = y + (row_h - bh) / 2
            ax.add_patch(FancyBboxPatch((cx, by), track_w, bh, boxstyle="square,pad=0", color=TRACK, lw=0))
            if v > 0:
                ax.add_patch(Rectangle((cx, by), track_w * v / vmax, bh, color=COLOR[c.split(",")[0]], lw=0))
            ax.text(cx + track_w + 0.3, y + row_h / 2, f"{v:.1f}", fontsize=7, color=FG, va="center", ha="right")
        y += row_h
        ax.plot([x0, x0 + w], [y, y], color=LINE, lw=0.6)


def figure(kind, height, row_h):
    W = 9.17
    fig = plt.figure(figsize=(W, height), dpi=220)
    fig.patch.set_facecolor("white")
    what = "interval length" if kind == "length" else "intervals per question"
    gap = 0.3
    pw = (W - gap) / 2
    panel(fig, 0.0, pw, read(f"interval_video_{kind}"), f"Video: {what}, % of {'intervals' if kind == 'length' else 'questions'}", row_h, 0.02)
    panel(fig, pw + gap, pw, read(f"interval_audio_{kind}"), f"Audio: {what}, % of {'intervals' if kind == 'length' else 'questions'}", row_h, 0.02)
    out = os.path.join(ASSETS, f"slides_interval_{kind}.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.normpath(out))


S1, S2, S3, LIGHT, GRID = "#257de0", "#f47230", "#2a9d8f", "#f6c9a8", "#eeeeee"


def venn_pct():
    """{(a, v, x): % of all questions}, free output, from complementarity.csv."""
    with open(os.path.join(ASSETS, "complementarity.csv")) as f:
        rows = [r for r in csv.reader(f)][1:]
    keys = [(1, 1), (1, 0), (0, 1), (0, 0)]
    pct, within = {}, {}
    for (a, v), r in zip(keys, [r for r in rows if r[0] == "Free output"][:4]):
        pct[(a, v, 1)], pct[(a, v, 0)] = float(r[3]), float(r[4])
        within[(a, v, 1)] = float(r[5])
        within[(a, v, 0)] = round(100 - float(r[5]), 1)
    return pct, within


def venn(name, dark=(), light=(), w=2.45, h=1.966):
    """Same geometry as venn_svg in e4_e5.py (svg units); regions in `dark` / `light` coloured."""
    pct, within = venn_pct()
    W, H, R = 430, 345, 92
    C = {"A": (165, 135), "V": (265, 135), "X": (215, 220)}
    fig = plt.figure(figsize=(w, h), dpi=300)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    span = H * w / h
    ax.set_xlim((W - span) / 2, (W + span) / 2)
    ax.set_ylim(H, 0)
    ax.axis("off")
    yy, xx = np.mgrid[0:H:0.5, 0:W:0.5]
    inside = {k: (xx - x) ** 2 + (yy - y) ** 2 <= R * R for k, (x, y) in C.items()}
    img = np.ones(xx.shape + (3,))
    col = lambda hx: [int(hx[i:i + 2], 16) / 255 for i in (1, 3, 5)]  # noqa: E731
    for a in (0, 1):
        for v in (0, 1):
            for x in (0, 1):
                m = (inside["A"] == a) & (inside["V"] == v) & (inside["X"] == x)
                k = (a, v, x)
                img[m] = col(S3 if k in dark else LIGHT if k in light else GRID)
    ax.imshow(img, extent=(0, W, H, 0), interpolation="bilinear")
    for k, c in (("A", S1), ("V", S2), ("X", S3)):
        ax.add_patch(plt.Circle(C[k], R, fill=False, ec=c, lw=1.6))
    pos = {(1, 0, 0): (118, 112), (0, 1, 0): (312, 112), (1, 1, 0): (215, 92), (1, 0, 1): (152, 205),
           (0, 1, 1): (278, 205), (1, 1, 1): (215, 160), (0, 0, 1): (215, 275)}
    on = set(dark) | set(light)
    for k, (x, y) in pos.items():
        ax.text(x, y, f"{pct[k]:.1f}%", fontsize=7, fontweight="bold", color=FG, ha="center", va="baseline")
        if k in on:
            ax.text(x, y + 15, f"({within[k]:.1f}%)", fontsize=6.3, color=FG, ha="center", va="baseline")
    out_txt = f"outside all: {pct[(0, 0, 0)]:.1f}%" + (f" ({within[(0, 0, 0)]:.1f}%)" if (0, 0, 0) in on else "")
    ax.text(10, H - 10, out_txt, fontsize=7, fontweight="bold", color=FG, va="baseline")
    ax.text(10, 8, "right with\naudio alone", fontsize=6.5, fontweight="bold", color=S1, va="top", linespacing=1.0)
    ax.text(W - 10, 8, "right with\nvideo alone", fontsize=6.5, fontweight="bold", color=S2, va="top", ha="right", linespacing=1.0)
    ax.text(W - 10, H - 24, "right with\naudio + video", fontsize=6.5, fontweight="bold", color=S3, va="baseline", ha="right", linespacing=1.0)
    out = os.path.join(ASSETS, f"slides_venn_{name}.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.normpath(out))


def one_list(w=5.9, h=2.95):
    """The one_list widget (free output): IoU video / IoU audio bars per prompt, with each run's
    accuracy written as a number in a column on the right."""
    with open(os.path.join(ASSETS, "one_list.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["format"] == "Free output"]
    num = lambda x: None if x in ("–", "") else float(x)  # noqa: E731
    labs = [r["prompt asks for"] for r in rows]
    series = [("IoU video", S1, [num(r["IoU v"]) for r in rows]), ("IoU audio", S2, [num(r["IoU a"]) for r in rows])]
    acc = [float(r["Acc. (%)"]) for r in rows]
    fig = plt.figure(figsize=(w, h), dpi=300)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    lw, accw, top = 1.95, 0.55, 0.36
    x0, x1 = lw, w - accw - 0.3
    vmax = max(10, max(v for _, _, vs in series for v in vs if v is not None) * 1.15)
    X = lambda v: x0 + (x1 - x0) * v / vmax  # noqa: E731
    gh = (h - top - 0.22) / len(labs)
    bh = gh * 0.36
    # legend + accuracy header
    lx = x0
    for name, c, _ in series:
        ax.add_patch(Rectangle((lx, 0.07), 0.1, 0.1, color=c, lw=0))
        ax.text(lx + 0.14, 0.12, name, fontsize=7, color=MUTED, va="center")
        lx += 0.95
    ax.text(w - 0.05, 0.12, "Acc. (%)", fontsize=7, color=MUTED, va="center", ha="right", fontweight="bold")
    yb = top + gh * len(labs)
    for t in range(0, int(vmax) + 1, 5 if vmax <= 30 else 10):
        ax.plot([X(t), X(t)], [top - 0.04, yb], color=LINE, lw=0.6, zorder=0)
        ax.text(X(t), yb + 0.12, f"{t:g}", fontsize=6.5, color=MUTED, ha="center", va="center")
    for i, lab in enumerate(labs):
        y0 = top + i * gh
        if i and lab.split(" · ")[0] != labs[i - 1].split(" · ")[0]:
            ax.plot([0.05, w - 0.05], [y0, y0], color="#c9ced6", lw=0.8)
        ax.text(lw - 0.1, y0 + gh / 2, lab, fontsize=7, color=FG, va="center", ha="right")
        for j, (_, c, vals) in enumerate(series):
            v = vals[i]
            y = y0 + (gh - 2 * bh) / 2 + j * bh
            if v is None:
                ax.text(x0 + 0.04, y + bh / 2, "–", fontsize=6.5, color=MUTED, va="center")
                continue
            ax.add_patch(FancyBboxPatch((x0, y + 0.01), X(v) - x0, bh - 0.02, boxstyle="round,pad=0,rounding_size=0.015", color=c, lw=0))
            ax.text(X(v) + 0.04, y + bh / 2, f"{v:.1f}", fontsize=6.5, color=MUTED, va="center")
        ax.text(w - 0.05, y0 + gh / 2, f"{acc[i]:.1f}", fontsize=7.5, color=FG, va="center", ha="right", fontweight="bold")
    out = os.path.join(ASSETS, "slides_one_list.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.normpath(out))


if __name__ == "__main__":
    figure("length", 2.35, 0.175)
    figure("count", 2.05, 0.19)
    venn("a1", dark=[(1, 1, 1), (1, 0, 1), (0, 1, 1)])   # right with a+v where one input already solves it
    venn("a2", light=[(1, 0, 0), (0, 1, 0)])            # one input alone right, lost with a+v
    venn("b", dark=[(0, 0, 1)], light=[(0, 0, 0)])      # the group wrong with either input alone
    one_list()
