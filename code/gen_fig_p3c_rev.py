#!/usr/bin/env python3
"""Paper 3, latch figure (revision 2026-11).

Campaign C3, starting temperature controlled: per-run accuracy against the board
temperature at the start of the run, controller and entropy tau=3.0. The earlier
panel (a) duplicated the campaign-2 comparison already shown in fig_p3 (a) and is
removed. Data: data/paper3_ratchet_sweep.json (40 runs).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 7, "font.family": "serif", "figure.dpi": 300,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "mathtext.fontset": "dejavuserif"})
ENT = "#2b6cb0"
CTRL = "#c05621"
INK = "#1a1a1a"
CAP = 49.0

ROOT = Path(__file__).resolve().parent.parent
c3 = json.load(open(ROOT / "data" / "paper3_ratchet_sweep.json"))
ctrl = [r for r in c3 if r["arm"] == "adaptive-ctrl"]
ent = [r for r in c3 if r["arm"] != "adaptive-ctrl"]

fig, ax = plt.subplots(figsize=(3.4, 2.5))
ax.axvspan(CAP, 51.2, color=CTRL, alpha=0.10, lw=0, zorder=0)
ax.axvline(CAP, color=CTRL, lw=0.8, ls="--", zorder=1)
ax.text(CAP + 0.10, 19.0, "start at or above cap", fontsize=5.8, color=CTRL,
        rotation=90, va="bottom", zorder=5)
# Hollow markers: the four runs whose start was not conditioned (start_how "none":
# the reading was already within 0.3 C of target, so set_start did nothing).
def cond(rs, c):
    return [r for r in rs if (r["start_how"] == "heat") == c]


ax.plot([r["start_temp"] for r in cond(ent, True)], [r["real_acc"] for r in cond(ent, True)],
        "o", color=ENT, ms=3.0, mec=INK, mew=0.35, ls="none", zorder=3,
        label=r"entropy $\tau$=3.0 (n=20)")
ax.plot([r["start_temp"] for r in cond(ctrl, True)], [r["real_acc"] for r in cond(ctrl, True)],
        "*", color=CTRL, ms=8, mec=INK, mew=0.45, ls="none", zorder=4,
        label="controller (n=20)")
ax.plot([r["start_temp"] for r in cond(ent, False)], [r["real_acc"] for r in cond(ent, False)],
        "o", color="none", mfc="none", ms=3.6, mec=ENT, mew=0.8, ls="none", zorder=3)
ax.plot([r["start_temp"] for r in cond(ctrl, False)], [r["real_acc"] for r in cond(ctrl, False)],
        "*", color=CTRL, mfc="none", ms=8, mec=CTRL, mew=0.8, ls="none", zorder=4)
ax.plot([], [], "s", mfc="none", mec=INK, mew=0.6, ms=3.5, ls="none",
        label="hollow: start not conditioned (4 runs)")
below = [r for r in ctrl if r["start_temp"] < CAP]
above = [r for r in ctrl if r["start_temp"] >= CAP]
hb = sum(r["real_acc"] >= 33.4 for r in below)
ha = sum(r["real_acc"] >= 33.4 for r in above)
ax.text(44.55, 35.3, "%d of %d at full accuracy" % (hb, len(below)), fontsize=5.8,
        color=CTRL, ha="left")
ax.text(50.1, 35.3, "%d of %d" % (ha, len(above)), fontsize=5.8, color=CTRL, ha="center")
ax.set_xlim(44.4, 51.2)
ax.set_ylim(18.5, 36.4)
ax.set_xlabel(r"board temperature at start of run ($^\circ$C)")
ax.set_ylabel(r"accuracy (%)")
ax.grid(alpha=0.22, lw=0.4)
ax.legend(fontsize=5.8, loc="lower left", frameon=False, handletextpad=0.4)
fig.tight_layout(pad=0.4)
OUT = ROOT / "fig_p3c.pdf"
fig.savefig(OUT, bbox_inches="tight")
print("wrote", OUT, "below", hb, len(below), "above", ha, len(above))
