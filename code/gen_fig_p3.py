#!/usr/bin/env python3
"""Paper 3, Fig. 2: (a) accuracy against cap violations under a binding 49 C cap,
campaign 2 (randomised arm order, five repetitions per arm); (b) the accuracy-latency
Pareto of the early-exit policies (QDQ-clean). Measured on a Raspberry Pi 5.

Panel (a) was regenerated on 13 Oct 2026. The earlier version plotted the single
fixed-order run (controller at 2 s and 23.9%), which campaign 2 superseded: with the
arm order randomised the controller is dominated by the entropy-threshold baseline.
The earlier generator is in git history.

Data for (a): data/paper3_entropy_sweep2.json (45 runs, seed 20319103).
Means over the five repetitions; error bars are population standard deviations,
as in Table V and Fig. 3. Panel (b) is unchanged.
"""
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Type-3 fonts are rejected by some venues; 42 embeds TrueType instead.
plt.rcParams.update({"font.size": 8, "font.family": "serif", "figure.dpi": 300,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "mathtext.fontset": "dejavuserif"})
CTRL = "#c05621"; ST = "#2b6cb0"; ENT = "#90a4c8"; INK = "#1a1a1a"

ROOT = Path(__file__).resolve().parent.parent / "data"
runs = json.load(open(ROOT / "paper3_entropy_sweep2.json"))
by = {}
for r in runs:
    by.setdefault(r["policy"], []).append(r)
assert len(runs) == 45 and all(len(v) == 5 for v in by.values()), "campaign 2 shape changed"


def m(p, k):
    return st.mean(x[k] for x in by[p])


def sd(p, k):
    return st.pstdev([x[k] for x in by[p]])


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))

# (a) campaign 2: accuracy vs seconds over the cap
ent = sorted([p for p in by if p.startswith("entropy")], key=lambda p: float(p.split("-")[1]))
ax1.errorbar([m(p, "cap_viol_s") for p in ent], [m(p, "real_acc") for p in ent],
             xerr=[sd(p, "cap_viol_s") for p in ent], fmt="o", color=ENT, ms=3.6,
             mec=INK, mew=0.4, elinewidth=0.6, capsize=1.6, ls="none", zorder=2,
             label="entropy threshold")
TAU_OFF = {1.5: (-6, 5), 2.5: (4, 2), 3.0: (-30, 4), 3.5: (-4, -10), 4.0: (4, 2)}
for p in ent:
    tau = float(p.split("-")[1])
    bold = abs(tau - 3.0) < 1e-9
    ax1.annotate(r"$\tau$=%.1f" % tau, (m(p, "cap_viol_s"), m(p, "real_acc")),
                 textcoords="offset points", xytext=TAU_OFF[tau],
                 fontsize=6 if bold else 5.6, color=ST if bold else "#5a6f99",
                 fontweight="bold" if bold else "normal", zorder=5)

statics = ["always-exit1", "always-exit2", "always-final"]
ax1.errorbar([m(p, "cap_viol_s") for p in statics], [m(p, "real_acc") for p in statics],
             xerr=[sd(p, "cap_viol_s") for p in statics], fmt="s", color=ST, ms=4.2,
             mec=INK, mew=0.5, elinewidth=0.7, capsize=1.8, ls="none", zorder=3,
             label="static policies")
for p, off in zip(statics, ((4, -8), (4, -9), (-6, -10))):
    ax1.annotate(p.replace("always-", ""), (m(p, "cap_viol_s"), m(p, "real_acc")),
                 textcoords="offset points", xytext=off, fontsize=6.5, color=ST, zorder=5)

p = "adaptive-ctrl"
ax1.errorbar([m(p, "cap_viol_s")], [m(p, "real_acc")], xerr=[sd(p, "cap_viol_s")],
             yerr=[sd(p, "real_acc")], fmt="D", color=CTRL, ms=4.6, mec=INK, mew=0.5,
             elinewidth=0.8, capsize=2.0, ls="none", zorder=4, label="thermal-aware controller")
ax1.annotate("controller", (m(p, "cap_viol_s"), m(p, "real_acc")), textcoords="offset points",
             xytext=(6, -10), fontsize=6.5, color=CTRL, zorder=5)

ax1.set_xlabel(r"cap violations (s of 90 s, mean $\pm$ sd)")
ax1.set_ylabel("achieved accuracy (%)")
ax1.set_title(r"(a) Binding 49$^\circ$C cap, randomised arm order", fontsize=8)
ax1.set_xlim(-6, 92); ax1.set_ylim(17, 36)
ax1.legend(fontsize=5.6, loc="lower right", frameon=False, handletextpad=0.3)
ax1.spines[["top", "right"]].set_visible(False)

# (b) accuracy-latency Pareto (QDQ-clean), unchanged
lat = [0.086, 0.168, 0.594]; acc = [19.45, 32.73, 33.65]; names = ["exit1", "exit2", "final"]
ax2.plot(lat, acc, "-o", color=ST, ms=6, zorder=3, mec=INK, mew=.5)
for l, a, n in zip(lat, acc, names):
    dy = 0.9 if n == "exit1" else -1.4          # exit1 sits on the axis; label it above
    ax2.annotate(n, (l, a), fontsize=7, xytext=(l * 1.05, a + dy), color=INK)
ax2.set_xscale("log"); ax2.set_xlabel("latency per inference (ms, log)")
ax2.set_ylabel("top-1 accuracy (%)")
ax2.set_title("(b) Early-exit accuracy-latency Pareto", fontsize=8)
ax2.set_xticks([0.1, 0.2, 0.5]); ax2.set_xticklabels(["0.1", "0.2", "0.5"])
# the data spans less than a decade, so matplotlib labels the minor log ticks too
ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax2.spines[["top", "right"]].set_visible(False)

fig.tight_layout(pad=0.6)
fig.savefig("fig_p3.pdf", bbox_inches="tight"); fig.savefig("fig_p3.png", bbox_inches="tight", dpi=150)
print("wrote fig_p3.pdf/.png")
