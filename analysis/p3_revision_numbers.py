#!/usr/bin/env python3
"""P3 revision: every number the revised manuscript takes from the released records.

Re-analysis of EXISTING data only (no new measurement). Reads revision/data/*.json and
writes revision/numbers_rev.tex (LaTeX macros and table bodies) plus a plain-text log.

Conventions (stated in the manuscript):
  * mean and POPULATION standard deviation over repetitions (statistics.pstdev);
  * differences are controller minus entropy tau=3.0;
  * 95% intervals are percentile bootstrap, 20,000 resamples, seed 1;
  * campaign 2 p-values: exact two-sided permutation test (all 252 splits);
  * campaign 3 p-values: two-sided permutation test with labels shuffled WITHIN each
    start-temperature target (the design is stratified), 100,000 draws, seed 2;
  * latch: two-sided Fisher exact test.

Usage: python p3_revision_numbers.py
"""
import itertools
import json
import math
import random
import re
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = HERE.parent
D = REV / "data"
OUT_TEX = REV / "numbers_rev.tex"
OUT_LOG = HERE / "p3_revision_numbers_output.txt"
CAP = 49.0

log_lines = []


def log(s=""):
    print(s)
    log_lines.append(s)


def load(n):
    return json.load(open(D / n))


def arm(runs, p, key="policy"):
    return [r for r in runs if r[key] == p]


def m(xs):
    return st.mean(xs)


def psd(xs):
    return st.pstdev(xs) if len(xs) > 1 else 0.0


def boot_ci(x, y, B=20000, seed=1):
    rng = random.Random(seed)
    ds = sorted(m([rng.choice(x) for _ in x]) - m([rng.choice(y) for _ in y]) for _ in range(B))
    return ds[int(0.025 * B)], ds[int(0.975 * B) - 1]


def boot_ci_strat(xs_by, ys_by, B=20000, seed=1):
    """Bootstrap within strata, difference of pooled means."""
    rng = random.Random(seed)
    ds = []
    for _ in range(B):
        a, b = [], []
        for k in xs_by:
            a += [rng.choice(xs_by[k]) for _ in xs_by[k]]
            b += [rng.choice(ys_by[k]) for _ in ys_by[k]]
        ds.append(m(a) - m(b))
    ds.sort()
    return ds[int(0.025 * B)], ds[int(0.975 * B) - 1]


def perm_exact(x, y):
    obs = abs(m(x) - m(y))
    pool = x + y
    n = len(x)
    hits = tot = 0
    for idx in itertools.combinations(range(len(pool)), n):
        s = set(idx)
        a = [pool[i] for i in idx]
        b = [pool[i] for i in range(len(pool)) if i not in s]
        tot += 1
        hits += abs(m(a) - m(b)) >= obs - 1e-12
    return hits / tot


def perm_strat(xs_by, ys_by, N=100000, seed=2):
    rng = random.Random(seed)
    xa = sum(xs_by.values(), [])
    ya = sum(ys_by.values(), [])
    obs = abs(m(xa) - m(ya))
    hits = 0
    for _ in range(N):
        a, b = [], []
        for k in xs_by:
            pool = xs_by[k] + ys_by[k]
            rng.shuffle(pool)
            a += pool[:len(xs_by[k])]
            b += pool[len(xs_by[k]):]
        hits += abs(m(a) - m(b)) >= obs - 1e-12
    return (hits + 1) / (N + 1)


def fisher(a, b, c, d):
    n1, n2, k = a + b, c + d, a + c
    N = n1 + n2

    def p(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(N, k)
    p0 = p(a)
    return sum(p(x) for x in range(max(0, k - n2), min(k, n1) + 1) if p(x) <= p0 + 1e-12)


def fmt_p(p):
    if p < 0.001:
        return "$<$0.001"
    return "%.3f" % p if p < 0.01 else "%.2f" % p


def pm(x, s, d=2):
    return ("%." + str(d) + "f$\\,\\pm\\,$%." + str(d) + "f") % (x, s)


macros = {}


def mac(name, val):
    macros[name] = val


def main():
    single = load("paper3_controller_results.json")
    reps = load("paper3_controller_reps.json")
    c1 = load("paper3_entropy_sweep.json")
    c2 = load("paper3_entropy_sweep2.json")
    c3 = load("paper3_ratchet_sweep.json")
    cap = load("paper3_cap_sweep.json")
    band = load("paper3_band_sweep.json")

    # ---------------- run counts and start-temperature ranges -------------
    log("== Campaigns")
    def rng_of(runs, key):
        v = [r[key] for r in runs if key in r]
        return (min(v), max(v)) if v else (None, None)
    rows = []
    spec = [
        ("S", single, None, "fixed", "50.5\\,$^\\circ$C gate", 90),
        ("R", reps, "start_temp", "fixed", "50.5\\,$^\\circ$C gate", 90),
        ("C1", c1, "start_temp", "fixed", "50.5\\,$^\\circ$C gate (never waited)", 90),
        ("C2", c2, "start_temp", "randomised", "46.0\\,$^\\circ$C gate, max 240\\,s", 90),
        ("C3", c3, "start_temp", "randomised", "heat to target", 90),
        ("CS", cap, "temp_before", "alternating caps", "none", 60),
        ("BS", band, "temp_before", "alternating bands", "none", 60),
    ]
    total = 0
    for cid, runs, key, order, startc, dur in spec:
        lo, hi = rng_of(runs, key) if key else (None, None)
        total += len(runs)
        log("  %-3s n=%3d order=%-18s start=%s dur=%d range=%s"
            % (cid, len(runs), order, startc, dur, (lo, hi)))
        rows.append((cid, len(runs), lo, hi))
    log("  total thermal runs %d; C1+C2+C3 = %d" % (total, len(c1) + len(c2) + len(c3)))
    mac("nrTotalRuns", str(total))
    mac("nrMainRuns", str(len(c1) + len(c2) + len(c3)))
    rr = {cid: (lo, hi) for cid, _, lo, hi in rows}
    for cid, tag in (("R", "R"), ("C1", "CA"), ("C2", "CB"), ("C3", "CC"), ("CS", "CS"), ("BS", "BS")):
        lo, hi = rr[cid]
        mac("nrStart%sLo" % tag, "%.2f" % lo)
        mac("nrStart%sHi" % tag, "%.2f" % hi)
    nb = sum(1 for r in c2 if not r["gate_bound"])
    mac("nrCBGateMiss", str(nb))
    c3miss = sum(1 for r in c3 if not r["start_hit"])
    mac("nrCCStartMiss", str(c3miss))
    log("  C2 gate did not bind: %d/45; C3 start target missed: %d/40" % (nb, c3miss))

    # ---------------- Table: fixed-order repetitions (R), population sd -----
    log("\n== R (fixed order, Sept reps), population sd")
    body = []
    for p, lab in (("always-exit1", "always-exit1"), ("always-exit2", "always-exit2"),
                   ("always-final", "always-final"), ("adaptive-ctrl", "controller")):
        a = arm(reps, p)
        acc = [r["real_acc"] for r in a]
        v = [r["cap_viol_s"] for r in a]
        mt = [r["mean_temp"] for r in a]
        xt = [r["max_temp"] for r in a]
        p50 = [r["p50"] for r in a]
        p99 = [r["p99"] for r in a]
        log("  %-14s acc %.2f+-%.2f viol %.1f+-%.1f meanT %.2f+-%.2f maxT %.2f p50 %.3f p99 %.3f"
            % (p, m(acc), psd(acc), m(v), psd(v), m(mt), psd(mt), m(xt), m(p50), m(p99)))
        body.append("%s & %s & %s & %.1f / %.1f & %.3f & %.3f \\\\" % (
            lab, pm(m(acc), psd(acc)), pm(m(v), psd(v), 1), m(mt), m(xt), m(p50), m(p99)))
    mac("nrTableReps", "%\n" + "\n".join(body))

    # ---------------- Table: campaign 1 vs 2 (all arms) -------------------
    log("\n== C1 (fixed) vs C2 (randomised), all arms")
    order = ["always-exit1", "always-exit2", "always-final", "adaptive-ctrl",
             "entropy-1.50", "entropy-2.50", "entropy-3.00", "entropy-3.50", "entropy-4.00"]
    lab = {"always-exit1": "always-exit1", "always-exit2": "always-exit2",
           "always-final": "always-final", "adaptive-ctrl": "controller"}
    body = []
    for p in order:
        a1, a2 = arm(c1, p), arm(c2, p)
        acc1 = [r["real_acc"] for r in a1]
        acc2 = [r["real_acc"] for r in a2]
        v1 = [r["cap_viol_s"] for r in a1]
        v2 = [r["cap_viol_s"] for r in a2]
        t2 = [r["mean_temp"] for r in a2]
        name = lab[p] if p in lab else "entropy $\\tau$=%.1f" % float(p.split("-")[1])
        log("  %-14s acc %.2f -> %.2f+-%.2f  viol %.1f+-%.1f -> %.1f+-%.1f  meanT2 %.2f+-%.2f"
            % (p, m(acc1), m(acc2), psd(acc2), m(v1), psd(v1), m(v2), psd(v2), m(t2), psd(t2)))
        acc1s = "%.2f" % m(acc1) if psd(acc1) < 0.005 else pm(m(acc1), psd(acc1))
        acc2s = "%.2f" % m(acc2) if psd(acc2) < 0.005 else pm(m(acc2), psd(acc2))
        gm = sum(1 for r in a2 if not r["gate_bound"])
        body.append("%s & %s & %s & %s & %s & %s & %d of %d \\\\" % (
            name, acc1s, acc2s, pm(m(v1), psd(v1), 1), pm(m(v2), psd(v2), 1), pm(m(t2), psd(t2)),
            gm, len(a2)))
        if p == "entropy-1.50":
            body.insert(len(body) - 1, "\\midrule")
    mac("nrTableCampOneTwo", "%\n" + "\n".join(body))
    a1 = arm(c1, "adaptive-ctrl")
    a2 = arm(c2, "adaptive-ctrl")
    mac("nrCACtrl", pm(m([r["real_acc"] for r in a1]), psd([r["real_acc"] for r in a1])))
    mac("nrCBCtrl", pm(m([r["real_acc"] for r in a2]), psd([r["real_acc"] for r in a2])))
    mac("nrCACtrlViol", "%.1f" % m([r["cap_viol_s"] for r in a1]))
    mac("nrCBCtrlViol", "%.1f" % m([r["cap_viol_s"] for r in a2]))
    ctl_shift = m([r["real_acc"] for r in a1]) - m([r["real_acc"] for r in a2])
    mac("nrCtrlShift", "%.1f" % ctl_shift)

    # ---------------- head-to-head statistics: C2 and C3 ------------------
    log("\n== Controller minus entropy tau=3.0")
    stat_rows = []
    labels = {"real_acc": "accuracy (pt)", "mean_temp": "mean temp. ($^\\circ$C)",
              "cap_viol_s": "time over cap (s)"}
    # C2
    a, e = arm(c2, "adaptive-ctrl"), arm(c2, "entropy-3.00")
    for k in ("real_acc", "mean_temp", "cap_viol_s"):
        x = [r[k] for r in a]
        y = [r[k] for r in e]
        lo, hi = boot_ci(x, y)
        p = perm_exact(x, y)
        d = m(x) - m(y)
        dec = 1 if k == "cap_viol_s" else 2
        log("  C2 %-10s ctrl %.2f ent %.2f diff %+.2f CI [%+.2f, %+.2f] perm p %.3f"
            % (k, m(x), m(y), d, lo, hi, p))
        stat_rows.append(("C2", k, m(x), m(y), d, lo, hi, p, dec))
        tag = {"real_acc": "Acc", "mean_temp": "Temp", "cap_viol_s": "Viol"}[k]
        f = "%+." + str(dec) + "f"
        mac("nrCB%sDiff" % tag, f % d)
        mac("nrCB%sCI" % tag, ("[" + f + ", " + f + "]") % (lo, hi))
        mac("nrCB%sP" % tag, fmt_p(p))
    # C3, stratified by target
    a, e = arm(c3, "adaptive-ctrl", "arm"), arm(c3, "entropy-3.00", "arm")
    targets = sorted(set(r["target_start"] for r in c3))
    for k in ("real_acc", "mean_temp", "cap_viol_s"):
        xb = {t: [r[k] for r in a if r["target_start"] == t] for t in targets}
        yb = {t: [r[k] for r in e if r["target_start"] == t] for t in targets}
        x = sum(xb.values(), [])
        y = sum(yb.values(), [])
        lo, hi = boot_ci_strat(xb, yb)
        p = perm_strat(xb, yb)
        d = m(x) - m(y)
        dec = 1 if k == "cap_viol_s" else 2
        log("  C3 %-10s ctrl %.2f ent %.2f diff %+.2f CI [%+.2f, %+.2f] strat perm p %.4f"
            % (k, m(x), m(y), d, lo, hi, p))
        stat_rows.append(("C3", k, m(x), m(y), d, lo, hi, p, dec))
        tag = {"real_acc": "Acc", "mean_temp": "Temp", "cap_viol_s": "Viol"}[k]
        f = "%+." + str(dec) + "f"
        mac("nrCC%sDiff" % tag, f % d)
        mac("nrCC%sCI" % tag, ("[" + f + ", " + f + "]") % (lo, hi))
        mac("nrCC%sP" % tag, fmt_p(p))
    body = []
    for camp, k, mx, my, d, lo, hi, p, dec in stat_rows:
        f = "%." + str(dec) + "f"
        fs = "%+." + str(dec) + "f"
        cname = {"C2": "C2 ($n$=5+5)", "C3": "C3 ($n$=20+20)"}[camp]
        body.append(("%s & %s & " + f + " & " + f + " & " + fs + " & [" + fs + ", " + fs + "] & %s \\\\")
                    % (cname if k == "real_acc" else "", labels[k], mx, my, d, lo, hi, fmt_p(p)))
        if camp == "C2" and k == "cap_viol_s":
            body.append("\\midrule")
    mac("nrTableHeadToHead", "%\n" + "\n".join(body))

    # per-target C3 table
    log("\n== C3 per target")
    body = []
    for t in targets:
        ca = [r for r in a if r["target_start"] == t]
        ea = [r for r in e if r["target_start"] == t]
        st_c = [r["start_temp"] for r in ca]
        row = (t, m(st_c), min(st_c), max(st_c),
               m([r["real_acc"] for r in ca]), psd([r["real_acc"] for r in ca]),
               m([r["cap_viol_s"] for r in ca]), psd([r["cap_viol_s"] for r in ca]),
               m([r["real_acc"] for r in ea]),
               m([r["cap_viol_s"] for r in ea]), psd([r["cap_viol_s"] for r in ea]))
        log("  target %.1f: achieved %.2f [%.2f, %.2f]; ctrl acc %.2f+-%.2f viol %.1f+-%.1f; "
            "ent acc %.2f viol %.1f+-%.1f" % row)
        uc = sum(1 for r in ca if r["start_how"] != "heat")
        ue = sum(1 for r in ea if r["start_how"] != "heat")
        log("    unconditioned (start_how none): controller %d, entropy %d" % (uc, ue))
        body.append("%.1f & %.2f to %.2f & %s & %s & %d & %.2f & %s & %d \\\\" % (
            t, row[2], row[3], pm(row[4], row[5]), pm(row[6], row[7], 1), uc, row[8],
            pm(row[9], row[10], 1), ue))
    mac("nrTablePerTarget", "%\n" + "\n".join(body))

    # latch
    below = [r for r in a if r["start_temp"] < CAP]
    above = [r for r in a if r["start_temp"] >= CAP]
    fb = sum(r["real_acc"] >= 33.4 for r in below)
    fa = sum(r["real_acc"] >= 33.4 for r in above)
    pf = fisher(fb, len(below) - fb, fa, len(above) - fa)
    log("\n== Latch: %d/%d below, %d/%d at/above, Fisher p=%.4f" % (fb, len(below), fa, len(above), pf))
    mac("nrLatchBelow", "%d of %d" % (fb, len(below)))
    mac("nrLatchAbove", "%d of %d" % (fa, len(above)))
    mac("nrLatchP", "%.4f" % pf)
    # linear slope of accuracy on start temperature (controller)
    xs = [r["start_temp"] for r in a]
    ys = [r["real_acc"] for r in a]
    xm, ym = m(xs), m(ys)
    sxx = sum((x - xm) ** 2 for x in xs)
    sxy = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
    b = sxy / sxx
    res = [y - (ym + b * (x - xm)) for x, y in zip(xs, ys)]
    s2 = sum(r * r for r in res) / (len(xs) - 2)
    t = b / math.sqrt(s2 / sxx)
    r2 = 1 - sum(r * r for r in res) / sum((y - ym) ** 2 for y in ys)
    log("  slope %.2f pt/C, t=%.2f, R2=%.3f, n=%d" % (b, t, r2, len(xs)))
    mac("nrSlope", "%.2f" % b)
    mac("nrSlopeT", "%.2f" % t)
    mac("nrSlopeRsq", "%.2f" % r2)
    odd = [r for r in below if r["real_acc"] < 33.4]
    for o in odd:
        log("  exception: start %.2f acc %.2f exit1 %.0f%%" % (o["start_temp"], o["real_acc"],
                                                            o["exit_mix"].get("exit1", 0)))
    if odd:
        mac("nrOddStart", "%.2f" % odd[0]["start_temp"])
        mac("nrOddAcc", "%.2f" % odd[0]["real_acc"])
        mac("nrOddExitOne", "%.0f" % odd[0]["exit_mix"].get("exit1", 0))

    # ---------------- verification additions (22 Nov 2026) -----------------
    # (a) C3 sensitivity: conditioned runs only (start_how == "heat"). Four of 40 runs
    #     were never conditioned (start reading within 0.3 C of target, so set_start did
    #     nothing). Strata are then unbalanced, so the statistic is the mean over
    #     targets of the within-target difference (equal weight per target), with a
    #     within-target bootstrap and a within-target permutation test of the same
    #     statistic.
    def strat_stat(xb, yb):
        ks = [k for k in xb if xb[k] and yb[k]]
        return m([m(xb[k]) - m(yb[k]) for k in ks])

    def boot_strat_eq(xb, yb, B=20000, seed=1):
        rng = random.Random(seed)
        ds = []
        for _ in range(B):
            xr = {k: [rng.choice(v) for v in [xb[k]] for _ in v] for k in xb}
            yr = {k: [rng.choice(v) for v in [yb[k]] for _ in v] for k in yb}
            ds.append(strat_stat(xr, yr))
        ds.sort()
        return ds[int(0.025 * B)], ds[int(0.975 * B) - 1]

    def perm_strat_eq(xb, yb, N=100000, seed=2):
        rng = random.Random(seed)
        obs = abs(strat_stat(xb, yb))
        hits = 0
        for _ in range(N):
            xr, yr = {}, {}
            for k in xb:
                pool = xb[k] + yb[k]
                rng.shuffle(pool)
                xr[k], yr[k] = pool[:len(xb[k])], pool[len(xb[k]):]
            hits += abs(strat_stat(xr, yr)) >= obs - 1e-12
        return (hits + 1) / (N + 1)

    log("\n== C3 sensitivity: conditioned runs only (start_how == heat)")
    ac = [r for r in a if r["start_how"] == "heat"]
    ec = [r for r in e if r["start_how"] == "heat"]
    log("  controller n=%d, entropy n=%d (excluded: %s)" % (len(ac), len(ec), [
        (r["arm"], r["target_start"], r["rep"], r["start_temp"]) for r in a + e
        if r["start_how"] != "heat"]))
    sens = []
    for k in ("real_acc", "mean_temp", "cap_viol_s"):
        xb = {t: [r[k] for r in ac if r["target_start"] == t] for t in targets}
        yb = {t: [r[k] for r in ec if r["target_start"] == t] for t in targets}
        d = strat_stat(xb, yb)
        lo, hi = boot_strat_eq(xb, yb)
        pp = perm_strat_eq(xb, yb)
        dec = 1 if k == "cap_viol_s" else 2
        log("  C3-cond %-10s ctrl %.2f ent %.2f target-mean diff %+.2f CI [%+.2f, %+.2f] p %.4f"
            % (k, m(sum(xb.values(), [])), m(sum(yb.values(), [])), d, lo, hi, pp))
        log("    per target diffs: %s" % ["%.1f:%+.2f" % (t, m(xb[t]) - m(yb[t])) for t in targets])
        # table columns: equal-weight means over targets (the same weighting as the
        # difference), so the row subtracts (mock-review fix, 3 Dec 2026)
        ks_ = [t for t in targets if xb[t] and yb[t]]
        sens.append((k, m([m(xb[t]) for t in ks_]), m([m(yb[t]) for t in ks_]), d, lo, hi, pp, dec))
    body = macros["nrTableHeadToHead"].split("\n")
    body.append("\\midrule")
    for k, mx, my, d, lo, hi, pp, dec in sens:
        f = "%." + str(dec) + "f"
        fs = "%+." + str(dec) + "f"
        cname = "C3 cond.\\ ($n$=%d+%d)" % (len(ac), len(ec))
        body.append(("%s & %s & " + f + " & " + f + " & " + fs + " & [" + fs + ", " + fs + "] & %s \\\\")
                    % (cname if k == "real_acc" else "", labels[k], mx, my, d, lo, hi, fmt_p(pp)))
    mac("nrTableHeadToHead", "\n".join(body))
    mac("nrCCUncond", str(len(a) + len(e) - len(ac) - len(ec)))
    mac("nrCCUncondEnt", str(len(e) - len(ec)))

    # (b) C2: controller against every other arm (exact permutation, bootstrap CI).
    log("\n== C2: controller minus each other arm (exact permutation over 252 splits)")
    ctrl2 = arm(c2, "adaptive-ctrl")
    body = []
    ntests = 0
    for p_ in order:
        if p_ == "adaptive-ctrl":
            continue
        o = arm(c2, p_)
        name = lab[p_] if p_ in lab else "entropy $\\tau$=%.1f" % float(p_.split("-")[1])
        cells = []
        for k in ("real_acc", "cap_viol_s", "mean_temp"):
            x = [r[k] for r in ctrl2]
            y = [r[k] for r in o]
            d = m(x) - m(y)
            lo, hi = boot_ci(x, y)
            pp = perm_exact(x, y)
            ntests += 1
            dec = 1 if k == "cap_viol_s" else 2
            fs = "%+." + str(dec) + "f"
            cells.append((fs + " [" + fs + ", " + fs + "] & %.3f") % (d, lo, hi, pp))
            log("  %-14s %-10s diff %+.2f CI [%+.2f, %+.2f] p %.3f" % (p_, k, d, lo, hi, pp))
        body.append("%s & %s \\\\" % (name, " & ".join(cells)))
        if p_ == "always-final":
            body.append("\\midrule")
    mac("nrTableCtwoAll", "%\n" + "\n".join(body))
    mac("nrCtwoNTests", str(ntests))
    log("  tests in this table: %d (unadjusted)" % ntests)

    # (c) C2 controller runs: start temperature against outcome.
    log("\n== C2 controller runs: start temperature against outcome")
    body = []
    for r in sorted(ctrl2, key=lambda r: r["position"]):
        mix = r["exit_mix"]
        log("  rep %d pos %d start %.2f gate %s wait %.0f acc %.2f viol %d exit1 %.1f%%"
            % (r["rep"], r["position"], r["start_temp"], r["gate_bound"], r["gate_wait_s"],
               r["real_acc"], r["cap_viol_s"], mix.get("exit1", 0)))
        body.append("%d & %d & %.2f & %s & %.0f & %.1f & %.2f & %d \\\\" % (
            r["rep"], r["position"], r["start_temp"], "yes" if r["gate_bound"] else "no",
            r["gate_wait_s"], mix.get("exit1", 0), r["real_acc"], r["cap_viol_s"]))
    mac("nrTableCtwoCtrl", "%\n" + "\n".join(body))
    b2 = [r for r in ctrl2 if r["start_temp"] < CAP]
    f2 = sum(r["real_acc"] >= 33.4 for r in b2)
    mac("nrCtwoFullBelow", "%d of %d" % (f2, len(b2)))
    mac("nrPooledFullBelow", "%d of %d" % (f2 + fb, len(b2) + len(below)))
    log("  C2 controller starts below cap: %d, full accuracy (>=33.4%%): %d; pooled with C3: %d of %d"
        % (len(b2), f2, f2 + fb, len(b2) + len(below)))
    gm_c = sum(1 for r in ctrl2 if not r["gate_bound"])
    gm_e = sum(1 for r in arm(c2, "entropy-3.00") if not r["gate_bound"])
    gm_o = sum(1 for r in c2 if r["policy"] != "adaptive-ctrl" and not r["gate_bound"])
    log("  C2 gate misses: controller %d/5, entropy-3.00 %d/5, all other arms %d/40" % (gm_c, gm_e, gm_o))

    # ---------------- latency from C2 and C3 (I-07) ------------------------
    log("\n== Service-time p50/p99 (ms), per-run values averaged over runs")
    body = []
    for p in ("always-exit1", "always-exit2", "always-final", "adaptive-ctrl", "entropy-3.00"):
        r2 = arm(c2, p)
        r3 = arm(c3, p, "arm") if p in ("adaptive-ctrl", "entropy-3.00") else []
        def stat(rs):
            if not rs:
                return None
            p50 = [r["p50"] for r in rs]
            p99 = [r["p99"] for r in rs]
            ratio = [r["p99"] / r["p50"] for r in rs]
            return m(p50), psd(p50), m(p99), psd(p99), m(ratio), min(ratio), max(ratio)
        s2_, s3_ = stat(r2), stat(r3)
        log("  %-14s C2 %s   C3 %s" % (p, s2_, s3_))
        name = lab[p] if p in lab else "entropy $\\tau$=3.0"
        def cell(s):
            if s is None:
                return "& n/a & n/a & n/a"
            return "& %s & %s & %.2f" % (pm(s[0], s[1], 3), pm(s[2], s[3], 3), s[4])
        body.append("%s %s %s \\\\" % (name, cell(s2_), cell(s3_)))
        if p == "adaptive-ctrl":
            mac("nrCtrlRatioCB", "%.1f" % s2_[4])
            mac("nrCtrlRatioCBLo", "%.1f" % s2_[5])
            mac("nrCtrlRatioCBHi", "%.1f" % s2_[6])
            mac("nrCtrlRatioCC", "%.1f" % s3_[4])
            mac("nrCtrlPFiftyCB", pm(s2_[0], s2_[1], 3))
            mac("nrCtrlPNinetyNineCB", pm(s2_[2], s2_[3], 3))
        if p.startswith("always"):
            mac("nrRatio" + {"always-exit1": "ExitOne", "always-exit2": "ExitTwo",
                             "always-final": "Final"}[p] + "CB", "%.2f" % s2_[4])
    mac("nrTableLatency", "%\n" + "\n".join(body))
    s = arm(single, "adaptive-ctrl")[0]
    log("  single run S controller p50 %.3f p99 %.3f ratio %.1f" % (s["p50"], s["p99"], s["p99"] / s["p50"]))
    mac("nrSingleRatio", "%.1f" % (s["p99"] / s["p50"]))
    rc = arm(reps, "adaptive-ctrl")
    rat = [r["p99"] / r["p50"] for r in rc]
    log("  R controller p99/p50 per run: %s mean %.1f" % (["%.1f" % x for x in rat], m(rat)))
    mac("nrRepsRatio", "%.1f" % m(rat))
    mac("nrRepsRatioLo", "%.1f" % min(rat))
    mac("nrRepsRatioHi", "%.1f" % max(rat))

    # ---------------- thermal budget from repetitions (I-10) ---------------
    log("\n== Sub-saturation thermal budget (mean board temperature)")
    for name, runs in (("R", reps), ("C2", c2)):
        f = [r["mean_temp"] for r in arm(runs, "always-final")]
        e1 = [r["mean_temp"] for r in arm(runs, "always-exit1")]
        log("  %s always-final %.2f+-%.2f  always-exit1 %.2f+-%.2f  gap %.2f"
            % (name, m(f), psd(f), m(e1), psd(e1), m(f) - m(e1)))
        tag = "R" if name == "R" else "CB"
        mac("nrBudget%sFinal" % tag, pm(m(f), psd(f)))
        mac("nrBudget%sExitOne" % tag, pm(m(e1), psd(e1)))
        mac("nrBudget%sGap" % tag, "%.1f" % (m(f) - m(e1)))

    # ---------------- write ------------------------------------------------
    with open(OUT_TEX, "w", encoding="ascii") as fh:
        fh.write("% generated by analysis/p3_revision_numbers.py from data/*.json; do not edit\n")
        for k, v in macros.items():
            v = re.sub(r"(?<![\w$\-])-(?=\d)", "$-$", v)
            fh.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    with open(OUT_LOG, "w", encoding="ascii") as fh:
        fh.write("\n".join(log_lines) + "\n")
    print("wrote", OUT_TEX)


if __name__ == "__main__":
    main()
