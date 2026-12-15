#!/usr/bin/env python3
"""Ladder 2 (L2) comparisons, recomputed 30 Nov 2026 with the same tests as analyze_campaign4.py
(bootstrap 95% CI from 5,000 resamples; two-sided Monte Carlo permutation test, 20,000
relabelings; paired sign-flip by repetition, 20,000 draws; seed 20261123). Written because the
"ladder 2 comparisons" block of ladder2_campaign_analysis.txt does not name the script or the
resample counts that produced it.
Usage: python p3_l2_compare.py  (reads ../data/paper3_ladder2_campaign.json)
"""
import json, random, statistics as st
from pathlib import Path

runs = json.load(open(Path(__file__).resolve().parent.parent / "data" / "paper3_ladder2_campaign.json"))
rng = random.Random(20261123)


def mc_perm(x, y, B=20000):
    obs = abs(st.mean(x) - st.mean(y)); pool = x + y; n = len(x); hits = 0
    for _ in range(B):
        rng.shuffle(pool)
        if abs(st.mean(pool[:n]) - st.mean(pool[n:])) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (B + 1)


def signflip(d, B=20000):
    obs = abs(st.mean(d)); hits = 0
    for _ in range(B):
        if abs(st.mean([v if rng.random() < 0.5 else -v for v in d])) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (B + 1)


def boot(x, y, B=5000):
    ds = sorted(st.mean([rng.choice(x) for _ in x]) - st.mean([rng.choice(y) for _ in y]) for _ in range(B))
    return ds[int(.025 * B)], ds[int(.975 * B)]


for b in ("entropy-2.00", "always-exit2", "always-final"):
    A = [r for r in runs if r["policy"] == "adaptive-ctrl"]; Bb = [r for r in runs if r["policy"] == b]
    print(f"adaptive-ctrl minus {b}")
    for k in ("real_acc", "cap_viol_s", "mean_temp"):
        x, y = [r[k] for r in A], [r[k] for r in Bb]
        lo, hi = boot(x, y)
        pa = {r["rep"]: r[k] for r in A}; pb = {r["rep"]: r[k] for r in Bb}
        d = [pa[i] - pb[i] for i in pa if i in pb]
        print(f"  {k:10s} diff {st.mean(x) - st.mean(y):+7.2f}  boot95 [{lo:+.2f}, {hi:+.2f}]  perm p {mc_perm(x, y):.4f}"
              f"  paired sign-flip p {signflip(d):.4f} (n {len(d)})")
