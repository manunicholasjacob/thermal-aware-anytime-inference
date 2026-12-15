#!/usr/bin/env python3
"""Analysis of P3 campaign 4 (paper3_campaign4_powered.json), written 22 Nov 2026 BEFORE the data
existed, following SPEC_campaign4.md's analysis plan:
  primary   accuracy difference adaptive-ctrl minus entropy-3.00 (block A), permutation test
            (Monte Carlo, 20,000 relabelings) and bootstrap 95% CI; also paired by repetition
            (each rep holds one run of every arm), sign-flip permutation on the 20 paired differences
  secondary cap-violation seconds and mean temperature, same tests
  strata    start temperature below / at-or-above the 49 C cap
  block B   adaptive-ctrl (3 C band) vs ctrl-band1, ctrl-band6, always-exit2
  order     mean of each arm by position (Williams balance means position is not confounded)
Usage: python analyze_campaign4.py <paper3_campaign4_powered.json>
"""
import json, random, statistics as st, sys
from collections import defaultdict

CAP = 49.0
runs = json.load(open(sys.argv[1]))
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


def summ(rs, key):
    v = [r[key] for r in rs]
    return f"mean {st.mean(v):7.2f} sd {st.stdev(v) if len(v) > 1 else 0:6.2f} n {len(v)}"


def compare(block, a, b, keys=("real_acc", "cap_viol_s", "mean_temp")):
    A = [r for r in runs if r.get("block", "A") == block and r["policy"] == a]
    Bb = [r for r in runs if r.get("block", "A") == block and r["policy"] == b]
    if not A or not Bb:
        print(f"  {a} vs {b}: missing data"); return
    print(f"\n[{block}] {a} minus {b}")
    for k in keys:
        x, y = [r[k] for r in A], [r[k] for r in Bb]
        lo, hi = boot(x, y)
        print(f"  {k:10s} diff {st.mean(x) - st.mean(y):+7.2f}  boot95 [{lo:+.2f}, {hi:+.2f}]  perm p {mc_perm(x, y):.4f}")
        pa = {r["rep"]: r[k] for r in A}; pb = {r["rep"]: r[k] for r in Bb}
        d = [pa[i] - pb[i] for i in pa if i in pb]
        if len(d) >= 5:
            print(f"  {'':10s} paired by rep: mean {st.mean(d):+7.2f}  sign-flip p {signflip(d):.4f}  (n {len(d)})")


print(f"runs: {len(runs)}; gate failed to bind: {sum(not r['gate_bound'] for r in runs)}")
for block in ("A", "B"):
    arms = sorted({r["policy"] for r in runs if r.get("block", "A") == block})
    print(f"\n== block {block} ==")
    for a in arms:
        rs = [r for r in runs if r.get("block", "A") == block and r["policy"] == a]
        print(f"  {a:14s} acc {summ(rs, 'real_acc')} | viol {summ(rs, 'cap_viol_s')} | meanT {summ(rs, 'mean_temp')}")
    pos = defaultdict(list)
    for r in runs:
        if r.get("block", "A") == block:
            pos[(r["policy"], r["position"])].append(r["real_acc"])
    print("  accuracy by position:", {a: [round(st.mean(pos[(a, p)]), 2) for p in range(1, 5) if pos[(a, p)]] for a in arms})

compare("A", "adaptive-ctrl", "entropy-3.00")
compare("A", "adaptive-ctrl", "always-final")
compare("A", "entropy-3.00", "always-final")
for b in ("ctrl-band1", "ctrl-band6", "always-exit2"):
    compare("B", "adaptive-ctrl", b)

print("\n== start-temperature strata (block A, adaptive-ctrl and entropy-3.00) ==")
for a in ("adaptive-ctrl", "entropy-3.00"):
    for lab, f in (("start < 49 C", lambda t: t < CAP), ("start >= 49 C", lambda t: t >= CAP)):
        rs = [r for r in runs if r.get("block", "A") == "A" and r["policy"] == a and f(r["start_temp"])]
        if rs:
            full = sum(r["real_acc"] >= 33.0 for r in rs)
            print(f"  {a:14s} {lab}: n {len(rs)}  acc {st.mean(r['real_acc'] for r in rs):.2f}  runs at >= 33% acc: {full}/{len(rs)}")
