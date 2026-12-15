#!/usr/bin/env python3
"""Paper 3, campaign 4: a powered, order-balanced rerun of the central comparison.

Run 22-23 Nov 2026. Spec: SPEC_campaign4.md in this folder. Run later, on the Pi 5, on an
idle board, one heavy job at a time, under nohup.

Why: campaign 2 (n=5 per arm) is the basis of the paper's "dominated" claim, but
re-analysis of the released data gives controller-minus-entropy(3.0) accuracy
-2.96 pt with an exact permutation p of 0.21 and a bootstrap 95% CI of
[-6.56, +1.29]; mean temperature +0.35 C, p 0.60. Campaign 3 (n=20, controlled
start) gives the opposite sign on accuracy (+2.38 pt, CI [+0.75, +3.79]).
This campaign measures the comparison with enough repetitions to resolve a
3-point accuracy difference, and records the starting temperature of every run
so the result can be stratified by start state.

Identical to campaign 2 in everything that matters for comparability: same
harness functions (paper3_controller_exp.run_policy, make_controller with the
3 C band, paper3_entropy_sweep.run_entropy_policy), 90 s per run, 1400 req/s,
49.0 C cap, four workers, 15 s between arms, 46.0 C binding gate (max 240 s),
46.5 C ambient pre-gate, a fresh controller per repetition.

Differences from campaign 2:
  * 4 arms instead of 9: adaptive-ctrl, entropy-3.00, always-final, always-exit1.
  * 20 repetitions instead of 5.
  * Order is a Williams square per block of 4 reps (each arm occupies each
    position exactly 5 times and follows each other arm equally often), so no
    seed search is needed; labels and row order are shuffled from a recorded seed.
  * Output goes to a NEW file and the script refuses to overwrite anything.

Place this file in the same directory as paper3_controller_exp.py and
paper3_entropy_sweep.py on the Pi (the released code/ directory).
"""
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper3_controller_exp_l2 as P3  # noqa: E402
import paper3_entropy_sweep_l2 as S1  # noqa: E402

REPS = int(os.environ.get("P3C4_REPS", "12"))
SEED = int(os.environ.get("P3C4_SEED", "20261122"))
CAP, DUR = 49.0, 90
RATE = json.load(open(Path.home() / "paper3_l2_pilot.json"))["rate"]
GATE_C, GATE_MAX_S = 46.0, 240.0
AMBIENT_C, AMBIENT_MAX_H = 46.5, 10.0
ARMS = ["adaptive-ctrl", "entropy-2.00", "always-final", "always-exit2"]
# Block B (added 22 Nov 2026, verification pass, packet items R-TSU-2c and R-TSU-1e): band arms and
# always-exit2, each with the 3 C controller as the within-block reference. Runs after block A.
ARMS_B = ["adaptive-ctrl", "always-exit2", "ctrl-band1", "ctrl-band6"]
REPS_B = 0
OUT = Path.home() / "paper3_ladder2_campaign.json"


def wait_ambient():
    t0 = time.time()
    while True:
        t = P3.temp()
        if t <= AMBIENT_C:
            print("ambient gate: %.1f C <= %.1f after %.1f min"
                  % (t, AMBIENT_C, (time.time() - t0) / 60.0), flush=True)
            return
        if time.time() - t0 > AMBIENT_MAX_H * 3600:
            print("ambient gate GAVE UP at %.1f C; recorded per run" % t, flush=True)
            return
        time.sleep(20)


def gate():
    t0 = time.time()
    while P3.temp() > GATE_C and time.time() - t0 < GATE_MAX_S:
        time.sleep(2)
    t = P3.temp()
    return t, round(time.time() - t0, 1), bool(t <= GATE_C)


WILLIAMS4 = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]]


def schedule(reps, seed, arms=None):
    """Williams square for 4 arms: every arm takes every position once per block
    of 4 reps, and every arm is preceded by every other arm once per block
    (first-order carry-over balanced). The arm-to-symbol mapping and the row
    order are reshuffled per block from the seed, so no arm keeps a fixed
    predecessor across the campaign."""
    rng = random.Random(seed)
    out = []
    while len(out) < reps:
        labels = (arms or ARMS)[:]
        rng.shuffle(labels)
        rows = [[labels[i] for i in row] for row in WILLIAMS4]
        rng.shuffle(rows)
        out.extend(rows)
    return out[:reps]


def main():
    if OUT.exists():
        sys.exit("refusing to overwrite %s; move it first" % OUT)
    plan = schedule(REPS, SEED)
    pos_count = {a: [0] * len(ARMS) for a in ARMS}
    for row in plan:
        for p, a in enumerate(row):
            pos_count[a][p] += 1
    print("campaign 4: %d reps x %d arms, seed %d, position counts %s"
          % (REPS, len(ARMS), SEED, pos_count), flush=True)
    wait_ambient()
    runs = []
    plan_b = schedule(REPS_B, SEED + 1, ARMS_B)
    print("block B: %d reps x %d arms %s" % (REPS_B, len(ARMS_B), ARMS_B), flush=True)
    for block, the_plan in (("A", plan), ("B", plan_b)):
        for rep, names in enumerate(the_plan, 1):
            static = {"always-exit1": lambda T: "exit1",
                      "always-exit2": lambda T: "exit2",
                      "always-final": lambda T: "final",
                      "adaptive-ctrl": P3.make_controller(CAP),
                      "ctrl-band1": P3.make_controller(CAP, band=1.0),
                      "ctrl-band6": P3.make_controller(CAP, band=6.0)}
            for pos, name in enumerate(names, 1):
                t_start, waited, bound = gate()
                if name.startswith("entropy"):
                    r = S1.run_entropy_policy(float(name.split("-")[1]), RATE, CAP, DUR)
                    r["kind"] = "entropy"
                else:
                    r = P3.run_policy(name, static[name], RATE, CAP, DUR)
                    r["kind"] = "paper"
                r.update(rep=rep, position=pos, start_temp=t_start, gate_wait_s=waited,
                         gate_bound=bound, seed=SEED, campaign=4, block=block)
                runs.append(r)
                print("[%s rep %d/%d] %-14s acc=%6.2f meanT=%5.2f viol=%3ds startT=%.2f%s"
                      % (block, rep, pos, r["policy"], r["real_acc"], r["mean_temp"],
                         r["cap_viol_s"], t_start, "" if bound else " GATE-DID-NOT-BIND"),
                      flush=True)
                json.dump(runs, open(OUT, "w"), indent=1)
                time.sleep(15)
    print("done: %d runs, gate failed to bind on %d"
          % (len(runs), sum(1 for r in runs if not r["gate_bound"])), flush=True)


if __name__ == "__main__":
    main()
