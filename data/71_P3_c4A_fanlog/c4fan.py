#!/usr/bin/env python3
"""71_P3_c4A_fanlog: campaign 4 block A rerun with fan state and CPU clock logged at 1 Hz.

Reviewer point: P3 mock review, methods F1 and domain M1 (cooling not recorded; the released records show a state
that switches near 50 C) and domain item 10 ("Rerun C4 block A (controller, entropy tau=3.0, always-final, exit2)
with fan state and CPU frequency logged at 1 Hz").
Same harness functions as campaign 4 (paper3_controller_exp.run_policy, make_controller with the 3 C band,
paper3_entropy_sweep.run_entropy_policy), 90 s per run, 1400 req/s, 49.0 C cap, four workers, 15 s between arms,
46.0 C binding gate (max 240 s), 46.5 C ambient pre-gate, Williams square per block of 4 reps.
Difference from C4 block A: arm always-exit1 replaced by always-exit2 (the reviewer's arm set), 20 reps,
new seed, the fan and clock sidecar log, and each run's wall-clock start and end recorded for the join.
The cooling hardware is whatever is on the board today; this run does not change it.
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path.home()))
import paper3_campaign4_powered as C4      # noqa: E402  (imports the harness modules; main() not called)
P3, S1 = C4.P3, C4.S1

REPS = int(os.environ.get("R2_REPS", "20"))
SEED = int(os.environ.get("R2_SEED", "20261204"))
ARMS = ["adaptive-ctrl", "entropy-3.00", "always-final", "always-exit2"]
OUT = Path(sys.argv[1])
if OUT.exists():
    sys.exit("refusing to overwrite %s" % OUT)

plan = C4.schedule(REPS, SEED, ARMS)
pos = {a: [0] * 4 for a in ARMS}
for row in plan:
    for p, a in enumerate(row):
        pos[a][p] += 1
print("R2 C4A-fan: %d reps x %d arms, seed %d, position counts %s" % (REPS, len(ARMS), SEED, pos), flush=True)
C4.wait_ambient()
runs = []
for rep, names in enumerate(plan, 1):
    static = {"always-exit2": lambda T: "exit2", "always-final": lambda T: "final",
              "adaptive-ctrl": P3.make_controller(C4.CAP)}
    for p, name in enumerate(names, 1):
        t_start, waited, bound = C4.gate()
        w0 = time.time()
        if name.startswith("entropy"):
            r = S1.run_entropy_policy(float(name.split("-")[1]), C4.RATE, C4.CAP, C4.DUR); r["kind"] = "entropy"
        else:
            r = P3.run_policy(name, static[name], C4.RATE, C4.CAP, C4.DUR); r["kind"] = "paper"
        r.update(rep=rep, position=p, start_temp=t_start, gate_wait_s=waited, gate_bound=bound, seed=SEED,
                 campaign="R2-C4A-fan", block="A", wall_start=w0, wall_end=time.time())
        runs.append(r)
        print("[rep %d/%d] %-14s acc=%6.2f meanT=%5.2f maxT=%5.2f viol=%3ds startT=%.2f%s"
              % (rep, p, r["policy"], r["real_acc"], r["mean_temp"], r["max_temp"], r["cap_viol_s"], t_start,
                 "" if bound else " GATE-DID-NOT-BIND"), flush=True)
        json.dump(runs, open(OUT, "w"), indent=1)
        time.sleep(15)
print("done: %d runs, gate failed to bind on %d" % (len(runs), sum(1 for r in runs if not r["gate_bound"])), flush=True)
