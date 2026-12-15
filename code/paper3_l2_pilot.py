#!/usr/bin/env python3
"""P3 E2a pilot (ladder 2): saturation throughput per INT8 exit (45 s, 4 threads, as E0), then the
request rate set by the same rule as the original design (rate / final-exit saturation = 1400 / 3765
= 0.372, the original's ratio on its own INT8 ladder per E0), then always-final and always-exit2 at that
rate for 90 s under the 49 C cap to see whether the cap binds. Output ~/paper3_l2_pilot.json."""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper3_controller_exp_l2 as P3
import paper3_e0_records as E0
OUT = Path.home() / "paper3_l2_pilot.json"
if OUT.exists(): sys.exit("refusing to overwrite")
rec = {"cpu": E0.cpu_state(), "sat": [], "runs": []}
for ex in ("exit1", "exit2", "final"):
    while P3.temp() > 47.5: time.sleep(5)
    r = E0.saturate(P3.M / f"mnv3l2_c100_{ex}_qdq_clean.onnx"); r["exit"] = ex; rec["sat"].append(r)
    print("sat", ex, round(r["throughput"]), "inf/s peak", r["peak_temp"], flush=True); time.sleep(30)
sat_final = [r for r in rec["sat"] if r["exit"] == "final"][0]["throughput"]
rate = int(round(0.372 * sat_final, -1)); rec["rate"] = rate; rec["rule"] = "0.372 x final-exit INT8 saturation throughput"
print("rate", rate, flush=True)
for name, fn in (("always-final", lambda T: "final"), ("always-exit2", lambda T: "exit2")):
    while P3.temp() > 46.0: time.sleep(5)
    r = P3.run_policy(name, fn, rate, 49.0, 90); r["start_temp"] = P3.temp(); rec["runs"].append(r)
    print(name, "acc", round(r["real_acc"], 2), "meanT", round(r["mean_temp"], 1), "viol", r["cap_viol_s"], flush=True); time.sleep(15)
json.dump(rec, open(OUT, "w"), indent=1); print("wrote", OUT)
