#!/usr/bin/env python3
"""Paper 3, E0b: the saturation part of E0 with 300 s windows, so peaks are settled.
Added 22 Nov 2026 after E0 (45 s windows) reached 57.9-58.4 C, not the earlier 62.2 C.
Identical to paper3_e0_records.saturate() except the window. Output ~/paper3_e0b_settled.json."""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper3_e0_records as E0
E0.SAT_SECS = 300
OUT = Path.home() / "paper3_e0b_settled.json"
if OUT.exists():
    sys.exit("refusing to overwrite %s" % OUT)
rec = dict(cpu=E0.cpu_state(), started=time.strftime("%Y-%m-%d %H:%M:%S"), window_s=300, saturation=[])
for prec in ("qdq_clean", "fp32"):
    for ex in ("exit1", "exit2", "final"):
        while E0.P3.temp() > 47.5:
            time.sleep(5)
        r = E0.saturate(E0.M / ("mnv3_c100_%s_%s.onnx" % (ex, prec)))
        r.update(exit=ex, precision=prec)
        rec["saturation"].append(r)
        print("sat300 %-9s %-5s start %.1f peak %.1f thr %.0f/s" % (prec, ex, r["start_temp"], r["peak_temp"], r["throughput"]), flush=True)
        json.dump(rec, open(OUT, "w"), indent=1)
rec["cpu_after"] = E0.cpu_state(); json.dump(rec, open(OUT, "w"), indent=1); print("wrote", OUT, flush=True)
