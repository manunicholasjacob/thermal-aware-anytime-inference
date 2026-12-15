#!/usr/bin/env python3
"""Paper 3, E0: put two reported results on the record. NOT RUN.

The revised manuscript reports two results that have no record in the released
data/ directory:
  (a) Table 'sat': saturating load, all exits reach 62.2 C, throughput
      37,000 / 11,000 / 1,600 inf/s. The released probe (code/paper3_thermal_probe.py)
      prints to stdout only and loads the FP32 exits, while every other thermal
      result uses the static INT8 (QDQ) exits.
  (b) The non-binding 56 C cap: controller converges to always-final, 33.7%, zero
      violations.
This script re-measures both and writes JSON so the paper's footnote ("the release
regenerates the numbers reported here") is true. It changes no claim by itself.

Run on the Pi 5, idle board, one heavy job at a time, under nohup, from the
released code/ directory (it imports paper3_controller_exp):
    nohup python3 paper3_e0_records.py > e0.log 2>&1 &
Duration: about 25 min (6 saturation runs x 45 s + cool-downs, 4 policies x 90 s
+ gates). Output: ~/paper3_e0_records.json (refuses to overwrite).
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper3_controller_exp as P3  # noqa: E402

OUT = Path.home() / "paper3_e0_records.json"
M = Path.home() / "tier1-experiments/models"
SAT_SECS, NTHREADS = 45, 4
CAP_SLACK, RATE, DUR = 56.0, 1400, 90


def cpu_state():
    st = {}
    for c in range(4):
        base = "/sys/devices/system/cpu/cpu%d/cpufreq/" % c
        for f in ("scaling_governor", "scaling_cur_freq"):
            try:
                st["cpu%d_%s" % (c, f)] = open(base + f).read().strip()
            except OSError:
                st["cpu%d_%s" % (c, f)] = None
    return st


def saturate(model_path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_path), sess_options=so,
                                providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    x = P3.img(0)
    stop = threading.Event()
    counts = [0] * NTHREADS

    def worker(w):
        while not stop.is_set():
            sess.run(None, {iname: x})
            counts[w] += 1
    ts = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(NTHREADS)]
    t_start = P3.temp()
    t0 = time.time()
    temps = []
    for t in ts:
        t.start()
    while time.time() - t0 < SAT_SECS:
        time.sleep(1.0)
        temps.append(P3.temp())
    stop.set()
    time.sleep(0.5)
    return dict(model=model_path.name, start_temp=t_start, peak_temp=max(temps),
                end_temp=temps[-1], temps=temps,
                throughput=sum(counts) / (time.time() - t0))


def main():
    if OUT.exists():
        sys.exit("refusing to overwrite %s" % OUT)
    rec = dict(cpu=cpu_state(), started=time.strftime("%Y-%m-%d %H:%M:%S"), saturation=[],
               slack_cap=[])
    for prec in ("fp32", "qdq_clean"):
        for ex in ("exit1", "exit2", "final"):
            while P3.temp() > 50.5:
                time.sleep(2)
            r = saturate(M / ("mnv3_c100_%s_%s.onnx" % (ex, prec)))
            r.update(exit=ex, precision=prec)
            rec["saturation"].append(r)
            print("sat %-9s %-5s start %.1f peak %.1f thr %.0f/s"
                  % (prec, ex, r["start_temp"], r["peak_temp"], r["throughput"]), flush=True)
            json.dump(rec, open(OUT, "w"), indent=1)
            time.sleep(60)
    policies = [("always-exit1", lambda T: "exit1"), ("always-exit2", lambda T: "exit2"),
                ("always-final", lambda T: "final"), ("adaptive-ctrl", P3.make_controller(CAP_SLACK))]
    for name, fn in policies:
        while P3.temp() > 50.5:
            time.sleep(2)
        t_start = P3.temp()
        r = P3.run_policy(name, fn, RATE, CAP_SLACK, DUR)
        r.update(cap=CAP_SLACK, start_temp=t_start)
        rec["slack_cap"].append(r)
        print("cap56 %-14s acc %.2f viol %ds meanT %.1f" % (name, r["real_acc"], r["cap_viol_s"],
                                                           r["mean_temp"]), flush=True)
        json.dump(rec, open(OUT, "w"), indent=1)
        time.sleep(15)
    rec["cpu_after"] = cpu_state()
    json.dump(rec, open(OUT, "w"), indent=1)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
