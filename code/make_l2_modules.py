#!/usr/bin/env python3
"""Run on the Pi in ~: build ladder-2 copies of the released P3 harness without touching the originals."""
from pathlib import Path
H = Path.home()
s = (H / "paper3_controller_exp.py").read_text()
reps = [
    ('M=Path.home()/"tier1-experiments/models"', 'M=Path.home()/"ladder2/models"'),
    ('f"mnv3_c100_{ex}_qdq_clean.onnx"', 'f"mnv3l2_c100_{ex}_qdq_clean.onnx"'),
]
for a, b in reps:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
lines = s.split("\n")
for i, ln in enumerate(lines):
    if ln.startswith("ACC="):
        lines[i] = 'ACC={"exit1":29.17,"exit2":57.70,"final":64.81}   # ladder 2: INT8 per-channel, 99.99th pct calibration (laptop, full test set)'
    if ln.startswith("SVC="):
        lines[i] = ('import os as _os\nSVC=(json.load(open(Path.home()/"paper3_l2_pilot.json"))["svc"] '
                    'if _os.path.exists(Path.home()/"paper3_l2_pilot.json") else {"exit1":0.0,"exit2":0.0,"final":0.0})  # ladder 2: pilot median ms')
(H / "paper3_controller_exp_l2.py").write_text("\n".join(lines))
e = (H / "paper3_entropy_sweep.py").read_text()
a = "import paper3_controller_exp as P3"
assert e.count(a) == 1
e = e.replace(a, "import paper3_controller_exp_l2 as P3").replace("paper3_entropy_sweep.json", "paper3_entropy_sweep_l2_UNUSED.json")
(H / "paper3_entropy_sweep_l2.py").write_text(e)
print("built paper3_controller_exp_l2.py and paper3_entropy_sweep_l2.py")
