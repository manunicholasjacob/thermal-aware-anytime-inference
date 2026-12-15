# P3 experiment specs (NOT RUN; run sequentially later)

## E1. Campaign 4: powered, carry-over-balanced rerun of the central comparison

- Script: `paper3_campaign4_powered.py` (this folder). Copy it into the released
  `code/` directory on the Pi next to `paper3_controller_exp.py` and
  `paper3_entropy_sweep.py`.
- Machine: Raspberry Pi 5 (2 GB), the same board as campaigns 1 to 3, same cooling,
  clock pinned at 2.4 GHz (record `scaling_governor`, `scaling_cur_freq` for all four
  cores before starting; the harness does not set it).
- Command: `nohup python3 paper3_campaign4_powered.py > campaign4.log 2>&1 &`
  Board idle, nothing else running (Pi rule: one heavy job at a time).
- Duration: 80 runs x (90 s run + 15 s pause + gate wait up to 240 s). Expect 3 to 8 h,
  plus up to 10 h in the ambient pre-gate if the room is warm. Start in the evening.
- Output: `~/paper3_campaign4_powered.json` (new file; script refuses to overwrite).
- What it answers: whether the controller vs entropy tau=3.0 accuracy difference is
  real under randomised, balanced order. Campaign 2 (n=5) gives -2.96 pt with
  permutation p 0.21; campaign 3 (n=20, controlled start) gives +2.38 pt. With the
  controller's sd of about 4.3 pt and entropy's sd of 0, 20 repetitions resolve a
  3-point difference at roughly 80% power. It will NOT resolve a 0.35 C temperature
  difference (that needs about 80 repetitions per arm); report a CI for temperature.
- Analysis plan (write down before running): primary endpoint accuracy difference
  ctrl minus entropy-3.00, exact permutation test and bootstrap CI; secondary,
  cap-violation seconds and mean temperature with CIs; stratify by start temperature
  below/at-or-above 49 C. Use the analysis functions in
  `../analysis/p3_stats_reanalysis.py`.

## E2. Generalizability (the TETC AE's second reason). Spec only, no script yet

Pick at least one; each is a separate, sequential job.

- E2a. Second model ladder on the same Pi: an early-exit network with a credible
  CIFAR-100 or ImageNet-subset accuracy (the current final exit is 33.65% top-1, which a
  reviewer will read as an undertrained model). Training would need a GPU; do NOT use
  the laptop GPU while other measurements run. Then rerun E1 with the new ladder.
  Answers: does the latch and the order dependence survive a different service-time
  ladder and a realistic accuracy gap between exits.
- E2b. Second platform: the Galaxy M21 Android rig (check the process table first,
  per the M21 rule) or another ARM SBC, with the same three-arm comparison at a cap
  that binds on that device. Answers: is the latch a property of the reactive
  controller or of the Pi 5's thermal time constant.
- E2c. Ambient or cooling change on the Pi (fan on vs passive, if a fan is available).
  Answers: TSUSC R1/R2 asked for ambient and active-cooling conditions.

Each of E2a to E2c is one to two days of machine time including setup.

## E0. Put the saturation table and the 56 C cap result on the record (added 22 Nov, revision lane)

- Script: `paper3_e0_records.py` (this folder). Copy next to `paper3_controller_exp.py` on the Pi.
- Why: Table "sat" (62.2 C, 37,000 / 11,000 / 1,600 inf/s) and the non-binding 56 C cap result
  (controller = always-final, 33.7%, 0 s) have no record in the released `data/`. The released
  probe prints to stdout only and loads the FP32 exits, while every other thermal result uses the
  static INT8 (QDQ) exits. The revised Table "sat" caption now says "FP32 exits per the released
  probe script"; Manu must confirm that, or E0 replaces the numbers.
- Machine: Raspberry Pi 5, idle, one heavy job, nohup. Run BEFORE E1 (short).
- Command: `nohup python3 paper3_e0_records.py > e0.log 2>&1 &`
- Duration: about 25 min. Output: `~/paper3_e0_records.json` (refuses to overwrite).
- Answers: whether the saturation peak and throughputs hold for the INT8 ladder actually used by
  the controller, and puts the 56 C cap result in the release.

## Order to run (one at a time)
1. E0 (25 min). 2. E1 (one night). 3. E2c if a fan is available (half a day). 4. E2a/E2b later.
