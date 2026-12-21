# The Narrow Regime of Thermal-Aware Anytime Inference

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22163329.svg)](https://doi.org/10.5281/zenodo.22163329)

Data and code for an operating-regime study of thermal-aware anytime (early-exit) inference on a
Raspberry Pi 5 (Arm Cortex-A76).

The common claim is that an inference runtime can shed heat by dropping to a shallower exit. It
can, but only inside a narrow regime, and this repository contains the measurements that bound
it. Negative results are included rather than dropped, because the boundary of the regime is the
result.

**Status, 18 December 2026:** a revised manuscript is under review at the Journal of Signal Processing
Systems (submitted 15 December 2026). IEEE Transactions on Emerging Topics in Computing desk rejected
an earlier version on 18 November 2026. An earlier version is the
TechRxiv preprint doi:10.36227/techrxiv.176186797.71232313/v1.

## Update, December 2026: the October correction went too far

The October correction below says the controller is dominated by a confidence-threshold exit.
That rested on campaign 2 alone: five runs per arm, randomised order, no control of starting
temperature. Recomputed from `data/paper3_entropy_sweep2.json`, the controller's 2.96-point
accuracy deficit there has an exact permutation p of 0.21, and its 0.35 C higher mean
temperature has p = 0.60. Neither difference is resolved, so "dominated" was not supported.

Two later campaigns were built to settle the comparison, and both put the controller ahead of
the entropy threshold of 3.0:

- **Campaign C4, block A** (`data/paper3_campaign4_powered.json`, analysis in
  `data/campaign4_analysis.txt`). Twenty runs per arm in a Williams-balanced order: every arm
  runs in every position, and follows every other arm, five times. The controller was 3.00
  points more accurate (bootstrap 95% CI +1.71 to +4.00) and spent 25.2 fewer seconds over
  the 49 C cap.
- **The December rerun of C4 block A** (`data/71_P3_c4A_fanlog/`), with fan state and CPU clock
  logged at 1 Hz. The controller was 4.16 points more accurate, ahead in all 20 pairs, and
  spent 8.6 fewer seconds over the cap.

What the newer data does not say:

- **The controller is still not the only policy that is accurate and thermally safe.** A static
  second exit (always-exit2) is comparable. In the December rerun it was 0.49 points less
  accurate than the controller, with no seconds over the cap and a mean temperature 1.05 C
  lower. In C4 block B (eight runs per arm) it was 1.98 points more accurate.
- **No C4 or December run started hot.** Every run began between 43.55 and 45.75 C. In
  campaign 3 the five controller runs that started at or above 49 C averaged 27.22%, below
  the threshold policy's 29.09%, although they spent 7.6 s over the cap against its 37.0 s.
- **On the second exit ladder (L2)**, the controller's accuracy was not distinguishable from
  an entropy threshold of 2.0 (-1.22 points, CI -4.82 to +1.80, 12 runs per arm), while it
  spent 43.1 fewer seconds over the cap (`data/ladder2_comparisons_30nov.txt`).

The statement that holds in every campaign: the controller's ranking against a
confidence-threshold exit moved between campaigns, and a static second exit matched it and
ran cooler. The revised manuscript uses the C4 framing.

## Correction, October 2026 (partly superseded, see the December update above)

**The controller result below was wrong, and the corrected version is the opposite.**
*(December 2026: the original claim was wrong, but "the opposite" overstated it. See above.)*
This section is kept at the top rather than folded into the history, because the
original claim was public and people may have read it.

The original campaign ran its policy arms in a fixed order. Re-running the identical
experiment with the arm order randomised moved the controller from 33.49% accuracy to
26.13%, while every other policy reproduced to the hundredth. Only the stateful policy
moved. A third campaign, driving each run to a controlled starting temperature,
explains why.

**What is true:**

- The adaptive controller is **not** the only policy that does both things~~, and it is
  **dominated** by a standard confidence-threshold exit policy of the kind BranchyNet
  introduced. At an entropy threshold of 3.0 that baseline reaches 29.09% accuracy at
  47.42 C against the controller's 26.13% at 47.77 C: more accurate *and* cooler~~.
  **SUPERSEDED, December 2026.** Those campaign 2 means are correct, but neither
  difference is statistically resolved (p = 0.21 and 0.60), and the balanced campaign C4
  and its December rerun put the controller ahead of the same threshold policy.
- **The thermal cap acts as a latch.** The controller held full final-exit accuracy in
  14 of 15 runs that began below the 49 C cap, and in 0 of 5 that began at or above it.
  *(December 2026: this is campaign 3. Starting below the cap is not sufficient on its own.
  In C4 block A every run started below it, and 12 of 20 controller runs reached 33%.)*
- **The accuracy cliff is at the first exit, not the second.** Moving from 100% to 75%
  of requests on the final exit costs 0.23 accuracy points, because the second exit is
  worth 32.75 against the final exit's 33.65. Accuracy only collapses when the
  controller reaches the first exit, worth 19.45, which happens only from a start at or
  above the cap.
- **A single run cannot characterise this controller**, and neither can a campaign with
  a fixed arm order. Across the original run and the two later campaigns the same
  controller, on the same board under the same cap and request rate, measured 23.9%,
  33.49% and 26.13%. *(December 2026: campaign 3, C4 block A and the December rerun
  measured 31.47%, 32.09% and 33.24%.)*

The original claim is left in place below, marked, so the correction can be checked
against what it corrects. Data for all three campaigns is in `data/`, and the harnesses
and analyses are in `code/`.

## What the measurements say

**Under saturating load, exit depth does not control temperature.** Every exit pegs the CPU and
converges to roughly 62 degrees C. The thermal lever exists only at fixed sub-saturation request
rates. A controller that assumes otherwise is steering something it does not have hold of.

**With a non-binding cap (56 C), there is nothing to trade.** The board runs cool, so the
controller converges to the deepest exit and behaves exactly like the static policy it replaced.

**With a binding cap (49 C), the adaptive controller stays thermally safe and beats the safe
fallback on accuracy** (originally measured at 2 s of cap violations against 80 s for
always-final, and 23.9% against 19.5%). ~~That is the regime where anytime inference pays.~~
**SUPERSEDED, see the Correction above.** The original sentence claimed this was the only policy
that does both things. It is not~~: a confidence-threshold exit policy does both better~~, and the
controller's own numbers depend on the order the experiment's arms were run in.
*(December 2026: the struck clause is itself superseded. In the balanced campaigns the
controller beat the confidence-threshold policy; the policy that matches it is a static second
exit. See the December update at the top.)*

**Adaptivity is not free.** The controller's p99/p50 latency ratio is 5.4x, against 1.09 to 1.24x
for every static policy. Its median sits on the shallowest exit (0.1225 ms against exit 1's
0.1210 ms) while its p99 climbs to 0.660 ms, between always-final's median and its p99. A latency
SLO written against the median will be missed by the tail.

**INT8 has its own narrow regime, and it interacts with the first one.** Exported with dynamic
post-training quantization (the rows labelled `int8-QOperator` in `data/paper3_clean_dataset.json`),
the quantized exits are slower than FP32; static QDQ export with calibration recovers a 2.47x
speedup at the final exit, but the benefit only appears from the second exit
onward, so quantizing the shallowest head is actively negative. The consequence matters for the
thermal work: quantization compresses the exit ladder's latency span from 20.6x to 6.9x,
shrinking the very range the controller trades against the cap. Calibration moves accuracy and
not latency (0.5847 to 0.5965 ms across every config, a 2% spread), and more calibration data is
worse, with MinMax-256 beating MinMax-1024 by 0.69 points and MinMax-2048 by 1.08.

Per-exit INT8 ratios are reported in the manuscript rather than restated here, because this
repository ships the calibration sweep and the controller runs, not the per-exit A/B records.

## Layout

```
data/
  onnx_models.tgz               the exported exit heads, FP32 and both INT8 formats
  onnx_models_ladder2.tgz       the second exit ladder (MobileNetV3, CIFAR-100): exit heads and final
                                model, FP32 and QDQ INT8; SHA-256 in onnx_models_ladder2.sha256
  paper3_clean_dataset.json     the evaluation subset, after cleaning
  paper3_controller_results.json  controller runs at both thermal caps
  paper3_qdq_calib.json         calibration sweep, MinMax at 256/1024/2048
  paper3_controller_reps.json   five repetitions of each controller arm
  paper3_cap_sweep.json         the thermal-cap sweep, with its run log
  paper3_band_sweep.json        the band-width sweep, with its run log
  paper3_entropy_calib.json     exact accuracy and exit mix at every entropy threshold
  paper3_entropy_sweep.json     campaign 1, nine arms, fixed order (the flawed one)
  paper3_entropy_sweep2.json    campaign 2, nine arms, randomised order
  paper3_ratchet_sweep.json     campaign 3, starting temperature controlled
code/
  paper3_thermal_probe.py       thermal characterisation under load
  paper3_controller_exp.py      the adaptive controller experiment
  paper3_int8_ab.py             QOperator against QDQ, per exit
  paper3_qdq_calib.py           calibration sweep
  paper3_qdq_reexport.py        re-export in QDQ format
  paper3_clean_dataset.py       dataset cleaning
  paper3_final_accuracy.py      accuracy at each exit
  paper3_preproc_sweep.py       preprocessing sensitivity
  paper3_reps.py                the repetition campaign
  paper3_cap_sweep.py           the thermal-cap sweep
  paper3_band_sweep.py          the band-width sweep
  fill_reps.py, fill_capsweep.py, fill_bandsweep.py
                                regenerate the manuscript's macro files
  paper3_entropy_calib.py       logits for all exits, exact threshold curves
  paper3_entropy_sweep.py       campaign 1 and the entropy-cascade policy
  paper3_entropy_sweep2.py      campaign 2, randomised and position-balanced order
  paper3_ratchet_sweep.py       campaign 3, starting temperature driven to targets
  paper3_entropy_analyze.py     the campaign 2 dominance analysis (superseded by C4)
  paper3_ratchet_analyze.py     the two-slope test, written before the data existed
  gen_fig_p3.py, gen_fig_p3b.py, gen_fig_p3c.py
                                figures
paper/
  numbers_reps.tex, numbers_capsweep.tex, numbers_bandsweep.tex
                                generated, committed as generated
```

## Records added in December 2026

These support the revised manuscript (campaign C4, the second exit ladder L2, the saturation and 56 C cap records E0 and
E0b, the L2 pilot, and the December rerun of C4 block A).

```
plans/
  SPEC_campaign4.md             the C4 plan, written before the campaign
data/
  paper3_campaign4_powered.json, paper3_campaign4.log, campaign4_analysis.txt
                                C4 (Williams-balanced comparison)
  paper3_e0_records.json, paper3_e0.log
                                E0 (saturation, 45 s windows, and the non-binding 56 C cap)
  paper3_e0b_settled.json, paper3_e0b.log
                                E0b (saturation with 300 s windows, so peaks settle)
  paper3_l2_pilot.json, paper3_l2_pilot.log
                                L2 pilot
  paper3_ladder2_campaign.json, paper3_ladder2_campaign.log, ladder2_campaign_analysis.txt,
  ladder2_comparisons_30nov.txt
                                L2 campaign
  ladder2_results.json, requant_results.json, entropy_table.json, paper3_entropy_summary.json
                                second-ladder accuracy, requantization and threshold matching
  71_P3_c4A_fanlog/             December rerun of C4 block A with fan state and CPU clock
                                logged at 1 Hz (README.txt, harness, per-run records,
                                sidecar_1hz.csv, summaries)
code/
  paper3_campaign4_powered.py, analyze_campaign4.py, paper3_e0_records.py,
  paper3_e0b_settled.py, paper3_l2_pilot.py, paper3_ladder2_campaign.py, train_ladder2.py,
  make_l2_modules.py, requant.py, entropy_table.py, fill_reps_pop.py,
  gen_fig_p3b_rev.py, gen_fig_p3c_rev.py
analysis/
  p3_new_numbers.py, p3_revision_numbers.py, p3_l2_compare.py, p3_dec_rerun_numbers.py
                                macro and table generators for the revised manuscript
paper/
  numbers_new.tex, numbers_rev.tex, numbers_dec.tex
                                generated, committed as generated
```

The scripts in `analysis/` and `code/fill_reps_pop.py` write their `numbers_*.tex` file to the
repository's top level rather than to `paper/`; compare that output with the committed copy in
`paper/`. `paper/numbers_reps.tex` now comes from `fill_reps_pop.py` (population standard
deviation), not `fill_reps.py`.

## Reproducing

Python 3.11 or newer, standard library only, plus `matplotlib` for the figures.

```bash
python code/fill_reps.py        # controller repetitions
python code/fill_capsweep.py    # the thermal-cap sweep
python code/fill_bandsweep.py   # the band-width sweep
python code/gen_fig_p3b.py      # figure
```

The three `paper/numbers_*.tex` files these write are the ones the manuscript includes, and they
are committed here as generated. Running the commands above and then `git diff` is therefore the
check: it comes back empty.

The band sweep is the one worth reading closely, because it is a negative result that the paper
keeps rather than drops. Within-configuration spread is 0.74 of the across-configuration spread,
so the band width is not separable from run-to-run variation on this board.

## Hardware and provenance

All measurements are from one Raspberry Pi 5 (Arm Cortex-A76, 2 GB), running ONNX Runtime on the
CPU execution provider. Temperatures come from the board's own thermal zone. Energy is not
measured here; the PMIC work lives in the sibling energy repositories.

Because every number comes from a single board, treat absolute temperatures as specific to this
unit and its cooling, and the orderings and ratios as the transferable part.

## Citation

See `CITATION.cff`, or cite the concept DOI
[10.5281/zenodo.22163329](https://doi.org/10.5281/zenodo.22163329), which always resolves to the latest version.

## License

MIT, see `LICENSE`.
