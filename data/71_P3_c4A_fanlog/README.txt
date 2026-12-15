71_P3_c4A_fanlog (round 2, written 4 Dec 2026 before any data). P3 (DAEM/JSPS, upload Sat 5 Dec).
Reviewer point: methods F1 / domain M1 and domain item 10: rerun C4 block A with fan state and CPU clock at 1 Hz.
Design: arms adaptive-ctrl, entropy-3.00, always-final, always-exit2; 20 reps in Williams blocks (seed 20261204);
C4 settings otherwise (90 s, 1400 req/s, 49.0 C cap, gates). Governor ondemand (as the same-week E0/E0b/L2-pilot
records). Sidecar logs temp, pwm-fan cooling state, fan rpm/pwm, cpu0 clock, firmware arm clock, throttle flags at 1 Hz.
Expected about 2.8 h (C4 ran 112 runs in 3.85 h). MAX_MIN 330. DONE only if at least 40 runs finished.
Analysis fixed now (analyse_71.py, laptop side):
 1. Carry-over: always-final and entropy-3.00 seconds over the cap after a predecessor whose max_temp >= 50 C vs < 50 C
    (C4: 0.2 vs 44.1 s for always-final). Same split by "fan ran during the predecessor".
 2. Fan: fraction of each run's seconds with fan_state > 0; fan state at run start; temperatures at which the state
    rises and falls (the hysteresis, from the sidecar).
 3. Arm contrasts with bootstrap 95% CI: controller minus entropy and controller minus exit2 on accuracy, mean temp,
    seconds over the cap.
 4. Clock: share of seconds below 2.4 GHz per arm (frequency as a mediator under ondemand).
Not claimed: anything about the C1 to C4 cooling hardware; this run documents today's cooling only.
