# Original 2RC 100-cycle study: independent completion review

Reviewed 2026-11-03, after the original worker and its automatic assessor finished.
The experiment's code, coefficients, archives, original assessment and thresholds
were not modified or rerun. This note is saved in the separate DFN workspace.

## Verdict

**100 actual protocol cycles were executed and archived. The strict automatic
numerical assessment did not pass.** Independent review traced its failure to a
very small BMS SOC observer re-estimation at duplicate zero-time boundaries, not
missing physical time or a battery-state reset. Original fail flags remain.

The study is useful for synthetic long-running integration, observation, restart
and conditional aging-trend investigation. It is not a validated real-EV RUL
training dataset or an independent RPT truth dataset.

## Completion and exposure

Study directory:
`ev_battery_simulator/outputs/validation_100_cycles_20261102_resumed`

Latest worker/report completion: 2026-11-03 18:30:17 KST. There are 101 archived
segments: preparation 0 plus experiment cycles 1..100, physical IDs 2..101. All
100 actual study segments are archive-finalized, ordered and contiguous in time.

| Completed study cycles only | Independently summed value |
| --- | ---: |
| EFC | 79.72601243721 |
| Virtual time | 62.95520695697 days |
| Distance | 24,696.62308996 km |
| Discharge | 12,437.25794020 Ah |
| Charge | 12,436.81893661 Ah |
| Discharge energy counter increase | 4,922.331510 kWh |
| Charge energy counter increase | 5,056.523104 kWh |
| Public observation rows | 1,004,718 |
| Full-cell V/I/T rows, from archive metadata | 217,019,088 |

Preparation consumes 24,600 s and 0.00107897541 EFC, with 497 observation rows;
it is excluded from these 100-cycle values. Manifest study EFC 79.72709141262
includes preparation. Inherited pre-study usage 0.70317868865 EFC is separate.
100 protocol repetitions therefore do not equal 100 EFC or 100 independent cells.

## Strict numerical failure and independent diagnosis

The latest original assessment has `hundred_cycles_archived=true`, but
`hundred_cycle_claim_verified=false`, `numerical_consistency_pass=false` and
`observation_integration.usable=false`. The only numerical issue code is
`public_boundary_discontinuity`: 100 boundaries have SOC differences of
0.00000346658..0.00000356514 percentage points versus a fixed original
0.000001-percentage-point tolerance. All boundary time gaps are zero.

At the last boundary the prior SOC is 79.806818806677%, and the next initial
observation is 79.806822369363%. Repeating the observer's rest-window linear
regression with the duplicate dt=0 voltage exactly reproduces the difference
0.000003562686 percentage points. `evsim/soh.py` appends the zero-time sample and
re-anchors OCV SOC before checking whether an anchor has already been emitted.
This diagnosis used only stored observations and code inspection; no physical
simulation or changed threshold was used.

The original flag is retained. Future preprocessing must handle duplicate
zero-time observations explicitly; this review does not rewrite the archived
observations or certify a repaired pipeline.

## Conservation and source checks

The assessment's recorded maxima are KCL 2.77822e-12 A, pack-voltage-sum error
0 V and Ah-counter discrepancy <=1.22824e-10 Ah, with no NaN/time reversal.

Independent raw full-cell sampling checked the first five times in study cycles
1 and 100: 10 times, 2,160 cell rows. Every time has 216 cells, 108 groups and two
parallel cells per group. Measured maximum group-current discrepancy is
1.76215e-12 A; group mean-voltage discrepancy is 0 V; summed pack voltage differs
by <=1.14e-13 V. Bus resistance in this experiment is 0 ohm. This is a sample
verification, not a second pass through all 217 million rows.

Study cycles 1/25/50/75/100 public OBD CSVs were read to the end: 10,235 / 10,096 /
10,035 / 9,988 / 9,985 rows, each 152 columns, matching archive metadata. Public
current times interval_s reproduces summary Ah values. Reported long-gap
warnings correspond to the explicit 300-second rest intervals: 36 after discharge
and 36 after charge. The series is adaptive, not uniform 1 Hz.

## SOH and feature readiness

| Study cycle | End BMS SOH % | Cumulative qualified capacity updates |
| --- | ---: | ---: |
| 1 | 99.5801376824 | 2 |
| 25 | 98.892729 | 50 |
| 50 | 98.547606 | 100 |
| 75 | 98.290078 | 150 |
| 100 | 98.0766007605 | 200 |

Initial 100% is an unqualified prior, not measured healthy capacity. Final SOH is
`valid_hold`, last updated 4,500 seconds before the final time, not a fresh RPT.
It has no independent real-SOH accuracy validation. The internal final capacity
parameter 98.1410314889% and resistance multiplier 1.0346657869 are separate
Kokam-transferred synthetic diagnostics, not predictor inputs or measured truth.

All five public samples have T/Qd summary readiness, conditional Qdlin/Tdlin and
blocked dQ/dV. No actual 15-feature model tensor or team prediction was generated.
Cell-versus-pack meaning, voltage window, interpolation, feature order and the
existing preprocessor's training scaler still need agreement and validation.

## Research limits and storage

One origin, fixed repeated pattern, noise OFF, diagnostic three-hour rests,
transferred Kokam aging law and source-test extrapolation flags remain. No EOL
was observed, no RUL truth label exists and the team models were not connected.
Splitting this same pack's cycles into independent train/test batteries would
leak identity and history.

After final assessment/report creation the original folder contains 1,690 files,
8,775,206,428 bytes (8.17255 GiB). Preparation-inclusive metadata sums to
1,005,215 OBD rows and 217,126,440 V/I/T rows. Pure simulation-call wall time is
90,984.3675 s (25.27 h), excluding pauses, compression, export and assessment.

Original evidence files: `assessment.json`, `report.html`, `trends.png`,
`worker_status.json`, `progress.json`, `manifest.json`, `team_data/cycle_summary.csv`,
the five `analysis_samples` and source `segments` archives. Independent review
preserves all of them as generated.
