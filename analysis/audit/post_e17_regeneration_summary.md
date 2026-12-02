# Post-E17 regeneration (runbook D-046), Nov 17, 2026

Evaluation only. Inputs: E17 synthetic rerun with collision-free seeds (D-041, all 10 studies, Nov 16), and
Powershap from the E18 shap 0.45.1 rerun everywhere (the E8 shap 0.51 files are in
`results_full/_superseded_powershap_shap051/`). Chain: `results_audit/regen_after_e17.sh`, log
`results_audit/regen_2026-11-16.log`; every step exit 0 except the number gate (FAIL, expected: v11 still
prints pre-rerun values).

## Number gate on manuscript v11 (`analysis/numbers/out_v11_post_e17/`)

2,458 traced, 769 exempt, 0 NO_FILE, **300 MISMATCH**, 2 NO_SOURCE, 0 untraced, 0 stale. Every mismatch is a
v11 number to update from the regenerated files; `number_gate.csv` gives the expected value for each.
By section: Tables 135; synthetic Section 6.4/6.5 and S7-S9 about 110; S10 effect sizes 21; 6.1 7; 6.3 8;
figure captions 7; Abstract, Introduction, 7.1, 7.3 and Conclusion 6. The 2 NO_SOURCE are the Powershap
"allbp -.008" table cells (that loss no longer exists under shap 0.45.1).

## Headline claims

| Claim | After regeneration |
|---|---|
| CS-SVF never significantly worse (Holm, both families) | Holds (0 cells) |
| Better than Powershap in 5 of 6 cells | Holds (same 5 cells; LR balanced accuracy n.s.) |
| Better than Shap-select in 6 of 6 cells (13 datasets) | Holds on all test rows; **4 of 6 on unique rows** (duplicate-row analysis, rule R2 fails) |
| Smallest-class own-feature recovery, contrast vs raw, q = .05 | .505 vs **.283** (v11: .274) |
| Nonlinear pre-registered rule (C-036) | Same outcome: variance features pass, interaction and linear fail |
| Powershap median retained fraction | **.28** (v11: .26) |
| Powershap Bayesian P(CS-SVF better), balanced accuracy | **.744 to .845** (v11: .864 to .942); macro-F1 ≥ .975 (v11: ≥ .994) |
| Smallest-class FDP at q = .05, 200 noise features (7.3) | .176 (v11: .178) |

## Duplicate-row sensitivity (E23, `analysis/audit/duplicate_sensitivity_summary.md`)

R1 holds (0 of 216 cells worse on unique rows). R2 holds for Powershap (5 of 6) but **fails for Shap-select
(4 of 6 on unique rows)**: XGBoost macro-F1 (Holm p .023 -> .062) and XGBoost balanced accuracy (.044 -> .083)
lose significance; mean differences stay positive (+.129, +.101). R3: 3 of 216 cells change significance
(the two above, and RF balanced accuracy vs MI, which becomes significant, .052 -> .040). By the reading rule
written before the run, the Shap-select statement is narrowed to what the unique-row analysis supports.
