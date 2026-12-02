# Manuscript number gate (audit item 2, Nov 6, 2026)

One check over every number printed in the manuscript. Evaluation only: it reads tracked files and runs nothing.
Each number gets a status (TRACED, EXEMPT, NO_FILE, MISMATCH, NO_SOURCE, UNTRACED) and, when traced, the file and
row it comes from. The gate passes only with zero MISMATCH, NO_SOURCE and UNTRACED numbers and zero STALE claims.
NO_FILE numbers are stated results with no tracked file; they are listed and each needs a decision.

| File | Role |
|---|---|
| `number_gate.py` | Tokenizer, exemption rules, report. Docstring has the rerun order. |
| `claims.py` | Prose claims: anchor text, printed value, source spec. Follows the submitted manuscript (v15). |
| `tables.py` | Cell-by-cell rules for Tables 1, 2, 5-11 and the Supplement S5 exclusion table. |
| `resolve.py` | Source specs (`csv:`, `AGG(csv:)`, `s6:`, `md:`, `code:`, `py:`) and the comparison at printed precision. |
| `raw_counts.py` | Writes tracked summaries of git-ignored results: `raw_counts.csv`, `shap_select_status.csv`, `shap_select_errors.csv`, `superseded_ctg_macro_f1.csv`, `pilot_rules.csv` (all in `analysis_final_v2/`). |
| `out_v15/` | Gate output for the submitted manuscript (v15, Dec 2, 2026: v14 plus the Section 5.8 release links): PASS, same counts as v14. |
| `out_v14/` | Gate output for manuscript v14 (Nov 24, 2026): PASS, 2,970 numbers traced, 870 exempt, no MISMATCH, NO_FILE, NO_SOURCE, UNTRACED or STALE. Earlier gate runs on draft versions are not included. |

Other sources added for the gate: `analysis/audit/signflip_diagnostic.py` and `.csv` (Supplement S8 diagnostic, rebuilt Nov 7) and `analysis/audit/lock/powershap-0.1.0.1-requires.txt` (PyPI metadata).

Rerun after any rerun that changes stored outputs:

```
& $py analysis/final_v2/final_analysis_v2.py . analysis_final_v2
& $py analysis/section6/section6_numbers.py .        # also writes analysis_final_v2/section6_values.csv
& $py analysis/numbers/raw_counts.py .
& $py analysis/final_v2/effect_sizes.py . analysis_final_v2
& $py analysis/numbers/number_gate.py . <manuscript.md> analysis/numbers/out_<version>
```

Every MISMATCH is then either a manuscript number to update or a claim whose source moved. When the text changes,
a claim whose anchor is gone shows as STALE: update its anchor in `claims.py`.

`figures/number_check.csv` (Nov 5) is superseded by this gate.
