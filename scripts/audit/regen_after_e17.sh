#!/usr/bin/env bash
# Runbook D-046 regeneration after E17 (Nov 16, 2026). Log: results_audit/regen_2026-11-16.log
cd <repo>
export PYTHONIOENCODING=utf-8
export PATH="<conda>/envs/cs-svf/Library/bin:$PATH"
PY="<conda>/envs/cs-svf/python.exe -W ignore"
L=results_audit/regen_2026-11-16.log
run() { echo "=== begin $* $(date +%FT%T)" >> $L; $PY "$@" >> $L 2>&1; rc=$?; echo "=== end rc=$rc $* $(date +%FT%T)" >> $L; return $rc; }
echo "=== chain start $(date +%FT%T)" >> $L
[ "$SKIP_ARCHIVE" = 1 ] || run analysis/audit/archive_predictions.py . --selectors powershap || exit 1
run analysis/final_v2/final_analysis_v2.py . analysis_final_v2 || exit 1
run analysis/section6/section6_numbers.py . analysis_final_v2 || exit 1
run analysis/numbers/raw_counts.py . || exit 1
run analysis/final_v2/effect_sizes.py . analysis_final_v2 || exit 1
run analysis/audit/signflip_diagnostic.py . || exit 1
run analysis/audit/nonlinear_false_selections.py . || exit 1
run analysis/audit/duplicate_sensitivity.py . || exit 1
run figures/make_figures.py || exit 1
mkdir -p analysis/numbers/out_v11_post_e17
run analysis/numbers/number_gate.py . ../../paper-drafts/CS-SVF-manuscript-assembled-2026-11-13-v11.md analysis/numbers/out_v11_post_e17
echo "=== chain done $(date +%FT%T)" >> $L
