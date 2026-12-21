#!/bin/bash
# Run the full analysis from the shipped tables, in order, logging each step.
# Usage (from this folder):  bash run_all.sh
cd "$(dirname "$0")"
L=audit/runlogs; mkdir -p $L
step () { n=$1; shift; echo "=== $n"; "$@" > $L/$n.txt 2>&1 || { echo "FAILED: $n (see $L/$n.txt)"; exit 1; }; }
step 01_build_panel   python src/build_panel.py
step 02_panel_audit   python audit/step4_panel_audit.py
step 03_step6a        python src/step6a_regression.py
step 04_step6b        python src/step6b_classifier.py
step 05_step6b_val2   python src/step6b_validation2.py
step 06_pre_step8     python audit/pre_step8_review.py
step 07_step7         python src/step7_run.py
step 08_step8         python src/step8_decision.py
step 09_step9         python src/step9_holdout.py
step 10_oct_build     python audit/recheck/oct_build.py
step 11_oct_score     python audit/recheck/oct_score.py
step 12_a1            python audit/recheck/a1_data_layer.py
step 13_a2            python audit/recheck/a2_onset_contamination.py
step 14_a3            python audit/recheck/a3_regression.py
step 15_a4            python audit/recheck/a4_more.py
step 16_a5            python audit/recheck/a5_classifier.py
step 17_fig_step5     python src/step5_figures.py
step 18_fig_step6     python src/step6_figures.py
step 19_fig_step7     python src/step7_figures.py
step 20_fig_step8     python src/step8_figures.py
step 21_fig_step9     python src/step9_figures.py
step 22_fig_core      python src/figures_core.py
echo "All steps complete."
