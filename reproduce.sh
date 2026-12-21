#!/usr/bin/env bash
# Runs the tests and every experiment of the replication from the repository root.
set -e
python -m pytest -m "not market_data" -q
python -m exp.exp1_solver_consistency
python -m exp.exp2_multisegment
python -m exp.exp3_full_insurance
python -m exp.exp4_tail_phase --full
python -m exp.exp5_terminal_layer --full
python -m exp.exp6_bernstein
python -m exp.exp7_expenditure_contraction
python -m exp.exp8_dara_full_insurance
python -m exp.exp9_rank_dependent_duality
python -m exp.exp10_comparative_statics
python -m exp.exp11_prelec_flip --full
