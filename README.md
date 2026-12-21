# Optimal Insurance Design with an Intractable Claim under Dependence Ambiguity

Replication of the numerical machinery and examples of

> Jiacheng Fan and Zuo Quan Xu, "Optimal Insurance Design with an Intractable Claim under Dependence Ambiguity", arXiv:2612.28862v2 [q-fin.MF], December 2026.

The paper studies a buyer who chooses a no-sabotage indemnity, pays a distortion premium and maximises worst-case expected utility over a Huber-contamination ball of couplings. One anti-comonotonic mixture is uniformly least favourable, which reduces the problem to a quantile problem over retentions K. This repository solves that problem by the endogenous convex discretisation of Appendix C (cellwise slopes, midpoint premium, log-sum-exp objective, projected Newton) and reproduces the paper's examples. All inputs are model primitives specified in the paper; no market data are used.

## Layout

- `src/` model, solver and analysis modules (`config.py` holds every parameter).
- `data/generate_synthetic.py` builds the economies of the paper's examples.
- `exp/` one script per experiment; `tests/` pytest suite; `results/` aggregate tables, metrics and static figures plus `RESULTS.md`.

## Usage

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"      # tests
bash reproduce.sh                           # tests and all experiments (about 4 minutes)
python -m exp.exp4_tail_phase --full        # paper configuration of a single experiment
```

| Experiment | Command | Paper reference |
|---|---|---|
| 1 solver and consistency | `python -m exp.exp1_solver_consistency` | Appendix C, Prop. C.1 |
| 2 inverse-S Wang distortion | `python -m exp.exp2_multisegment` | Example 3.1, Fig. 2 |
| 3 full-insurance threshold | `python -m exp.exp3_full_insurance` | Example 4.1, Fig. 3 |
| 4 tail phase transition | `python -m exp.exp4_tail_phase --full` | Example 4.2, Fig. 4 |
| 5 terminal layer, epsilon^{7/4} | `python -m exp.exp5_terminal_layer --full` | Example 4.3, Fig. 5 |
| 6 Bernstein reference density | `python -m exp.exp6_bernstein` | Example 5.1, Fig. 6 |
| 7 constant coinsurance | `python -m exp.exp7_expenditure_contraction` | Example D.1, Fig. 7 |
| 8 DARA full insurance | `python -m exp.exp8_dara_full_insurance` | Example D.2, Fig. 8 |
| 9 rank-dependent duality | `python -m exp.exp9_rank_dependent_duality` | Section 7 |
| 10 comparative statics | `python -m exp.exp10_comparative_statics` | Appendix D.4, Fig. 10 |
| 11 Prelec tail flip | `python -m exp.exp11_prelec_flip --full` | Example D.3, Fig. 9 |

Outputs go to `results/`; findings, deviations and verdicts are in `results/RESULTS.md`.
