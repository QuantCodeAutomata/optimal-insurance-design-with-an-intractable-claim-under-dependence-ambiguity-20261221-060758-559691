# Guide for coding agents

Implements the numerics of Fan and Xu, "Optimal Insurance Design with an Intractable Claim under Dependence Ambiguity" (arXiv:2612.28862v2): a convex discretisation of the robust insurance-design problem and eleven experiments (examples 3.1, 4.1-4.3, 5.1, D.1-D.3, Section 7, Appendix C and D.4).

## Layout
- `src/`: flat modules. `model.py` (Economy), `solver.py` (projected Newton on the log-sum-exp program, complementary-slackness residual), `distortions.py`, `closed_forms.py`, `obstacle.py` (double-obstacle BVP), `quadrature.py`, `bernstein.py`, `consistency.py`, `evaluate.py`, `rdu.py`, `reporting.py`, `config.py` (all parameters; `*_PAPER` and `*_RUN` pairs where a run is reduced).
- `data/generate_synthetic.py`: economies of the examples (no market data, no downloads).
- `exp/exp<N>_*.py`: one script per experiment, run as `python -m exp.<name>` from the repository root.
- `tests/`: pytest; `results/`: aggregate CSV/JSON metrics and static PNG figures, plus `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest -m "not market_data"` (no test needs market data)
- Everything: `bash reproduce.sh` (about 4 minutes). Experiments 4, 5 and 11 take `--full` for the paper configuration; `reproduce.sh` already passes it.

## Conventions
- Parameters only in `src/config.py`, each with meaning, unit and source.
- Data only through `data/`; no time series are written to the repository, only aggregate tables and static figures.
- API keys are not needed. If market data were added, keys belong in an uncommitted `.env`.
- Experiment commands overwrite the files in `results/`; after a rerun, check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.
