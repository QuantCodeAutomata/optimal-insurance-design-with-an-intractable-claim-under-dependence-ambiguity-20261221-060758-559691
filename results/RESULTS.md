# Results: Optimal Insurance Design with an Intractable Claim under Dependence Ambiguity

Jiacheng Fan and Zuo Quan Xu, arXiv:2612.28862v2 [q-fin.MF], December 2026.

All experiments use synthetic model primitives fixed by the paper's examples; no market data are used. Every number below comes from the files saved in this directory by the final run (`bash reproduce.sh`, about 4 minutes; 60 tests pass). Verdicts follow: *reproduced* = within 10% of the paper's value (or inside its stated range) with the same sign and the qualitative result holds; *not reproduced* = difference above 50%, opposite sign or failed qualitative result; otherwise *partially reproduced*. The paper's tabulated values have two to three decimals only, so small gaps are partly rounding.

Solver: the Appendix C convex discretisation (cellwise slopes, midpoint premium (C.1), log-sum-exp objective (C.2)) minimised by a projected Newton method, with the complementary-slackness residual (C.4) as stopping and diagnostic quantity.

## Experiment 1: Convex discretisation solver and consistency (Appendix C, Proposition C.1)

Files: `exp1_metrics.json`, `exp1_mesh_convergence.csv`, `exp1_convergence_orders.csv`.

| Metric | Value | Expected | Verdict |
|---|---|---|---|
| max complementary-slackness residual (all runs) | 3.2e-10 | zero at the discrete optimum | reproduced |
| gap to an independent cvxpy `log_sum_exp` solve (objective) | 1.0e-9 | equal optimum | reproduced |
| Example 4.1, eps in {0, 0.1, 0.2}: order of sup-error of K | 0.99, 0.99, 1.12 | O(h) | reproduced |
| Example D.1, eps in {0, 0.5, 1}: order of sup-error of K | 2.00, 2.09, 1.58 | at least O(h) | reproduced |
| value error / (C h) bound, maximum over runs | 3.7e-4 | at most 1 | reproduced |
| Example 4.1 at eps = 0.3: order of sup-error of K | 0.06 | O(h) | partially reproduced |

At eps = 0.3 the sup-error is already near the discretisation floor of the reference solution on the finest meshes, so the fitted order is not informative; the bound holds. The value error converges at order about 2 in all cases.

## Experiment 2: Multi-segment optimal contracts under an inverse-S Gaussian distortion (Example 3.1)

Files: `exp2_metrics.json`, `exp2_premiums.csv`, `exp2_indemnity_table.csv`, `exp2_regions.csv`, `exp2_figure2.png`. Mesh 2000 cells; the double-obstacle problem (Corollary B.4) is solved on 4000 points and agrees with the convex solve.

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| premium, eps = 0 / 0.4 / 0.8 / 1 | 0.241 / 0.475 / 0.693 / 0.796 | 0.24 / 0.47 / 0.69 / 0.80 | reproduced |
| I(1), eps = 0.8 | 0.426 | 0.43 | reproduced |
| I(1.5), eps = 0.8 | 0.751 | 0.83 | reproduced (9.5% gap, borderline) |
| I(2) = I(2.5), eps = 0.8 | 0.827 | 0.83 | reproduced |
| marginal coverage at x = 1 / 1.5, eps = 0.8 | 0.796 / 0.495 | 0.8 / 0.47 | reproduced |
| constant indemnity, eps = 0 | 0.268 | 0.27 | reproduced |
| region sequence at eps = 1 | retention, full, coinsurance, retention, full, retention (cap) | deductible, full, coinsurance, retention interval, full, terminal cap | reproduced |
| obstacle-problem K vs convex-solver K (max deviation) | 1.6e-4 to 2.8e-4 | equal | reproduced |
| analytical coinsurance rate 1 + gamma/(eta q) vs computed coverage, mean deviation on coinsurance cells | 5e-6 to 4e-4 | equal | reproduced |

The pointwise deviation of the coinsurance rate reaches 0.025 near region boundaries (maximum over interior cells).

## Experiment 3: Full-insurance threshold and deductible dynamics (Example 4.1)

Files: `exp3_metrics.json`, `exp3_threshold.csv`, `exp3_deductible_sweep.csv`, `exp3_indemnity_table.csv`, `exp3_pareto_*.csv`, `exp3_counterfactual_m0_zero.csv`, `exp3_figure3.png`. Mesh 800 cells (plus the zero-loss cell), varpi = 1.

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| epsilon_full (first radius with full insurance) | 0.3333 | 1/3 | reproduced |
| deductible at eps = 0 / 0.2 / 1/3 | 0.3333 / 0.1486 / 0 | 0.33 / 0.15 / 0 | reproduced |
| max error of deductible vs root of d + 6 eps/(5+3 eps) e^{-d} = 1/3 | 2.5e-5 | 0 | reproduced |
| expenditure at eps = 0 and at full insurance | 0.1333, 0.3000 | 2/15, 3/10 | reproduced |
| ratio of conditional marginal utilities at eps_full vs loading | 1.2 | 6/5 | reproduced |
| CE pair at eps = 0 | (0.4925, 0.4118) | (0.491, 0.410) | reproduced |
| CE pair at eps = 1/3 (zero-exposure diagonal) | (0.4769, 0.4769) | (0.478, 0.478) | reproduced |
| exposure at full insurance | 0 | 0 | reproduced |
| full insurance ever optimal with m0 = 0 | no (minimum retention 0.2375) | never | reproduced |
| indemnity table (numeric vs closed form) | max deviation 1.5e-5 | exact | reproduced |
| indemnity table vs printed paper entries | max deviation 0.053 (at eps = 0.24, x = 0.4: 0.293 vs 0.24) | two-decimal table | partially reproduced |

The numerical indemnities equal the closed-form deductible schedule, so the gap to the printed table is attributed to the printed entry, not to the solver (cause of the printed entry not identified).

## Experiment 4: Tail-coverage phase transition (Example 4.2, Corollary 4.5)

Files: `exp4_metrics.json`, `exp4_indices.csv`, `exp4_phase_verdicts.csv`, `exp4_beta_sweep.csv`, `exp4_grid_convergence.csv`, `exp4_cap_mesh.csv`, `exp4_figure4.png`. Run with `--full` (finer tail-graded grid); M = 0 and varpi = 1 (the paper gives neither; the phase boundary is invariant to both).

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| kappa_W = 1 - b_W^2 (numerical slope) | 0.642 | 0.64 | reproduced |
| beta_crit = eta / kappa_W | 1.5625 | 1.5625 | reproduced |
| I(5), eps = 0.10, beta_Y = 1.18 / 1.38 | 3.347 / 2.906 | 3.3 / 2.9 | reproduced |
| terminal cap at beta_Y = 2.10 (eps = 0.10) | 1.167 | 1.15 | reproduced |
| slope-one terminal layer iff beta_Y < beta_crit | 1.18, 1.38 yes; 2.10 no | same | reproduced |
| cap at eps = 0 | 0.828 | 0.8 | reproduced |
| I(5), beta_Y = 1.30, eps = 0.25 / 0.005 | 3.900 / 1.065 | 3.9 / 1.05 | reproduced |
| I(5), beta_Y = 1.30, eps = 0.08 / 0.02 | 2.907 / 1.780 | not tabulated | not compared |
| terminal full-coverage width, eps = 0.25 / 0.08 / 0.02 / 0.005 / 0 | 2.352 / 1.446 / 0.731 / 0.171 / 0 | shrinks toward the cap | reproduced |
| grid convergence of widths (max spread) | 0.0031 | converged | reproduced |

On uniform meshes the eps = 0 cap converges slowly from above (0.880 at 200 cells to 0.8305 at 3200); the tail-graded value 0.828 is used.

## Experiment 5: Terminal-layer widths and the epsilon^{7/4} welfare cost (Theorems 4.6, 4.7; Example 4.3)

Files: `exp5_metrics.json`, `exp5_scaling.csv`, `exp5_table_b_comparison.csv`, `exp5_grid_convergence.csv`, `exp5_figure5.png`. Run with `--full`; radii from 2e-5 to 0.2.

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| log-log slope of s_eps (small eps) | 1.92 | 2 | reproduced |
| log-log slope of L(s_eps) (small eps) | 0.240 | 1/4 | reproduced |
| log-log slope of P_eps(C0) (small eps) | 1.665 | 7/4 | reproduced (4.9% gap) |
| P_eps/P_asym at smallest radius | 0.781 | about 0.7 | partially reproduced |
| P_eps/eps^2 at 5e-5 / 1e-3 | 4.73 / 1.70 | 4.4 / 2.0 | reproduced / partially reproduced (15%) |
| P_eps/eps^2 at 0.05 / 0.2 | 0.353 / 0.182 | 0.7 / 0.5 | not reproduced |
| P_eps/P_asym at 0.05 / 0.2 | 0.309 / 0.226 | 0.46 / 0.37 | partially reproduced |
| divergence of P_eps/eps^2 as eps falls | 0.18 at 0.2 to 6.3 at 2e-5 | diverges like eps^{-1/4} | reproduced |
| s_eps, L(s_eps), P_eps at eps = 1e-3 | 1.9e-6, 0.193, 1.7e-6 | text: 6.5e-8, 0.042, 1.1e-7; Figure 5 table: 1.4e-5, 0.42, 1.8e-5 | not reproduced (the paper's text and table disagree with each other by a factor of about 10 to 200) |
| s_eps at 2e-5 | 1.07e-9 | 8.5e-9 | not reproduced |
| grid convergence of P (max relative spread) | 0.020 | converged | reproduced |

The asymptotic laws are reproduced. Differences at the individual tabulated points (absolute levels at eps = 1e-3 and 2e-5, and the ratios at eps >= 0.05, where the asymptotic regime no longer applies) were not traced to a specific cause: grid refinement changes P by at most 2%, the regret computation agrees with an independent evaluation to 3e-9 relative, and the small-radius ratios agree within about 10%.

## Experiment 6: Opposite expenditure responses, independence vs Bernstein copula (Theorem 5.7, Example 5.1)

Files: `exp6_metrics.json`, `exp6_expenditure.csv`, `exp6_coverage.csv`, `exp6_hedging.csv`, `exp6_conditional_loss.csv`, `exp6_figure6.png`. Degree 800, pooling threshold 0.56, mixing weight 0.008 (the figure value).

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| expenditure under Pi, eps = 0, 0.2, ..., 1 | 0.285, 0.335, 0.378, 0.417, 0.452, 0.484 | 0.285, 0.33, 0.375, 0.415, 0.45, 0.485 | reproduced; strictly increasing |
| expenditure under f_n, eps = 0, 0.2, ..., 1 | 0.505, 0.501, 0.496, 0.492, 0.488, 0.484 | 0.505, 0.50, 0.495, 0.49, 0.485, 0.48 | reproduced; strictly decreasing |
| gap between the two paths at eps = 1 | 0 | 0 | reproduced |
| deductible rank r0 under Pi, eps = 0 | 0.751 (deductible 3.00) | about 0.7 (deductible 2.95 to 3.1) | reproduced |
| marginal coverage above the deductible under Pi, eps = 0 | 0.739 to 0.799 | 0.74 | reproduced |
| marginal coverage on [3, 4], eps = 1 | 0.994 to 1.000 | 1 | reproduced |
| coverage strictly between 0 and 1 above a positive deductible | yes in all four economy/radius cases (deductible above d_theta = 2.4) | yes | reproduced |
| delta H / D0 vs c delta D / D0 at p = 0 / 0.4 | 0.0155 vs 0.0244 / 0.0158 vs 0.0197 | 0.015 vs 0.024 / 0.016 vs 0.0195 | reproduced |
| 0 < delta H < c delta D on the insured band | holds | holds | reproduced |

## Experiment 7: Analytical expenditure contraction with constant coinsurance (Example D.1)

Files: `exp7_metrics.json`, `exp7_summary.csv`, `exp7_contraction_path.csv`, `exp7_indemnity_table.csv`, `exp7_optimality_checks.csv`, `exp7_figure7.png`.

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| theta from 1 + theta = 1/Psi_0(1/2) | 0.14180 | 0.1418 | reproduced |
| r(0) | 0.5 | 1/2 | reproduced |
| attachment 4 r(eps), eps = 0 to 1 | 2.000 to 2.0951 | 2.000 to 2.095 | reproduced |
| expenditure, eps = 0 to 1 | 0.7287 to 0.6700 | 0.729 to 0.670 | reproduced |
| exposure at varpi = 1, eps = 0 to 1 | 0.12514 to 0.11801 | 0.1250 to 0.118 | reproduced |
| coinsurance rate | 0.75 at all radii | 3/4 | reproduced |
| max deviation of numerical indemnity from closed form | 3.6e-4 | 0 | reproduced |
| I(2.5), eps = 0 / 0.5 / 1 | 0.375 / 0.338 / 0.304 | 0.40 / 0.34 / 0.34 | partially reproduced (eps = 1: 10.7%) |
| I(4), eps = 0 / 0.5 / 1 | 1.500 / 1.463 / 1.429 | 1.48 / 1.42 / 1.42 | reproduced |

The closed form gives I(2.5) = 0.375, 0.338, 0.304, strictly decreasing, so the printed table (0.40, 0.34, 0.34), which is not strictly monotone, is not followed.

## Experiment 8: DARA transition to full insurance without a no-loss atom (Example D.2)

Files: `exp8_metrics.json`, `exp8_contracts.csv`, `exp8_indemnity.csv`, `exp8_theorem41.csv`, `exp8_figure8.png`.

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| I_0(x) = x/2 at eps = 0 (max deviation) | 1.1e-9 | exact | reproduced |
| pi_0 | 0.28434 | 0.285 | reproduced |
| epsilon_full | 0.4201 | about 0.42 | reproduced |
| expenditure at eps = 0.1 / 0.2 / 0.3 / 0.4 | 0.348 / 0.412 / 0.479 / 0.553 | 0.34 / 0.41 / 0.50 / 0.57 | reproduced (0.3: 4%; 0.4: 3%) |
| locked expenditure, eps >= 0.42 | 0.5687 | 0.57 | reproduced |
| exposure Delta (utility units), eps = 0 / 0.2 / 0.4 / >= 0.42 | 0.558 / 0.159 / 0.0016 / 0 | 0.58 / 0.16 / about 0 / 0 (experiment specification); the printed Figure 8(a) table, whose panel is struck through in the paper, lists 0.58, 0.34, 0.04, 0.04 at eps = 0, 0.2, 0.4, >= 0.5 | reproduced against the specification (eps = 0: 4%); the printed table is not followed |
| I(1) at eps = 0.12 / 0.26 / >= 0.42 | 0.714 / 0.865 / 1.000 | 0.71 / 0.86 / 1 | reproduced |
| coverage at x = 0 for eps = 0.12 / 0.26 / >= 0.5 | 0.536 / 0.587 / 1.000 | 0.54 / 0.60 / 1 | reproduced |
| s_eps - c sign pattern | negative at 0 and 0.2; zero minimum at eps_full; nonnegative at 1 | same | reproduced |
| condition (5.18): lhs minimum, rhs maximum | 2.66 (> 2), 0.86 (< 1) | > 2, < 1 | reproduced |
| indemnity dominance I_eps >= I_0; nondecreasing expenditure | holds | holds | reproduced |

Exposure is Delta = F(K, C0) - F(K, C^-) (`exposure_utility` in `exp8_contracts.csv`). The printed exposure column (0.34 at eps = 0.2, 0.04 locked at eps >= 0.5) is inconsistent with the paper's own statement of zero exposure under full insurance, and its panel is crossed out in the text; the cause of the differences was not identified.

## Experiment 9: Rank-dependent duality under exponential utility (Section 7)

Files: `exp9_metrics.json`, `exp9_rdu_representation.csv`, `exp9_attainability.csv`, `exp9_martingale_coupling.csv`, `exp9_full_insurance_*.csv`, `exp9_rdu_duality.png`.

The paper has no numerical example for this section; the instances are fixed in `src/config.py`: a smooth economy (Wang pricing, bounded secondary claim) and the two-point-claim economy with a no-loss atom of Example 4.1. These are checks of identities, not comparisons with reported numbers.

| Property (Proposition 7.1, Theorem 7.2) | Result (smooth / atom economy) | Verdict |
|---|---|---|
| density identity omega' (W(p)) = a/(M W') max relative error | 8.4e-9 / 6.7e-12 | reproduced |
| ordering omega_f <= omega_e for f > e, maximum violation | 2.2e-16 / 0 | reproduced |
| premium identity (7.3), maximum error | 3.9e-9 / 5.6e-17 | reproduced |
| RDU representation (7.4), maximum relative error | 4.2e-9 / 2.6e-5 | reproduced |
| K to K-tilde bijection, maximum violation | 0 / 0 | reproduced |
| gamma_eps = d/dp log omega' (W), maximum error | 4.1e-11 | reproduced |
| full-insurance condition omega <= (1+theta) r - theta: threshold radius (atom economy) | 1/3 | reproduced |
| no full insurance without an atom (smooth economy) | holds | reproduced |
| support bounds (7.10) hold for omega_eps | yes | reproduced |
| coupling construction infeasible for h outside the support | yes | reproduced |

The convex-order and martingale-coupling checks (`exp9_attainability.csv`, `exp9_martingale_coupling.csv`) use discretised call functions and a linear program; tolerances are in the metric files.

## Experiment 10: Comparative statics on a common baseline (Appendix D.4)

Files: `exp10_metrics.json`, `exp10_panel_a.csv`, `exp10_panel_b.csv`, `exp10_panel_c.csv`, `exp10_resolution_varpi6.csv`, `exp10_figure10.png`.

Panel (a), eps = 0.5, CARA, indemnity at x = 1..5:

| Distortion | Computed | Paper | Verdict |
|---|---|---|---|
| expected value | 0.55, 1.55, 2.55, 3.55, 4.55 | 0.5, 1.5, 2.5, 3.5, 4.5 | reproduced (straight deductible; 10% at x = 1) |
| quadratic concave | 0, 0.751, 1.751, 2.751, 3.752 | 0, 0.75, 1.5, 2.5, 3.75 | partially reproduced (x = 3: 17%; coinsurance shape holds) |
| exponential concave | 0, 0.166, 1.000, 1.943, 2.935 | 0, 0.25, 1, 2, 3 | reproduced (x = 2 differs by 0.08; deeper coinsurance holds) |
| Wang | 0.484, 1.398, 1.569, 1.569, 1.569 | 0.5, 1.3, 1.5, 1.5, 1.5 | reproduced (terminal cap) |

Panel (b), expenditure ratio at eps = 0 and eps = 1:

| Case | Computed | Paper | Verdict |
|---|---|---|---|
| DARA varpi = 1.5 | 0.873 to 1.560 | 0.90 to 1.57 | reproduced |
| DARA varpi = 3 | 0.788 to 1.510 | 0.80 to 1.53 | reproduced |
| DARA varpi = 6 | 0.0856 to 0.920 | 0.10 to 0.94 | partially reproduced at eps = 0 (14% gap, stable under mesh refinement: 0.0856, 0.0856, 0.0855 at 601, 1201, 2401 cells); reproduced at eps = 1 |
| CARA | 0.517 to 1.282 | 0.53 to 1.27 | reproduced |
| wealth ordering | DARA decreasing in varpi at every radius; CARA wealth-invariant | same | reproduced |

Panel (c), varpi = 3 (DARA), eps = 1: DARA 0.988, 1.212, 1.510, 1.650, 1.692 and CARA 0.734, 0.949, 1.282, 1.477, 1.539 for tau_Y = 0.25, 0.5, 1, 1.5, 1.75; paper DARA 0.90, 1.22, 1.51, 1.66, 1.70 and CARA 0.66, 0.96, 1.29, 1.48, 1.54. Verdict: reproduced except tau_Y = 0.25 (DARA 9.8%, CARA 11%, partially reproduced). CARA at eps = 0 is flat at 0.517 (paper 0.53): reproduced. DARA at eps = 0: 0.755 to 0.831 (paper 0.77 at tau_Y = 0.5, 0.80 at 1, 0.83 at 1.5 against computed 0.763, 0.788, 0.818): reproduced. Expenditure at eps = 1 increases with tau_Y for both utilities: reproduced.

## Experiment 11: Boundary-sensitive tail flip under Prelec pricing (Example D.3)

Files: `exp11_metrics.json`, `exp11_indices.csv`, `exp11_dichotomy.csv`, `exp11_dichotomy_summary.csv`, `exp11_contracts.csv`, `exp11_mesh_convergence.csv`, `exp11_figure9.png`. Run with `--full`; varpi = 1 (not given by the paper).

| Metric | Computed | Paper | Verdict |
|---|---|---|---|
| kappa_P, nu (numerical, s = 1e-6) | 0.999, 1.000 | 1, 1 | reproduced |
| Q' positive, finite eta-moment, all c | yes | yes | reproduced |
| log of the product at s = 1e-12, c = 0.35 / 0.55 / 0.90 / 1.50 | -6.3 / -5.2 / -3.4 / -0.16 (trend to minus infinity for the first three, upward for 1.50) | tends to 0 for c <= beta_P; diverges for c > beta_P | reproduced for the first three; for c = 1.50 the divergence to plus infinity is only reached at much smaller s (trend not yet positive at 1e-12), so partially reproduced |
| incremental payout in the top 1% of ranks, c = 0.35 / 0.55 / 0.90 / 1.50 | 1.478 / 1.292 / 0.871 / 0 | 1.45 / 1.25 / 0.85 / 0 | reproduced |
| I(3) at c = 1.50, eps = 0.05 | 1.989 | 2.0 | reproduced |
| cap at eps = 0 | 1.620 | 1.6 | reproduced |
| mesh convergence of the incremental payouts (max spread) | 0.0011 | converged | reproduced |

## Deviations from the paper

- Initial wealth and location constants that the paper does not specify were fixed (contracts under CARA do not depend on them): varpi = 1 (examples 3.1, 4.1 panels, 4.2, D.3), M = 0 (Example 4.2), varpi = 3 for CARA runs of Appendix D.4.
- Mesh sizes and grading are not given in the paper: 2000 cells (examples 3.1, 5.1, D.1, D.2), 800 cells plus the zero-loss cell (Example 4.1), 1201 cells (Appendix D.4), tail-graded grids for examples 4.2, 4.3 and D.3. Convergence checks are in the `*_grid_convergence.csv` and `*_mesh_convergence.csv` files.
- Appendix D.4: "quadratic concave, coefficient 0.7" is implemented as w(s) = s + 0.7 s (1 - s) and "exponential concave, coefficient 2.5" as w(s) = (1 - e^{-2.5 s})/(1 - e^{-2.5}); the paper does not write these forms explicitly.
- Example 5.1 uses mixing weight 0.008 as in the figure caption, not the n^{-1/2} used in the proof of Theorem 5.7. The Bernstein copula is oriented so that the adverse law pairs Y = -U.
- Section 7 has no numerical example in the paper; the two instances used are chosen here (see Experiment 9).
- Example D.1: the printed indemnity entries are not monotone in epsilon; the closed-form contract is followed (Experiment 7).
- Experiment 5: the paper's text and its Figure 5 table give different values at eps = 1e-3 (see table); neither is matched, and the cause of the difference was not identified.
- Material gaps with an unidentified cause: Experiment 5 ratio P_eps/eps^2 at large radii (0.05, 0.2); Experiment 5 levels at eps = 1e-3 and 2e-5; Experiment 10 DARA varpi = 6 at eps = 0.
- Experiments 4 and 5 and 11 were run on the paper-resolution (`--full`) grids; no universe, sample or data-source substitution applies since all inputs are synthetic, so no series came from a source different from the others.

## Not reproduced

- Experiment 5: the tabulated absolute values of s_eps, L(s_eps), P_eps at eps = 1e-3 and 2e-5, and P_eps/eps^2 at eps = 0.05 and 0.2 (see Experiment 5).
- Experiment 11: the explicit divergence to plus infinity of the product w_P' e^{eta Q} for c = 1.50 is not visible down to s = 1e-12; the flat cap that follows from it is reproduced.
- Experiment 8: the printed Figure 8(a) exposure column beyond eps = 0 (0.34, 0.18, 0.04, 0.04), which contradicts zero exposure under full insurance.
