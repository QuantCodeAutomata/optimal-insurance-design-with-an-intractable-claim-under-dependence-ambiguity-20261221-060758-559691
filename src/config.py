"""All experiment parameters. Each variable: meaning, unit, source (paper section/example).

Paper: Fan and Xu, "Optimal Insurance Design with an Intractable Claim under Dependence Ambiguity".
Where an executed value is smaller than the paper value, both are given as *_PAPER and *_RUN.
"""
import numpy as np

# ------------------------------------------------------------------ common solver settings
SOLVER_TOL = 1e-11  # complementary-slackness residual (C.4) tolerance for the Newton solver; not specified in the paper
SOLVER_MAX_ITER = 200  # maximum projected-Newton iterations; not specified in the paper
SEED = 20261221  # seed of the random number generator (used only in sampling checks); not specified in the paper

# ------------------------------------------------------------------ exp_1: solver and consistency (Appendix C, Example 4.1, Example D.1)
EXP1_MESHES = [25, 50, 100, 200, 400, 800]  # numbers of cells n of the uniform meshes used for the O(h) test; not specified in the paper
EXP1_EPS = [0.0, 0.1, 0.2, 0.3]  # ambiguity radii of the Example 4.1 benchmark (< 1/3); Example 4.1
EXP1_REFERENCE_MESH = 6400  # cells of the fine discretisation used as numerical truth for convergence rates; not specified in the paper
EXP1_FINE_REFINE = 8  # subcells per cell for the quadrature of the continuous objective F(K, C*_eps); not specified in the paper

# ------------------------------------------------------------------ exp_2: Example 3.1
EX31_ETA = 1.0  # CARA coefficient eta of u(w) = -exp(-w); Example 3.1
EX31_X_BAR = 2.6  # upper end of X ~ Unif[0, 2.6] (money); Example 3.1
EX31_THETA = 0.062  # safety loading; Example 3.1
EX31_A_W, EX31_B_W = 0.65, 0.60  # Wang-transform parameters (a_W, b_W); Example 3.1
EX31_B_Y, EX31_P_STAR, EX31_K_S = 18.2, 0.88, 120.0  # secondary-claim parameters (b_Y, p_*, k_s); Example 3.1
EX31_VARPI = 1.0  # initial wealth; not specified in the paper (CARA: contract is wealth-invariant)
EX31_EPS = [0.0, 0.4, 0.8, 1.0]  # ambiguity radii; Example 3.1 / Figure 2
EX31_N_CELLS = 2000  # cells of the discretisation (paper gives no mesh); at least 2000 as a resolution choice
EX31_OBSTACLE_N = 4000  # grid points for the double-obstacle boundary-value problem; not specified in the paper
EX31_OBSTACLE_DELTA = (1e-2, 1e-10)  # (start, end) width of the sigmoid regularisation in the continuation of the double-obstacle solver; numerical choice
EX31_X_TABLE = [0.5, 1.0, 1.5, 2.0, 2.5, 2.6]  # loss grid of the indemnity table; Example 3.1 / Figure 2
EX31_PAPER_PREMIUM = [0.24, 0.47, 0.69, 0.80]  # reported premiums at eps = 0, 0.4, 0.8, 1.0; Figure 2
EX31_PAPER_EPS08 = {"I(1)": 0.43, "I(1.5)": 0.83, "I(2)": 0.83, "I(2.5)": 0.83, "cov(1)": 0.80, "cov(1.5)": 0.47}  # reported values at eps = 0.8 (the I(1.5) entry is read from a figure table); Figure 2
EX31_COV_TOL = 1e-3  # marginal coverage within this distance of 0 or 1 counts as retention / full coverage when locating regions; numerical choice
EX31_MIN_SEG_CELLS = 3  # region segments shorter than this many cells are absorbed into the preceding segment (transition cells); numerical choice
EX31_EDGE_MARGIN_CELLS = 10  # cells next to a region change excluded from the coinsurance-rate deviation (boundary smearing); numerical choice

# ------------------------------------------------------------------ exp_3: Example 4.1
EX41_THETA = 0.2  # loading, 1 + theta = 6/5; Example 4.1
EX41_VARPI = 1.0  # initial wealth of the certainty-equivalent panel; Example 4.1 (Figure 3d)
EX41_N_CELLS = 800  # cells on [1/2, 1] of the convex discretisation (paper requires >= 400 in this replication's check); not specified in the paper
EX41_EPS_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 1.0 / 3.0, 0.5, 1.0]  # radii of the sweep; Example 4.1
EX41_D_GRID = 41  # number of deductibles of the Pareto-frontier panel; not specified in the paper
EX41_EPS_COUNTERFACTUAL = [0.0, 0.2, 0.5, 1.0]  # radii of the m0 = 0 counterfactual solve; chosen for this replication (Example 4.1 discussion)
EX41_PAPER_D = {0.0: 0.33, 0.2: 0.15, 1.0 / 3.0: 0.0}  # reported deductibles d_eps at eps = 0, 0.2, 1/3; Example 4.1 / Figure 3
EX41_PAPER_FRONTIER = [(0.477, 0.478), (0.480, 0.476), (0.485, 0.460), (0.490, 0.438), (0.492, 0.412), (0.493, 0.412)]  # reported Pareto-frontier points (CE_C0, CE_C^-) read from the Figure 3(d) table; Example 4.1
EX41_PAPER_INDEMNITY = {0.0: [0.0, 0.0, 0.08, 0.26, 0.46, 0.66], 0.12: [0.0, 0.0, 0.16, 0.38, 0.58, 0.76], 0.24: [0.0, 0.08, 0.24, 0.50, 0.70, 0.88]}  # reported I_eps(x) at x = 0, .2, .4, .6, .8, 1 (Figure 3(c) table)
EX41_X_TABLE = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]  # loss grid of the indemnity comparison; Example 4.1 / Figure 3(c)
EX41_FULL_TOL = 5e-3  # numerical retention below which a solution counts as full insurance (O(1/n) bias at the threshold eps = 1/3); numerical choice
EX41_PARETO_D_MAX = 1.0  # largest deductible of the frontier panel (d = 1 is no insurance); Example 4.1

# ------------------------------------------------------------------ exp_4: Example 4.2
EX42_ETA = 1.0  # CARA coefficient; Example 4.2
EX42_THETA = 0.25  # loading; Example 4.2
EX42_A_W, EX42_B_W = 0.15, 0.60  # Wang parameters; Example 4.2
EX42_X_BAR = 5.0  # Q_X(p) = X_BAR [1 - (1-p)^{1/4}]; Example 4.2
EX42_M = 0.0  # location constant of Q_v(s) = M + log(s)/beta_Y; not specified in the paper (CARA-invariant)
EX42_VARPI = 1.0  # initial wealth; not specified in the paper (CARA-invariant)
EX42_BETAS = [1.18, 1.38, 2.10]  # secondary tail rates beta_Y of Figure 4(a); Example 4.2
EX42_EPS_PHASE = 0.10  # ambiguity radius of Figure 4(a); Example 4.2
EX42_BETA_SWEEP = 1.30  # beta_Y of Figure 4(b); Example 4.2
EX42_EPS_SWEEP = [0.25, 0.08, 0.02, 0.005, 0.0]  # radii of Figure 4(b); Example 4.2
EX42_N_UNIFORM = 1000  # bulk cells (uniform in p); resolution choice
EX42_N_TAIL = 3000  # geometric tail cells s in [S_MIN, S_TAIL]; resolution choice
EX42_S_TAIL = 1e-3  # start of the geometric tail grid (tail probability); resolution choice
EX42_S_MIN = 1e-12  # end of the geometric tail grid (tail probability); resolution choice
EX42_FULL_FACTOR = 2  # grid refinement factor of the --full run (cells multiplied); resolution choice
EX42_TERMINAL_TOL = 1e-3  # retention slope below which a cell counts as full marginal coverage (I' = 1); numerical choice
EX42_X_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]  # coarse loss grid of the indemnity table (money); Figure 4
EX42_BETA_CRIT_SWEEP = [1.20, 1.35, 1.45, 1.52, 1.60, 1.70, 1.85, 2.10]  # beta_Y values of the phase-boundary sweep (eps = EX42_EPS_PHASE); Corollary 4.5
EX42_GRID_VARIANTS = [(250, 750, 1e-12), (1000, 3000, 1e-12), (2000, 6000, 1e-12), (1000, 3000, 1e-16)]  # (n_uniform, n_tail, s_min) of the grid-convergence study; resolution choice
EX42_GRID_EPS = [0.25, 0.02, 0.005]  # radii of the grid-convergence study (beta_Y = EX42_BETA_SWEEP); resolution choice
EX42_CAP_MESHES = [200, 400, 800, 1600, 3200]  # uniform meshes (cells) of the eps = 0 cap discretisation-bias study; resolution choice
EX42_INDEX_S_LIMIT = (1e-150, 1e-250)  # tail probabilities of the local-slope estimate of kappa_W; numerical choice
EX42_PAPER_I5_PHASE = {"1.18": 3.3, "1.38": 2.9}  # reported I(5) of Figure 4(a) (money); Example 4.2
EX42_PAPER_CAP_PHASE = {"2.1": 1.15}  # reported flat cap I(x>=3) for beta_Y = 2.10 (money); Example 4.2
EX42_PAPER_I5_SWEEP = {"0.25": 3.9, "0.005": 1.05}  # reported I(5) of Figure 4(b) for beta_Y = 1.30 (money); Example 4.2
EX42_PAPER_CAP_EPS0 = 0.8  # reported cap I(x), x>=2, at eps = 0 (money; Figure 4(a) quotes 0.85); Example 4.2

# ------------------------------------------------------------------ exp_5: Example 4.3 / Theorems 4.6, 4.7
EX43_ETAS = [1.0, 2.0]  # exponential-mixture rates of u(w) = -e^{-w} - e^{-2w}/2; Example 4.3
EX43_BS = [1.0, 1.0]  # mixture weights b_l of u(w) = -sum_l (b_l/eta_l) e^{-eta_l w} (b = (1,1) gives u = -e^{-w} - e^{-2w}/2, u' = e^{-w} + e^{-2w}); Example 4.3
EX43_GAMMA = 1.0 / 8.0  # primary tail exponent: Q_X(p) = 1 - (1-p)^{GAMMA}; Example 4.3
EX43_SEC_SCALE = 3.0 / 8.0  # Q_v(s) = SEC_SCALE log s; Example 4.3
EX43_BETA = 0.75  # power distortion w(s) = s^BETA; Example 4.3
EX43_VARPI = 1.5  # initial wealth; Example 4.3
EX43_THETA = 0.20  # loading; Example 4.3
EX43_EPS_PAPER = [2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1, 2e-1]  # radii: 2e-5 (text of Example 4.3) and the radii of the Figure 5 tables; Example 4.3
EX43_EPS_RUN = EX43_EPS_PAPER  # radii executed
EX43_N_UNIFORM = 400  # bulk cells; resolution choice
EX43_N_TAIL = 1400  # geometric tail cells; resolution choice
EX43_S_TAIL = 1e-2  # start of geometric tail grid; resolution choice
EX43_S_MIN = 1e-16  # smallest geometric tail probability; resolution choice
EX43_FULL_FACTOR = 2  # grid refinement factor of the --full run (cells multiplied); resolution choice
EX43_TERMINAL_TOL = 1e-3  # retention slope below which a cell counts as full marginal coverage (I' = 1); numerical choice
EX43_GRID_VARIANTS = [(200, 700), (400, 1400), (800, 2800)]  # (n_uniform, n_tail) of the grid-convergence study; resolution choice
EX43_GRID_EPS = [2e-5, 1e-3, 5e-2]  # radii of the grid-convergence study; resolution choice
EX43_FIT_EPS_MAX = 1e-3  # largest radius entering the small-eps log-log slope fits (asymptotic regime); numerical choice
EX43_SNAP_TOL = 1e-4  # slopes within this distance of 0 or 1 are snapped to the bound before evaluating regrets (removes log-barrier slack); numerical choice
EX43_NOISE_EPS = 2e-5  # radius of the solver-noise check of the regret (smallest radius); numerical choice
EX43_PAPER_EPS1E3 = {"L": 0.042, "P": 1.1e-7, "s_eps": 6.5e-8}  # values reported at eps = 1e-3 in the text of Example 4.3 (Figure 5); Example 4.3
EX43_PAPER_S_EPS_2E5 = 8.5e-9  # s_eps reported at eps = 2e-5 in the text of Example 4.3; Example 4.3
EX43_PAPER_TABLE_EPS1E3 = {"L": 0.42, "P": 1.8e-5, "s_eps": 1.4e-5}  # values of the Figure 5 data table of the paper at eps = 1e-3 (internally inconsistent with L = s^{1/8}); Example 4.3
EX43_PAPER_TABLE_B = {5e-5: (0.73, 4.4), 1e-4: (0.71, 3.8), 2e-4: (0.68, 3.2), 5e-4: (0.65, 2.6), 1e-3: (0.62, 2.0), 2e-3: (0.58, 1.6), 5e-3: (0.55, 1.2), 1e-2: (0.52, 0.9), 2e-2: (0.49, 0.8), 5e-2: (0.46, 0.7), 1e-1: (0.43, 0.6), 2e-1: (0.37, 0.5)}  # Figure 5(b) table: eps -> (P/P_asym, P/eps^2); Example 4.3
EX43_PAPER_P_RATIO = 0.7  # reported limit-range of P_eps / P_asym; Example 4.3
EX43_PAPER_SLOPES = {"s_eps": 2.0, "L": 0.25, "P": 1.75}  # theoretical log-log slopes vs eps (r_* = 7/4); Theorems 4.6, 4.7

# ------------------------------------------------------------------ exp_6: Example 5.1 / Theorem 5.7
EX51_ETAS = [1.0, 2.0]  # rates of u(w) = -e^{-w} - e^{-2w}/2; Example 5.1
EX51_BS = [1.0, 1.0]  # weights b_l of u(w) = -sum_l (b_l/eta_l) e^{-eta_l w}, i.e. u = -e^{-w} - e^{-2w}/2; Example 5.1
EX51_X_BAR = 4.0  # X = 4U; Example 5.1
EX51_DIST_K = 2.0  # w(s) = (1 - e^{-K s})/(1 - e^{-K}); Example 5.1
EX51_VARPI = 1.0  # initial wealth; Example 5.1
EX51_EPS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]  # ambiguity radii; Example 5.1 / Figure 6
EX51_BERN_N = 800  # Bernstein-copula degree; Example 5.1
EX51_BERN_D = 0.56  # pooling threshold; Example 5.1
EX51_BERN_MIX = 0.008  # uniform mixing weight; Figure 6 caption
EX51_N_CELLS = 2000  # cells of the discretisation; resolution choice
EX51_P_THETA = 0.6  # p_theta = 3/5 (loading-implied threshold); Example 5.1

# ------------------------------------------------------------------ exp_7: Example D.1
EXD1_VARPI = 1.0  # initial wealth of the exposure panel; Example D.1
EXD1_EPS = [0.0, 0.5, 1.0]  # radii; Example D.1
EXD1_N_CELLS = 2000  # cells of the independent numerical solve; resolution choice (even, so p = 1/2 is a node)
EXD1_X_TABLE = [1.0, 2.0, 2.5, 3.0, 3.5, 4.0]  # coarse loss grid of the indemnity table; Example D.1
EXD1_PAPER = {"attach": (2.000, 2.095), "expenditure": (0.729, 0.670), "exposure": (0.1250, 0.1180), "I_2.5": (0.40, 0.34, 0.34), "I_4": (1.48, 1.42, 1.42)}  # reported values at eps = 0 (and 0.5, 1); Example D.1 table
EXD1_P_GRID = 4001  # rank grid of the optimality-condition (KKT) check; numerical choice

# ------------------------------------------------------------------ exp_8: Example D.2
EXD2_EPS = [0.0, 0.12, 0.26, 0.42, 0.6, 0.8, 1.0]  # radii; Example D.2 / Figure 8
EXD2_EPS_TABLE = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]  # extra radii of the expenditure/exposure table of Figure 8(a); Example D.2
EXD2_N_CELLS = 2000  # cells of the discretisation; resolution choice
EXD2_P_GRID = 2001  # rank grid of the Theorem 4.1 test; resolution choice

# ------------------------------------------------------------------ exp_9: Section 7 (instance chosen for this replication)
EX9_ETA = 1.0  # CARA coefficient; Section 7 uses exponential utility, instance not specified in the paper
EX9_X_BAR = 2.6  # X ~ Unif[0, X_BAR]; instance not specified in the paper
EX9_THETA = 0.1  # loading; instance not specified in the paper
EX9_VARPI = 1.0  # initial wealth; instance not specified in the paper
EX9_DIST_K = 2.0  # w(s) = (1 - e^{-K s})/(1 - e^{-K}); instance not specified in the paper
EX9_EPS = [0.0, 0.25, 0.5, 0.75, 1.0]  # radii; instance not specified in the paper
EX9_N_GRID = 4001  # rank grid size; numerical choice
EX9_CX_TOL = 1e-9  # tolerance of convex-order tests; numerical choice
EX9_COUPLING_N = 120  # grid points per margin of the martingale-transport LP; numerical choice

# ------------------------------------------------------------------ exp_10: Appendix D.4
EXD4_M0 = 0.10  # no-loss atom; Appendix D.4
EXD4_X_SCALE = 5.0  # X | X>0 ~ 5 Beta(1,3); Appendix D.4
EXD4_THETA = 0.20  # loading; Appendix D.4
EXD4_MU_Y = -0.35  # mean of the secondary claim; Appendix D.4
EXD4_TAU_Y = 1.0  # baseline dispersion scale (h_Y = 1); Appendix D.4
EXD4_TAU_GRID = [0.25, 0.5, 1.0, 1.5, 1.75]  # dispersion scales of panel (c); Appendix D.4
EXD4_CARA_ETA = 1.0  # CARA coefficient; Appendix D.4
EXD4_DARA = (0.5, 0.5, 1.5, 2.0)  # (a, eta_1, eta_2, w_ref) of the DARA mixture; Appendix D.4
EXD4_QUAD_COEF = 0.7  # coefficient of w(s) = s + c s (1-s); interpretation of "quadratic concave 0.7" (not written explicitly in the paper)
EXD4_EXP_COEF = 2.5  # coefficient k of w(s) = (1 - e^{-k s})/(1 - e^{-k}); interpretation of "exponential concave 2.5" (not written explicitly in the paper)
EXD4_WANG_A, EXD4_WANG_B = 0.35, 0.60  # Wang parameters; Appendix D.4
EXD4_EPS_PANEL_A = 0.5  # radius of panel (a); Appendix D.4
EXD4_EPS_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]  # radii of panels (b), (c); Appendix D.4
EXD4_WEALTH = [1.5, 3.0, 6.0]  # initial wealth levels of panel (b); Appendix D.4
EXD4_WEALTH_C = 3.0  # DARA wealth of panel (c); Appendix D.4
EXD4_CARA_VARPI = 3.0  # wealth used for the CARA runs (contract is wealth-invariant); not specified in the paper
EXD4_N_UNIFORM = 600  # bulk cells; resolution choice
EXD4_N_TAIL = 600  # geometric tail cells; resolution choice
EXD4_S_TAIL = 1e-2  # start of the geometric tail; resolution choice
EXD4_S_MIN = 1e-10  # end of the geometric tail; resolution choice

# ------------------------------------------------------------------ exp_11: Example D.3
EXD3_ALPHA = 0.5  # Prelec exponent alpha_P; Example D.3
EXD3_BETA = 0.9  # Prelec scale beta_P; Example D.3
EXD3_ETA = 1.0  # CARA coefficient; Example D.3
EXD3_THETA = 0.15  # loading; Example D.3
EXD3_EPS = 0.05  # ambiguity radius; Example D.3
EXD3_X_BAR = 5.0  # Q_X(p) = X_BAR [1 - (1-p)^{1/4}]; Example D.3
EXD3_T0 = 1.0  # offset t_0 of tau(s) = log(1/s) + t_0; Example D.3
EXD3_C_VALUES = [0.35, 0.55, 0.90, 1.50]  # secondary-tail parameters c; Example D.3
EXD3_VARPI = 1.0  # initial wealth; not specified in the paper (CARA-invariant)
EXD3_N_UNIFORM = 600  # bulk cells; resolution choice
EXD3_N_TAIL = 1500  # geometric tail cells; resolution choice
EXD3_S_TAIL = 1e-2  # start of the geometric tail; resolution choice
EXD3_S_MIN = 1e-12  # end of the geometric tail; resolution choice
EXD3_FULL_FACTOR = 2  # grid refinement factor of the --full run (cells multiplied); resolution choice
EXD3_MESH_VARIANTS = [(300, 750), (600, 1500), (1200, 3000)]  # (n_uniform, n_tail) of the mesh-convergence study; resolution choice
EXD3_TERMINAL_TOL = 1e-3  # retention slope below which a cell counts as full marginal coverage (I' = 1); numerical choice
EXD3_DICH_R_MAX = 1e3  # product dichotomy evaluated up to r = log(1/s) = R_MAX (s down to e^{-1000}); closed form, no solve
EXD3_DICH_N = 400  # number of log-spaced points of the dichotomy curve; resolution choice
EXD3_DICH_S_REPORT = 1e-12  # smallest s at which the dichotomy sign is reported from the solved-grid range; paper Figure 9a range
EXD3_X_GRID = [0.0, 1.0, 2.0, 3.0, 3.4189, 4.0, 4.5, 5.0]  # coarse loss grid of the indemnity table (x_0.99 = 3.4189); monetary units
EXD3_P_REF = 0.99  # rank p at which x_p = Q_X(p) starts the incremental-payout measure; Example D.3 Figure 9b
EXD3_PAPER_INCR = {"0.35": 1.45, "0.55": 1.25, "0.9": 0.85, "1.5": 0.0}  # reported incremental payouts I(5)-I(x_0.99) at eps = 0.05; Example D.3 (read from Figure 9b)
EXD3_PAPER_CAP_C15 = 2.0  # reported flat cap level of I at eps = 0.05 for c = 1.5 (x >= 3); Example D.3
EXD3_PAPER_CAP_EPS0 = 1.6  # reported eps = 0 cap level; Example D.3

# ------------------------------------------------------------------ exp_9: Section 7 rank-dependent duality
EX9_ETA = 1.0  # CARA coefficient of both instances; Section 7
EX9_THETA_SMOOTH = 0.1  # loading of the smooth instance (Y ~ U[-1,0], atomless X); the paper gives no Section 7 example
EX9_X_MAX = 2.6  # Q_X(p) = X_MAX p of the smooth instance; the paper gives no Section 7 example
EX9_W_EXP_COEF = 2.0  # w(s) = (1 - e^{-k s})/(1 - e^{-k}) of the smooth instance (concave distortion used in Example D.1)
EX9_EPS_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]  # radii of the weighting-function tables; Section 7
EX9_N_R = 20001  # points of the rank grid r in [0,1]; resolution choice
EX9_N_P = 20001  # points of the rank grid p in [0,1]; resolution choice
EX9_VARPI = 1.0  # initial wealth of the RDU-representation check (CARA-invariant); not specified
EX9_DEDUCTIBLES = [0.4, 1.0, 1.8]  # straight deductibles of the representation check; monetary units
EX9_COINSURANCE_RATES = [0.3, 0.6]  # proportional retention rates K = rate * Q_X of the representation check
EX9_ATTAIN_EPS = 0.5  # radius of the attainability tests; Theorem 7.2
EX9_ATTAIN_AMPLITUDES = [0.0, 0.05, 0.15, 0.3, 0.45, 0.6]  # amplitude delta of the density perturbation h = M (1 + delta sin(2 pi p)) of the attainability tests; Theorem 7.2
EX9_N_COUPLING = 120  # cells of the discretised martingale-coupling linear program on each of the two marginals; resolution choice
EX9_CX_TOL = 1e-9  # tolerance of the convex-order call-function comparison; numerical choice
EX9_N_T = 4001  # strike grid of the call-function comparison; resolution choice
EX9_THETA_ATOM = 0.2  # loading of the atom instance (Example 4.1 primitives, m0 = 1/2); Example 4.1
EX9_ATOM_OSC = 1.5  # amplitude of the oscillation of h on the zero-loss ranks [0, m0] in the atom-instance attainability test; Theorem 7.2
EX9_COUPLING_DELTAS = [0.0, 0.15, 0.3]  # perturbation amplitudes for which the martingale coupling is built; Theorem 7.2
EX9_TOL_IDENTITY = 1e-3  # tolerance for the numerical identity checks (Proposition 7.1); numerical choice
