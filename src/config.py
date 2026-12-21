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

# ------------------------------------------------------------------ exp_3: Example 4.1
EX41_THETA = 0.2  # loading, 1 + theta = 6/5; Example 4.1
EX41_VARPI = 1.0  # initial wealth of the certainty-equivalent panel; Example 4.1 (Figure 3d)
EX41_N_CELLS = 800  # cells on [1/2, 1] of the convex discretisation (paper requires >= 400 in this replication's check); not specified in the paper
EX41_EPS_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 1.0 / 3.0, 0.5, 1.0]  # radii of the sweep; Example 4.1
EX41_D_GRID = 41  # number of deductibles of the Pareto-frontier panel; not specified in the paper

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

# ------------------------------------------------------------------ exp_5: Example 4.3 / Theorems 4.6, 4.7
EX43_ETAS = [1.0, 2.0]  # exponential-mixture rates of u(w) = -e^{-w} - e^{-2w}/2; Example 4.3
EX43_BS = [1.0, 0.5]  # mixture weights b_l; Example 4.3
EX43_GAMMA = 1.0 / 8.0  # primary tail exponent: Q_X(p) = 1 - (1-p)^{GAMMA}; Example 4.3
EX43_SEC_SCALE = 3.0 / 8.0  # Q_v(s) = SEC_SCALE log s; Example 4.3
EX43_BETA = 0.75  # power distortion w(s) = s^BETA; Example 4.3
EX43_VARPI = 1.5  # initial wealth; Example 4.3
EX43_THETA = 0.20  # loading; Example 4.3
EX43_EPS_PAPER = list(np.geomspace(2e-5, 0.05, 15))  # radii of Figure 5; the paper reports the range [2e-5, 0.05]
EX43_EPS_RUN = EX43_EPS_PAPER  # radii executed
EX43_N_UNIFORM = 400  # bulk cells; resolution choice
EX43_N_TAIL = 1400  # geometric tail cells; resolution choice
EX43_S_TAIL = 1e-2  # start of geometric tail grid; resolution choice
EX43_S_MIN = 1e-16  # smallest geometric tail probability; resolution choice

# ------------------------------------------------------------------ exp_6: Example 5.1 / Theorem 5.7
EX51_ETAS = [1.0, 2.0]  # rates of u(w) = -e^{-w} - e^{-2w}/2; Example 5.1
EX51_BS = [1.0, 0.5]  # weights; Example 5.1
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

# ------------------------------------------------------------------ exp_8: Example D.2
EXD2_EPS = [0.0, 0.12, 0.26, 0.42, 0.6, 0.8, 1.0]  # radii; Example D.2 / Figure 8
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
