"""exp_9: rank-dependent duality under exponential utility (Section 7, Proposition 7.1, Theorem 7.2).

Run: python -m exp.exp9_rank_dependent_duality
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import section7_atom, section7_smooth
from src import config as C
from src import rdu
from src.reporting import save_figure, save_metrics, save_table


def retentions(inst: rdu.RduInstance) -> dict[str, rdu.Fn]:
    """Admissible retentions: straight deductibles K = min(Q_X, d) and proportional retentions K = rate Q_X."""
    ks: dict[str, rdu.Fn] = {}
    for d in C.EX9_DEDUCTIBLES:
        ks[f"deductible_{d}"] = lambda p, d=d: np.minimum(inst.q_x(p), d)
    for a in C.EX9_COINSURANCE_RATES:
        ks[f"proportional_{a}"] = lambda p, a=a: a * inst.q_x(p)
    return ks


def proposition_7_1(inst: rdu.RduInstance, name: str) -> tuple[pd.DataFrame, dict]:
    """Numerical checks of Proposition 7.1 and of the geometric identities on one instance."""
    p = np.linspace(0.0, 1.0, C.EX9_N_P)
    r = np.linspace(0.0, 1.0, C.EX9_N_R)
    rows, metrics = [], {}
    dens_err, mono = 0.0, 0.0
    pi_err, val_err, bij = 0.0, 0.0, 0.0
    om = {e: rdu.omega(inst, e, r) for e in C.EX9_EPS_GRID}
    for e in C.EX9_EPS_GRID:
        num = np.diff(om[e]) / np.diff(r)
        dens = rdu.omega_density_at_rank(inst, e, rdu.w_inverse(inst, 0.5 * (r[1:] + r[:-1])))
        mask = (0.5 * (r[1:] + r[:-1]) > 1e-3) & (0.5 * (r[1:] + r[:-1]) < 1 - 1e-3)
        dens_err = max(dens_err, float(np.max(np.abs(num - dens)[mask] / dens[mask])))
        assert om[e][0] == 0.0 or abs(om[e][0]) < 1e-12 and abs(om[e][-1] - 1.0) < 1e-9
    for e0, e1 in zip(C.EX9_EPS_GRID[:-1], C.EX9_EPS_GRID[1:]):
        mono = max(mono, float(np.max(om[e1] - om[e0])))
    for k_name, k in retentions(inst).items():
        pi_p, pi_r = rdu.premium_p_form(inst, k, p), rdu.premium_r_form(inst, k, r)
        pi_err = max(pi_err, abs(pi_p - pi_r))
        for e in C.EX9_EPS_GRID:
            fp = rdu.value_p_form(inst, k, C.EX9_VARPI, p, e)
            fr = rdu.value_rdu_form(inst, k, C.EX9_VARPI, r, e)
            val_err = max(val_err, abs(fp - fr) / abs(fp))
            rows.append({"instance": name, "retention": k_name, "eps": e, "premium_p_form": pi_p, "premium_r_form": pi_r,
                         "F_p_form": fp, "F_rdu_form": fr})
        kt = k(rdu.w_inverse(inst, r))
        qt = inst.q_x(rdu.w_inverse(inst, r))
        bij = max(bij, float(max(-np.min(np.diff(kt)), np.max(np.diff(kt) - np.diff(qt)), 0.0)))
    metrics.update({"density_identity_max_rel_err": dens_err, "omega_ordering_max_violation": mono,
                    "premium_identity_max_abs_err": pi_err, "rdu_value_max_rel_err": val_err,
                    "bijection_max_violation": bij})
    return pd.DataFrame(rows), metrics


def full_insurance_condition(inst: rdu.RduInstance) -> pd.DataFrame:
    """min over r in [W(m0), 1] of (1+theta) r - theta - omega_eps(r); full insurance iff it is >= 0 (Theorem 4.1 / Section 7)."""
    eps_grid = np.unique(np.append(np.linspace(0.0, 1.0, 21), 1.0 / 3.0))
    r = np.linspace(float(inst.W(np.array([inst.m0]))[0]), 1.0, 4001)
    rows = []
    for e in eps_grid:
        slack = (1.0 + inst.theta) * r - inst.theta - rdu.omega(inst, e, r)
        rows.append({"eps": e, "min_slack": float(slack.min()), "full_insurance": bool(slack.min() >= -1e-12)})
    return pd.DataFrame(rows)


def convex_order_row(inst: rdu.RduInstance, eps: float, h: np.ndarray, p: np.ndarray, label: str, tag: str) -> dict:
    """Contract-value (E[h(U)|X] <=cx Z) and exact (h(U) <=cx Z) attainability of a candidate h."""
    z, wz = rdu.z_atoms(inst, 4000)
    t = np.linspace(inst.z_support[0] - 0.5, inst.z_support[1] + 0.5, C.EX9_N_T)
    dp = np.diff(p)
    hm = 0.5 * (h[1:] + h[:-1])
    gap_exact, mean_gap = rdu.convex_order_gap(hm, dp, z, wz, t)
    cv, cw = rdu.conditional_on_primary_loss(inst, h, p)
    gap_cv, _ = rdu.convex_order_gap(cv, cw, z, wz, t)
    p_mid = 0.5 * (p[1:] + p[:-1])
    return {"instance": tag, "candidate": label, "eps": eps, "mean_h": float(np.dot(hm, dp)), "mean_Z": inst.m_eta,
            "max_call_gap_exact": gap_exact, "max_call_gap_contract_value": gap_cv,
            "contract_value_attainable": bool(gap_cv <= C.EX9_CX_TOL and mean_gap < 1e-6),
            "exactly_attainable": bool(gap_exact <= C.EX9_CX_TOL and mean_gap < 1e-6),
            "h_min": float(hm.min()), "h_max": float(hm.max()), "h_p_mid_min": float(p_mid.min())}


def attainability(inst: rdu.RduInstance, atom: rdu.RduInstance) -> tuple[pd.DataFrame, dict]:
    """Theorem 7.2 tests on the smooth instance (perturbed densities) and on the atom instance."""
    p = np.linspace(0.0, 1.0, C.EX9_N_P)
    e = C.EX9_ATTAIN_EPS
    rows = []
    for delta in C.EX9_ATTAIN_AMPLITUDES:
        h = inst.a_ref(p) * (1.0 + delta * np.sin(2.0 * np.pi * p))
        wd = (1.0 - e) * h + e * inst.a_adv(p)  # = M omega'(W(p)) W'(p)
        rows.append({**convex_order_row(inst, e, h, p, f"sin_{delta}", "smooth"), "delta": delta,
                     "support_bounds_7_10": bool(np.all((wd >= (1 - e) * inst.z_support[0] + e * inst.a_adv(p) - 1e-12)
                                                        & (wd <= (1 - e) * inst.z_support[1] + e * inst.a_adv(p) + 1e-12)))})
    h_trivial = atom.a_ref(p)
    rows.append({**convex_order_row(atom, e, h_trivial, p, "omega_eps_itself", "atom"), "delta": 0.0})
    h_osc = np.where(p < atom.m0, 1.25 + C.EX9_ATOM_OSC * np.sin(4.0 * np.pi * p), 1.25)
    rows.append({**convex_order_row(atom, e, h_osc, p, "oscillation_on_zero_loss_ranks", "atom"), "delta": C.EX9_ATOM_OSC})
    om_self = (1.0 - e) * inst.a_ref(p) + e * inst.a_adv(p)
    own = bool(np.all((om_self >= (1 - e) * inst.z_support[0] + e * inst.a_adv(p) - 1e-12)
                      & (om_self <= (1 - e) * inst.z_support[1] + e * inst.a_adv(p) + 1e-12)))
    return pd.DataFrame(rows), {"support_bounds_7_10_hold_for_omega_eps": own}


def coupling_check(inst: rdu.RduInstance) -> tuple[pd.DataFrame, dict]:
    """Strassen martingale couplings by linear programming; verify marginals, E[Z^|U] = h and the recovered omega."""
    n = C.EX9_N_COUPLING
    e = C.EX9_ATTAIN_EPS
    edges = np.linspace(0.0, 1.0, n + 1)
    sub = 200
    ps = (np.arange(n * sub) + 0.5) / (n * sub)
    z, _ = rdu.z_atoms(inst, n)
    rows, info = [], {}
    for delta in C.EX9_COUPLING_DELTAS:
        h_fine = inst.a_ref(ps) * (1.0 + delta * np.sin(2.0 * np.pi * ps))
        h_cells = h_fine.reshape(n, sub).mean(axis=1)
        pi = rdu.strassen_coupling(h_cells, z)
        row = {"delta": delta, "feasible": pi is not None}
        if pi is not None:
            cond_mean = pi @ z * n
            row.update({
                "max_abs_cond_mean_error": float(np.max(np.abs(cond_mean - h_cells))),
                "max_abs_u_marginal_error": float(np.max(np.abs(pi.sum(1) - 1.0 / n))),
                "max_abs_z_marginal_error": float(np.max(np.abs(pi.sum(0) - 1.0 / n))),
            })
            kernel_ref = cond_mean  # a_C0 of the constructed reference law on each rank cell
            om_target = np.concatenate([[0.0], np.cumsum(((1 - e) * h_cells + e * inst.a_adv(0.5 * (edges[1:] + edges[:-1]))) / n)]) / inst.m_eta
            om_built = np.concatenate([[0.0], np.cumsum(((1 - e) * kernel_ref + e * inst.a_adv(0.5 * (edges[1:] + edges[:-1]))) / n)]) / inst.m_eta
            row["max_abs_omega_error"] = float(np.max(np.abs(om_target - om_built)))
        rows.append(row)
    infeasible = rdu.strassen_coupling(np.where(np.arange(n) < n // 2, inst.z_support[0] * 0.5, inst.z_support[1] * 1.3), z)
    info["coupling_infeasible_for_h_outside_support"] = infeasible is None
    return pd.DataFrame(rows), info


def make_figure(inst: rdu.RduInstance, att: pd.DataFrame) -> None:
    """Weighting functions omega_eps, their ratio to the identity, and the attainability call gaps."""
    r = np.linspace(0.0, 1.0, 2001)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for e in C.EX9_EPS_GRID:
        ax[0].plot(r, rdu.omega(inst, e, r), label=f"eps={e}")
    ax[0].plot(r, r, "k--", lw=0.8, label="identity")
    ax[0].set(title="Induced weighting function omega_eps(r)", xlabel="pricing rank r", ylabel="omega_eps(r)")
    ax[0].legend()
    p = np.linspace(0.0, 1.0, 2001)
    for e in C.EX9_EPS_GRID:
        ax[1].plot(p, rdu.omega_density_at_rank(inst, e, p), label=f"eps={e}")
    ax[1].set(title="Density omega_eps'(W(p)) = a_eps/(M W')", xlabel="p", ylabel="density", yscale="log")
    ax[1].legend()
    sm = att[att.instance == "smooth"]
    ax[2].plot(sm.delta, sm.max_call_gap_exact, "o-", label="h(U) vs Z (exact)")
    ax[2].plot(sm.delta, sm.max_call_gap_contract_value, "s--", label="E[h|X] vs Z (contract value)")
    ax[2].axhline(0.0, color="k", lw=0.8)
    ax[2].set(title="Convex-order gap max_t[E(h-t)+ - E(Z-t)+]", xlabel="perturbation amplitude delta", ylabel="gap")
    ax[2].legend()
    fig.tight_layout()
    save_figure(fig, "exp9_rdu_duality")


def gamma_identity_error(inst: rdu.RduInstance, da_eps: rdu.Fn) -> float:
    """max |gamma_eps(p) - d/dp log omega_eps'(W(p))| over p in [0.05, 0.95] and the radii of the grid (Section 7)."""
    p = np.linspace(0.05, 0.95, 2001)
    h = 1e-5
    worst = 0.0
    for e in C.EX9_EPS_GRID[1:]:
        g = da_eps(e, p) / inst.a_eps(e, p) - inst.d2W(p) / inst.dW(p)
        fd = (np.log(rdu.omega_density_at_rank(inst, e, p + h)) - np.log(rdu.omega_density_at_rank(inst, e, p - h))) / (2 * h)
        worst = max(worst, float(np.max(np.abs(g - fd))))
    return worst


def main() -> None:
    smooth, atom = section7_smooth(), section7_atom()
    tab_all, metrics = [], {}
    for name, inst in (("smooth", smooth), ("atom", atom)):
        tab, metrics[name] = proposition_7_1(inst, name)
        tab_all.append(tab)
    save_table(pd.concat(tab_all), "exp9_rdu_representation")
    # a_eps' = eps e^p for the smooth instance (a_C0 is constant)
    metrics["smooth"]["gamma_vs_dlog_omega_density_max_abs_err"] = gamma_identity_error(smooth, lambda e, p: e * np.exp(p))
    fi = full_insurance_condition(atom)
    save_table(fi, "exp9_full_insurance_atom")
    fi_smooth = full_insurance_condition(smooth)
    save_table(fi_smooth, "exp9_full_insurance_smooth")
    first_full = float(fi[fi.full_insurance].eps.min())
    metrics["atom"]["omega_full_insurance_threshold_eps"] = first_full
    metrics["smooth"]["full_insurance_ever_without_atom"] = bool(fi_smooth.full_insurance.any())
    att, att_info = attainability(smooth, atom)
    save_table(att, "exp9_attainability")
    cp, cp_info = coupling_check(smooth)
    save_table(cp, "exp9_martingale_coupling")
    metrics["attainability"] = att_info
    metrics["coupling"] = cp_info
    make_figure(smooth, att)
    save_metrics(metrics, "exp9_metrics")
    print(metrics)
    print(att.to_string())
    print(cp.to_string())
    print(fi[["eps", "min_slack", "full_insurance"]].to_string())


if __name__ == "__main__":
    main()
