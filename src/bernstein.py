"""Bernstein copula density of Example 5.1 / Appendix A.12 with exact exponential-moment kernels.

The density on (p, v) in [0,1]^2, with p the loss rank U and v the secondary-claim rank V (Y = -V), is

    f_hat_n(p, v) = (n+1) [ B_n(p) B_n(v) / (k_n+1) + sum_{i=k_n+1}^n b_{n,i}(p) b_{n,i}(v) ],
    f_n = mix + (1 - mix) f_hat_n,

with b_{n,i} the binomial pmf, B_n = sum_{i<=k_n} b_{n,i}, k_n = floor(n d). Both marginals are uniform.
For p below the pooling threshold d, V | U = p is ~ U[0, d]-like (mean ~ d/2); for p above d, V tracks p.

Since (n+1) b_{n,i}(v) is the Beta(i+1, n-i+1) density, a_{l,C}(p) = E[e^{eta_l V} | U = p] is a Bernstein
polynomial in p with coefficients given by confluent hypergeometric functions, and its tail integrals are
regularised incomplete Beta functions; no quadrature is needed.
"""
from __future__ import annotations

import numpy as np
from scipy.special import betainc, hyp1f1
from scipy.stats import binom


class BernsteinCopula:
    """Mixture of the (n, d) Bernstein pooling copula with the independence copula.

    Parameters
    ----------
    n: polynomial degree (Example 5.1: 800).
    d: pooling threshold in (0, 1); k_n = floor(n d) (Example 5.1: 0.56).
    mix: weight of the independence copula in the density (Figure 6 caption: 0.008).
    etas: exponential-utility rates eta_l for which the kernel a_{l,C} is required (Example 5.1: 1, 2).
    """

    def __init__(self, n: int, d: float, mix: float, etas: np.ndarray) -> None:
        self.n, self.d, self.mix = int(n), float(d), float(mix)
        self.k = int(np.floor(self.n * self.d))
        self.etas = np.asarray(etas, float)
        self._i = np.arange(self.n + 1)
        self._coef = [self._coefficients(lambda e: hyp1f1(self._i + 1.0, self.n + 2.0, e), e) for e in self.etas]
        self._indep = np.expm1(self.etas) / self.etas  # E[e^{eta V}], V ~ U[0,1]
        self._mean_coef = self._coefficients(lambda e: (self._i + 1.0) / (self.n + 2.0), 0.0)

    def _coefficients(self, beta_moment, e: float) -> np.ndarray:
        """Bernstein coefficients h_i of p -> E[g(V) | U = p] given E[g(Beta(i+1, n-i+1))] for each i."""
        g = np.asarray(beta_moment(e), float)
        h = g.copy()
        h[: self.k + 1] = g[: self.k + 1].mean()
        return h

    def _pmf(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float)
        return binom.pmf(self._i[None, :], self.n, p.reshape(-1, 1))

    def _cond(self, coef: np.ndarray, indep: float, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float)
        return self.mix * indep + (1.0 - self.mix) * (self._pmf(p) @ coef).reshape(p.shape)

    def kernel(self, l: int, p: np.ndarray) -> np.ndarray:
        """a_{l,C}(p) = E[e^{eta_l V} | U = p]."""
        return self._cond(self._coef[l], self._indep[l], p)

    def cond_mean(self, p: np.ndarray) -> np.ndarray:
        """E[V | U = p]."""
        return self._cond(self._mean_coef, 0.5, p)

    def tail_cum(self, l: int, s: np.ndarray) -> np.ndarray:
        """int_{1-s}^1 a_{l,C}(p) dp for an array of tail probabilities s in [0, 1]."""
        s = np.asarray(s, float)
        # Equal inputs must give bit-identical outputs (cell weights are differences of repeated values,
        # and BLAS row results can differ in the last bit), hence the evaluation on unique points.
        uniq, inverse = np.unique(s.ravel(), return_inverse=True)
        # int_{1-s}^1 (n+1) b_{n,i}(p) dp = P(Beta(n-i+1, i+1) <= s)
        mass = betainc((self.n - self._i)[None, :] + 1.0, (self._i + 1.0)[None, :], uniq.reshape(-1, 1))
        tail = mass @ self._coef[l] / (self.n + 1.0)
        out = self.mix * self._indep[l] * uniq + (1.0 - self.mix) * tail
        return out[inverse].reshape(s.shape)

    def marginal_p(self, p: np.ndarray) -> np.ndarray:
        """Density of U at p (identically 1)."""
        p = np.asarray(p, float)
        pmf = self._pmf(p)
        return (self.mix + (1.0 - self.mix) * (pmf[:, : self.k + 1].sum(1) + pmf[:, self.k + 1:].sum(1))).reshape(p.shape)

    def density(self, p: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Copula density f_n(p, v) on the outer product of the 1-d arrays p and v, shape (len(p), len(v))."""
        bp, bv = self._pmf(p), self._pmf(v)
        k = self.k
        hat = (self.n + 1.0) * (bp[:, : k + 1].sum(1)[:, None] * bv[:, : k + 1].sum(1)[None, :] / (k + 1.0)
                                + bp[:, k + 1:] @ bv[:, k + 1:].T)
        return self.mix + (1.0 - self.mix) * hat

    def marginal_v(self, v: np.ndarray, n_p: int = 4000) -> np.ndarray:
        """Density of V at v by midpoint integration of f_n over p (should be 1)."""
        p = (np.arange(n_p) + 0.5) / n_p
        return self.density(p, v).mean(0)
