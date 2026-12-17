"""Gaussian mixture models fitted by expectation maximisation.

Each component is a full covariance Gaussian. EM alternates two steps: compute the responsibility of
every component for every point (E), then recompute the weights, means and covariances from those
responsibilities (M). The log-likelihood is non-decreasing along the way, which the tests check.
"""
from __future__ import annotations

import numpy as np


def _log_gaussian(X, mean, covariance):
    """Log density of each row of X under one Gaussian, via the Cholesky factor."""
    n, d = X.shape
    try:
        chol = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        covariance = covariance + 1e-6 * np.eye(d)
        chol = np.linalg.cholesky(covariance)
    diff = X - mean
    solved = np.linalg.solve(chol, diff.T)            # (d, n)
    quadratic = np.sum(solved ** 2, axis=0)
    log_det = 2.0 * np.sum(np.log(np.diag(chol)))
    return -0.5 * (d * np.log(2 * np.pi) + log_det + quadratic)


class GaussianMixture:
    def __init__(self, n_components: int = 2, max_iter: int = 200, tol: float = 1e-6,
                 seed: int = 0, reg_covar: float = 1e-6):
        if n_components < 1:
            raise ValueError("n_components must be at least 1")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        if tol <= 0:
            raise ValueError("tol must be positive")
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.rng = np.random.default_rng(seed)
        self.weights = None
        self.means = None
        self.covariances = None
        self.log_likelihoods: list[float] = []
        self.n_iter = 0

    # ---------- fitting ----------
    def _initialise(self, X):
        n, d = X.shape
        if n < self.n_components:
            raise ValueError("fewer points than components")
        chosen = self.rng.choice(n, size=self.n_components, replace=False)
        self.means = X[chosen].copy()
        self.covariances = np.array([np.cov(X.T) + self.reg_covar * np.eye(d)
                                     for _ in range(self.n_components)])
        self.weights = np.full(self.n_components, 1.0 / self.n_components)

    def _e_step(self, X):
        weighted = np.array([np.log(self.weights[k]) + _log_gaussian(X, self.means[k], self.covariances[k])
                             for k in range(self.n_components)])
        top = weighted.max(axis=0)
        exp = np.exp(weighted - top)
        total = exp.sum(axis=0)
        log_likelihood = float(np.sum(top + np.log(total)))
        return (exp / total).T, log_likelihood        # responsibilities as (n_points, n_components)

    def _m_step(self, X, responsibilities):
        n, d = X.shape
        totals = responsibilities.sum(axis=0) + 1e-12
        self.weights = totals / n
        self.means = (responsibilities.T @ X) / totals[:, None]
        for k in range(self.n_components):
            diff = X - self.means[k]
            self.covariances[k] = ((responsibilities[:, k][:, None] * diff).T @ diff) / totals[k]
            self.covariances[k] += self.reg_covar * np.eye(d)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-D")
        self._initialise(X)
        self.log_likelihoods = []
        for iteration in range(1, self.max_iter + 1):
            responsibilities, log_likelihood = self._e_step(X)
            self.log_likelihoods.append(log_likelihood)
            self._m_step(X, responsibilities)
            self.n_iter = iteration
            if iteration > 1 and abs(self.log_likelihoods[-1] - self.log_likelihoods[-2]) < self.tol:
                break
        return self

    # ---------- using it ----------
    def predict_proba(self, X):
        if self.means is None:
            raise RuntimeError("call fit first")
        responsibilities, _ = self._e_step(np.asarray(X, dtype=float))
        return responsibilities

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def score(self, X):
        """Mean log-likelihood per point."""
        X = np.asarray(X, dtype=float)
        _, total = self._e_step(X)
        return total / len(X)

    def bic(self, X):
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        parameters = self.n_components * (d + d * (d + 1) / 2) + self.n_components - 1
        return float(-2 * self._e_step(X)[1] + parameters * np.log(n))
