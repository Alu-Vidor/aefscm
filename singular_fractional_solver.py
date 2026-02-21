"""AEFSCM utilities for singularly perturbed fractional ODEs."""

from __future__ import annotations

from math import gamma as math_gamma
from typing import Callable

import numpy as np

try:
    import mittag_leffler as ml  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    ml = None

try:
    from scipy.special import gamma as scipy_gamma
except ImportError:  # pragma: no cover - optional dependency
    scipy_gamma = None


ArrayLike = np.ndarray | float | int


class SingularFractionalSolver:
    """Solver helper for the model: eps^alpha D^alpha u + a(x)u = f(x)."""

    def __init__(
        self,
        alpha: float,
        epsilon: float,
        T: float,
        a: Callable[[ArrayLike], ArrayLike],
        f: Callable[[ArrayLike], ArrayLike],
        u0: float,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must satisfy 0 < alpha < 1")
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        if T <= 0.0:
            raise ValueError("T must be positive")

        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.T = float(T)
        self.a = a
        self.f = f
        self.u0 = float(u0)

        self._a0 = float(np.asarray(self.a(0.0), dtype=float))
        if np.isclose(self._a0, 0.0):
            raise ValueError("a(0) must be non-zero")
        self._f0 = float(np.asarray(self.f(0.0), dtype=float))

    def _to_numpy(self, x: ArrayLike) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        if np.any(x_arr < 0.0) or np.any(x_arr > self.T):
            raise ValueError("x must belong to [0, T]")
        return x_arr

    def E_alpha(self, z: ArrayLike, terms: int = 80) -> np.ndarray:
        """
        One-parameter Mittag-Leffler function E_alpha(z).

        Uses `mittag_leffler` package when available, otherwise
        evaluates the truncated series:
            E_alpha(z) = sum_{k>=0} z^k / Gamma(alpha*k + 1).
        """
        z_arr = np.asarray(z, dtype=float)
        if ml is not None:
            return np.asarray(ml.mittag_leffler(self.alpha, 1.0, z_arr), dtype=float)

        out = np.zeros_like(z_arr, dtype=float)
        gamma_fn = scipy_gamma if scipy_gamma is not None else math_gamma
        for k in range(terms):
            out += np.power(z_arr, k) / gamma_fn(self.alpha * k + 1.0)
        return out

    def _calc_boundary_layer(self, x: ArrayLike) -> np.ndarray:
        """
        Compute boundary-layer asymptotic function:
        Psi_BL(x) = (u0 - f(0)/a(0)) * E_alpha(-(a(0)/eps^alpha) * x^alpha).
        """
        x_arr = self._to_numpy(x)
        prefactor = self.u0 - self._f0 / self._a0
        z = -(self._a0 / (self.epsilon ** self.alpha)) * np.power(x_arr, self.alpha)
        return prefactor * self.E_alpha(z)

    def _calc_modified_rhs(self, x: ArrayLike) -> np.ndarray:
        """
        Vectorized smoothed RHS for residual v(x):
        tilde_f(x) = f(x) + (a(0) - a(x)) * Psi_BL(x).
        """
        x_arr = self._to_numpy(x)
        psi_bl = self._calc_boundary_layer(x_arr)
        a_x = np.asarray(self.a(x_arr), dtype=float)
        f_x = np.asarray(self.f(x_arr), dtype=float)
        return f_x + (self._a0 - a_x) * psi_bl
