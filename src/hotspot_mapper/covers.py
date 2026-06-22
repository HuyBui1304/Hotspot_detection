"""Cover strategies for one-dimensional Mapper lenses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

Interval = tuple[float, float]


class Cover(Protocol):
    """Protocol implemented by Mapper cover strategies."""

    def fit_intervals(self, lens: ArrayLike) -> list[Interval]: ...


def _as_lens(lens: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(lens, dtype=float).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("lens must contain at least one finite value")
    return values


@dataclass(frozen=True)
class UniformCover:
    """Fixed-width cover used by classical Mapper."""

    n_intervals: int
    overlap: float = 0.1

    def fit_intervals(self, lens: ArrayLike) -> list[Interval]:
        values = _as_lens(lens)
        if self.n_intervals < 1:
            raise ValueError("n_intervals must be positive")
        if not 0 <= self.overlap < 1:
            raise ValueError("overlap must be in [0, 1)")
        low, high = float(values.min()), float(values.max())
        if low == high:
            return [(low, high)]
        width = (high - low) / (1 + (self.n_intervals - 1) * (1 - self.overlap))
        step = width * (1 - self.overlap)
        return [
            (low + i * step, low + i * step + width)
            for i in range(self.n_intervals)
        ]


@dataclass(frozen=True)
class GaussianMixtureCover:
    """Distribution-guided cover from Gaussian mixture confidence intervals.

    Each fitted component contributes one interval at confidence ``1 - alpha``.
    """

    n_components: int
    alpha: float = 0.05
    random_state: int | None = 42
    reg_covar: float = 1e-6

    def fit_intervals(self, lens: ArrayLike) -> list[Interval]:
        values = _as_lens(lens)
        if not 1 <= self.n_components <= values.size:
            raise ValueError("n_components must be between 1 and len(lens)")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        model = GaussianMixture(
            n_components=self.n_components,
            covariance_type="full",
            random_state=self.random_state,
            reg_covar=self.reg_covar,
        ).fit(values[:, None])
        radius = float(norm.ppf(1 - self.alpha / 2))
        intervals = []
        components = zip(
            model.means_[:, 0], model.covariances_[:, 0, 0], strict=True
        )
        for mean, covariance in components:
            half_width = radius * np.sqrt(covariance)
            intervals.append((float(mean - half_width), float(mean + half_width)))
        return sorted(intervals)
