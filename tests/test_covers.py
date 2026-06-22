import numpy as np
import pytest

from hotspot_mapper import GaussianMixtureCover, UniformCover


def test_uniform_cover_spans_lens_and_overlaps() -> None:
    intervals = UniformCover(3, overlap=0.25).fit_intervals([0, 1, 2, 3])
    assert intervals[0][0] == pytest.approx(0)
    assert intervals[-1][1] == pytest.approx(3)
    assert intervals[0][1] > intervals[1][0]


def test_gmm_cover_tracks_two_modes() -> None:
    rng = np.random.default_rng(42)
    lens = np.r_[rng.normal(-3, 0.2, 100), rng.normal(3, 0.2, 100)]
    intervals = GaussianMixtureCover(2, random_state=42).fit_intervals(lens)
    centers = [sum(interval_) / 2 for interval_ in intervals]
    assert centers[0] == pytest.approx(-3, abs=0.1)
    assert centers[1] == pytest.approx(3, abs=0.1)


@pytest.mark.parametrize("overlap", [-0.1, 1.0])
def test_uniform_cover_rejects_invalid_overlap(overlap: float) -> None:
    with pytest.raises(ValueError):
        UniformCover(3, overlap).fit_intervals([0, 1])

