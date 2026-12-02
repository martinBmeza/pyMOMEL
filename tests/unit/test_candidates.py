import numpy as np
import pytest

from momel.candidates import generate_candidates, quadratic_fit
from momel.types import MomelParameters


def test_fit_recovers_a_known_parabola():
    x = np.arange(0.0, 21.0)
    a0, a1, a2 = 500.0, -20.0, 0.5
    y = a0 + a1 * x + a2 * x * x
    got = quadratic_fit(np.ones_like(x, dtype=np.float32), x, y.astype(np.float32))
    assert got is not None
    np.testing.assert_allclose([float(c) for c in got], [a0, a1, a2], rtol=1e-3)


def test_fit_refused_below_three_units_of_weight():
    x = np.arange(5.0)
    w = np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert quadratic_fit(w, x, np.full(5, 100.0, dtype=np.float32)) is None


def test_fit_refused_when_all_weights_are_zero():
    x = np.arange(5.0)
    assert quadratic_fit(np.zeros(5, dtype=np.float32), x,
                         np.full(5, 100.0, dtype=np.float32)) is None


def test_fit_refused_on_a_degenerate_system():
    """All the weight on one abscissa: no spread in x, no parabola."""
    x = np.full(5, 7.0)
    assert quadratic_fit(np.ones(5, dtype=np.float32), x,
                         np.full(5, 100.0, dtype=np.float32)) is None


def test_one_candidate_per_frame():
    hz = np.full(50, 150.0, dtype=np.float32)
    assert len(generate_candidates(hz, MomelParameters())) == 50


def test_unvoiced_input_gives_only_null_candidates():
    hz = np.zeros(50, dtype=np.float32)
    assert all(c == (0.0, 0.0) for c in generate_candidates(hz, MomelParameters()))


def test_candidate_sits_on_the_peak_of_a_rise_fall():
    n = 200
    hz = (140.0 + 40.0 * np.sin(np.linspace(0, np.pi, n))).astype(np.float32)
    cands = generate_candidates(hz, MomelParameters())
    voiced = [c for c in cands if c.y > 0]
    assert voiced, "a smooth rise-fall must produce candidates"
    # The vertex of the underlying arch is the middle frame at ~180 Hz.
    peaks = [c for c in cands if abs(c.x - (n - 1) / 2) < 15]
    assert peaks
    assert max(c.y for c in peaks) == pytest.approx(180.0, abs=2.0)


def test_candidates_outside_the_f0_band_are_rejected():
    n = 200
    hz = (140.0 + 40.0 * np.sin(np.linspace(0, np.pi, n))).astype(np.float32)
    narrow = MomelParameters(lo=60.0, hi=100.0)     # peak at ~180 Hz is above hi
    assert all(c.y == 0.0 or c.y < 100.0
               for c in generate_candidates(hz, narrow))


def test_vertex_must_fall_within_win1_of_the_frame():
    """A pure ramp puts the vertex at infinity: nothing is accepted."""
    hz = np.linspace(100.0, 200.0, 300).astype(np.float32)
    assert all(c == (0.0, 0.0) for c in generate_candidates(hz, MomelParameters()))


def test_empty_input():
    assert generate_candidates(np.zeros(0, dtype=np.float32), MomelParameters()) == []
