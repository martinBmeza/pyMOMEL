import numpy as np
import pytest

from momel import MomelParameters, momel, momel_frames
from momel.spline import quadratic_spline


def _arch(n=300, base=140.0, amp=40.0):
    return base + amp * np.sin(np.linspace(0, np.pi, n))


def test_times_are_returned_in_seconds():
    f0 = _arch()
    t = np.arange(f0.size) * 0.01
    result = momel(t, f0)
    frames = momel_frames(f0.astype(np.float32))
    np.testing.assert_allclose(result.times, [tg.x * 0.01 for tg in frames])


def test_time_offset_is_carried_through():
    f0 = _arch()
    t0 = 12.5
    shifted = momel(np.arange(f0.size) * 0.01 + t0, f0)
    base = momel(np.arange(f0.size) * 0.01, f0)
    np.testing.assert_allclose(shifted.times, base.times + t0)
    np.testing.assert_allclose(shifted.f0, base.f0)


def test_f0_only_call_assumes_a_grid_starting_at_zero():
    f0 = _arch()
    np.testing.assert_allclose(momel(f0).times, momel(np.arange(f0.size) * 0.01, f0).times)


def test_nan_and_zero_are_the_same_unvoiced_marker():
    f0 = _arch()
    with_zeros = f0.copy()
    with_zeros[100:140] = 0.0
    with_nan = f0.copy()
    with_nan[100:140] = np.nan
    a, b = momel(with_zeros), momel(with_nan)
    np.testing.assert_array_equal(a.times, b.times)
    np.testing.assert_array_equal(a.f0, b.f0)


def test_result_is_deterministic():
    f0 = _arch()
    assert momel(f0).targets == momel(f0).targets


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError, match="hi must exceed lo"):
        momel(_arch(), params=MomelParameters(lo=400.0, hi=100.0))
    with pytest.raises(ValueError, match="win1 must be positive"):
        momel(_arch(), params=MomelParameters(win1=0))
    with pytest.raises(ValueError, match="minr must be positive"):
        momel(_arch(), params=MomelParameters(minr=0.0))


def test_glitch_removal_is_off_by_default():
    """Default behaviour must track momel_linux, which lacks that pass."""
    assert MomelParameters().eliminate_glitches is False
    f0 = _arch()
    f0[150] *= 1.4
    on = momel(f0, params=MomelParameters(eliminate_glitches=True))
    off = momel(f0)
    assert on.targets != off.targets


def test_empty_input_returns_no_anchors():
    result = momel(np.zeros(0))
    assert result.times.size == 0
    assert result.f0.size == 0


def test_spline_passes_through_the_anchors():
    result = momel(_arch())
    curve = quadratic_spline(result.times, result.f0, result.times)
    np.testing.assert_allclose(curve, result.f0, rtol=1e-9)


def test_spline_is_constant_outside_the_anchor_range():
    result = momel(_arch())
    before = quadratic_spline(result.times, result.f0, [result.times[0] - 1.0])
    after = quadratic_spline(result.times, result.f0, [result.times[-1] + 1.0])
    assert before[0] == result.f0[0]
    assert after[0] == result.f0[-1]
