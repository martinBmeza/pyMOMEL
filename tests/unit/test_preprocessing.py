import numpy as np
import pytest

from momel.preprocessing import eliminate_glitches, pad_frames, to_frames


def test_nan_becomes_unvoiced_zero():
    out = to_frames([100.0, np.nan, 120.0])
    assert out.tolist() == [100.0, 0.0, 120.0]
    assert out.dtype == np.float32


def test_negative_f0_is_treated_as_unvoiced():
    assert to_frames([-1.0, 150.0]).tolist() == [0.0, 150.0]


def test_uniform_grid_is_accepted():
    t = np.arange(5) * 0.01
    assert to_frames([100.0] * 5, t).size == 5


def test_non_uniform_grid_is_rejected():
    t = np.array([0.0, 0.01, 0.025, 0.035])
    with pytest.raises(ValueError, match="uniform time grid"):
        to_frames([100.0] * 4, t)


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="differ in length"):
        to_frames([100.0, 110.0], np.array([0.0]))


def test_padding_is_zero_on_both_sides():
    buf, off = pad_frames(np.array([100.0, 110.0], dtype=np.float32), pad=3)
    assert off == 3
    assert buf.tolist() == [0.0, 0.0, 0.0, 100.0, 110.0, 0.0, 0.0, 0.0]


def test_glitch_removal_zeroes_an_isolated_peak():
    hz = np.array([100.0, 100.0, 140.0, 100.0, 100.0], dtype=np.float32)
    assert eliminate_glitches(hz).tolist() == [100.0, 100.0, 0.0, 100.0, 100.0]


def test_glitch_removal_keeps_a_smooth_rise():
    hz = np.array([100.0, 102.0, 104.0, 106.0], dtype=np.float32)
    assert eliminate_glitches(hz).tolist() == [100.0, 102.0, 104.0, 106.0]


def test_glitch_removal_zeroes_a_voicing_onset_that_falls_afterwards():
    """The left neighbour of frame 0 reads as 0, so the test on it is vacuous:
    an onset frame above the next one by 5 % is removed."""
    hz = np.array([140.0, 100.0, 100.0], dtype=np.float32)
    assert eliminate_glitches(hz).tolist() == [0.0, 100.0, 100.0]


def test_glitch_removal_is_sequential_and_in_place():
    """Zeroing a frame changes the verdict on the next one."""
    hz = np.array([100.0, 200.0, 190.0, 100.0], dtype=np.float32)
    out = eliminate_glitches(hz)
    assert out[1] == 0.0          # peak above both neighbours
    assert out[2] == 0.0          # now compared against a zeroed left neighbour
    assert not np.shares_memory(out, hz)
