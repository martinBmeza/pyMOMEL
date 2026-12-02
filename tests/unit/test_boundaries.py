import numpy as np

from momel.boundaries import (add_boundary_targets, left_boundary,
                              right_boundary, voicing_edges)
from momel.types import Target


def _contour(n=200, voiced=slice(20, 180), hz=150.0):
    out = np.zeros(n, dtype=np.float32)
    out[voiced] = hz
    return out


def test_voicing_edges():
    assert voicing_edges(_contour()) == (20, 179)


def test_voicing_edges_when_nothing_is_voiced():
    """The reference's search loops fall off the ends; both boundaries are then
    impossible, which is what these sentinel values encode."""
    hz = np.zeros(50, dtype=np.float32)
    assert voicing_edges(hz) == (50, -1)


def test_values_at_or_below_the_threshold_are_not_voiced():
    hz = np.array([50.0, 50.0, 51.0], dtype=np.float32)
    assert voicing_edges(hz) == (2, 2)


def test_no_left_boundary_when_the_target_is_close_to_voicing_onset():
    hz = _contour()
    assert left_boundary(hz, [Target(23.0, 150.0, 5)]) is None    # 23 <= 20 + 4


def test_left_boundary_mirrors_the_anchor_about_the_voicing_onset():
    hz = _contour()
    got = left_boundary(hz, [Target(60.0, 150.0, 5)])
    assert got is not None
    assert got.x == 20.0 - (60.0 - 20.0)          # frontier - (anchor - frontier)


def test_right_boundary_mirrors_the_anchor_about_the_voicing_offset():
    hz = _contour()
    got = right_boundary(hz, [Target(100.0, 150.0, 5)])
    assert got is not None
    assert got.x == 179.0 + (179.0 - 100.0)


def test_no_right_boundary_when_the_target_is_close_to_voicing_offset():
    hz = _contour()
    assert right_boundary(hz, [Target(176.0, 150.0, 5)]) is None   # 176 >= 179 - 4


def test_boundary_f0_follows_the_curvature_of_the_contour():
    """A contour falling away from the anchor extrapolates upwards, and by more
    than the observed excursion, because the fit is doubled."""
    n = 200
    hz = np.zeros(n, dtype=np.float32)
    hz[20:180] = np.linspace(200.0, 120.0, 160)
    anchor = Target(100.0, float(hz[100]), 5)
    got = left_boundary(hz, [anchor])
    assert got is not None
    assert got.y > anchor.y


def test_boundary_targets_may_fall_outside_the_signal():
    hz = _contour()
    left = left_boundary(hz, [Target(60.0, 150.0, 5)])
    assert left.x < 0


def test_output_order_is_left_targets_right():
    hz = _contour()
    targets = [Target(60.0, 150.0, 5), Target(110.0, 150.0, 5)]
    out = add_boundary_targets(hz, targets)
    assert out[1:3] == targets
    assert out[0].x < targets[0].x
    assert out[-1].x > targets[-1].x


def test_unvoiced_contour_gets_no_boundary_targets():
    hz = np.zeros(50, dtype=np.float32)
    targets = [Target(0.0, 0.0, 0)]
    assert add_boundary_targets(hz, targets) == targets
