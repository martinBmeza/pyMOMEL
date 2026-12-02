import numpy as np

from momel.reduction import (_merge_close, distance_profile, partition_bounds,
                             reduce_candidates)
from momel.types import Candidate, MomelParameters, Target


def _candidates(pairs):
    return [Candidate(float(x), float(y)) for x, y in pairs]


def test_distance_profile_is_flat_on_a_near_uniform_sequence():
    cands = _candidates((i, 150.0 + 0.01 * (i % 3)) for i in range(60))
    dist, threshold = distance_profile(cands, win2=20)
    interior = dist[10:45]
    assert np.ptp(interior) < 0.5
    assert threshold > 0


def test_a_perfectly_constant_f0_makes_the_profile_nan():
    """Reproduces the reference's IEEE behaviour rather than papering over it.

    Every ydist is 0, so the y weighting divides by zero; ``0 * inf`` then makes
    the whole profile NaN.  NaN fails every ``>`` test downstream, which leaves
    a single partition — the observable effect on a constant contour.
    """
    cands = _candidates((i, 150.0) for i in range(60))
    dist, _ = distance_profile(cands, win2=20)
    assert np.isnan(dist[10:45]).all()
    assert partition_bounds(dist, np.float32(0.5)) == [0, 60]


def test_distance_profile_peaks_at_a_step():
    cands = _candidates((i, 120.0 if i < 30 else 180.0) for i in range(60))
    dist, threshold = distance_profile(cands, win2=20)
    assert dist[25:35].max() == dist.max()
    assert dist.max() > threshold


def test_distance_is_minus_one_where_a_side_is_empty():
    cands = _candidates((i, 0.0 if i < 30 else 150.0) for i in range(60))
    dist, _ = distance_profile(cands, win2=20)
    assert dist[0] == -1.0


def test_partition_bounds_without_any_peak_gives_one_partition():
    dist = np.full(50, -1.0, dtype=np.float32)
    assert partition_bounds(dist, np.float32(0.5)) == [0, 50]


def test_partition_bounds_cut_at_the_peak_not_at_the_crossing():
    dist = np.zeros(20, dtype=np.float32)
    dist[5:10] = [0.6, 0.9, 1.5, 0.8, 0.7]      # peak at index 7
    bounds = partition_bounds(dist, np.float32(0.5))
    assert bounds == [0, 7, 20]


def test_partition_bounds_closes_an_open_region_at_the_end():
    dist = np.zeros(10, dtype=np.float32)
    dist[7:] = [0.8, 1.2, 1.1]                  # still above threshold at the end
    assert partition_bounds(dist, np.float32(0.5)) == [0, 8, 10]


def test_merge_averages_targets_that_are_close_and_similar():
    merged = _merge_close([Target(10.0, 150.0, 4), Target(12.0, 152.0, 6)],
                          mind=5.0, minr=0.05)
    assert len(merged) == 1
    assert merged[0] == Target(11.0, 151.0, 10)


def test_merge_keeps_the_heavier_target_when_f0_differs():
    merged = _merge_close([Target(10.0, 100.0, 4), Target(12.0, 180.0, 9)],
                          mind=5.0, minr=0.05)
    assert merged == [Target(12.0, 180.0, 9)]


def test_merge_keeps_the_running_target_on_a_weight_tie():
    merged = _merge_close([Target(10.0, 100.0, 5), Target(12.0, 180.0, 5)],
                          mind=5.0, minr=0.05)
    assert merged == [Target(10.0, 100.0, 5)]


def test_merge_leaves_distant_targets_alone():
    targets = [Target(10.0, 150.0, 4), Target(40.0, 152.0, 6)]
    assert _merge_close(targets, mind=5.0, minr=0.05) == targets


def test_no_valid_candidate_yields_the_degenerate_target():
    """The reference emits a single (0, 0) anchor rather than nothing."""
    cands = _candidates((0.0, 0.0) for _ in range(50))
    assert reduce_candidates(cands, MomelParameters()) == [Target(0.0, 0.0, 0)]


def test_empty_input_yields_the_degenerate_target():
    assert reduce_candidates([], MomelParameters()) == [Target(0.0, 0.0, 0)]


def test_targets_come_out_in_increasing_time():
    cands = _candidates((i + 0.5, 120.0 if i < 40 else 180.0) for i in range(80))
    targets = reduce_candidates(cands, MomelParameters())
    xs = [t.x for t in targets]
    assert xs == sorted(xs)
