import numpy as np
import pytest

from momel.segments import (Segment, extract_bounds, momel_segmented,
                            read_segments, sounding_segments)


def test_extract_bounds_rounds_the_way_the_reference_does():
    """ceiling(start/step) .. floor(end/step), 1-based, as Praat matrix columns."""
    seg = Segment(0.71395, 1.75395)
    # 1-based 72..175  ->  0-based slice [71, 175)
    assert extract_bounds(seg, n_frames=853) == (71, 175)


def test_extract_bounds_clamped_to_the_first_frame():
    assert extract_bounds(Segment(0.0, 1.0), n_frames=200)[0] == 0


def test_extract_bounds_clamped_to_the_last_frame():
    assert extract_bounds(Segment(0.0, 99.0), n_frames=200)[1] == 200


def test_sounding_segments_filters_by_label():
    segs = [Segment(0, 1, "#"), Segment(1, 2, "sound"), Segment(2, 3, "#")]
    assert sounding_segments(segs) == [Segment(1, 2, "sound")]


def test_read_segments(tmp_path):
    path = tmp_path / "segments.txt"
    path.write_text("0 0.5 #\n0.5 1.5 sound\n")
    assert read_segments(path) == [Segment(0.0, 0.5, "#"), Segment(0.5, 1.5, "sound")]


def _arch(n, base=140.0, amp=40.0):
    return base + amp * np.sin(np.linspace(0, np.pi, n))


def test_anchor_times_are_offset_by_the_segment_onset():
    f0 = np.zeros(600)
    f0[300:500] = _arch(200)
    segs = [Segment(0.0, 3.0, "#"), Segment(3.0, 5.0, "sound")]
    result = momel_segmented(f0, segs, duration=6.0)
    assert result.times.size
    assert (result.times >= 0.0).all()
    # every anchor belongs to the second half of the recording
    assert result.times.min() > 2.0


def test_f0_is_clipped_to_the_pitch_range():
    f0 = np.zeros(400)
    f0[100:300] = _arch(200, base=600.0, amp=140.0)     # peaks above 700
    segs = [Segment(1.0, 3.0, "sound")]
    result = momel_segmented(f0, segs, duration=4.0, f0_floor=60.0, f0_ceiling=300.0)
    assert (result.f0 <= 300.0).all()
    assert (result.f0 >= 60.0).all()


def test_times_are_clipped_to_the_recording():
    """Boundary anchors extrapolate outside the extract; the reference clips."""
    f0 = np.zeros(300)
    f0[10:290] = _arch(280)
    segs = [Segment(0.0, 3.0, "sound")]
    result = momel_segmented(f0, segs, duration=3.0)
    assert (result.times >= 0.0).all()
    assert (result.times <= 3.0).all()


def test_silent_segments_are_skipped():
    f0 = np.zeros(400)
    f0[50:350] = _arch(300)
    labelled = momel_segmented(f0, [Segment(0.0, 4.0, "sound")], duration=4.0)
    ignored = momel_segmented(f0, [Segment(0.0, 4.0, "#")], duration=4.0)
    assert labelled.times.size > 0
    assert ignored.times.size == 0


def test_inverted_segment_produces_nothing():
    f0 = _arch(300)
    assert momel_segmented(f0, [Segment(2.0, 1.0, "sound")], duration=3.0).times.size == 0


def test_zero_length_segment_still_yields_one_frame():
    """ceiling(t/step) == floor(t/step) leaves a single column, and the
    reference does analyse it — producing its degenerate (0, 0) anchor."""
    f0 = _arch(300)
    result = momel_segmented(f0, [Segment(1.0, 1.0, "sound")], duration=3.0)
    assert result.f0.tolist() == [60.0]      # 0 Hz, clipped up to the floor


def test_each_segment_is_analysed_independently():
    """Two identical stretches give the same anchors, shifted in time.

    Both are kept away from the recording edges so that no anchor is clipped,
    which would mask the property under test.
    """
    piece = _arch(200)
    f0 = np.zeros(1600)
    f0[400:600] = piece
    f0[1000:1200] = piece
    duration = 16.0
    first = momel_segmented(f0, [Segment(4.0, 6.0, "sound")], duration=duration)
    second = momel_segmented(f0, [Segment(10.0, 12.0, "sound")], duration=duration)
    assert len(first.times) == len(second.times)
    np.testing.assert_allclose(second.times - 6.0, first.times, atol=1e-9)
    np.testing.assert_allclose(second.f0, first.f0, rtol=1e-12)


def test_frame_indices_restart_in_every_extract():
    """A late segment must not be penalised by its absolute position.

    This is what makes the segmented pipeline immune to the conditioning
    problem that shows up on a long single contour.
    """
    piece = _arch(200)
    early = np.zeros(6000)
    early[400:600] = piece
    late = np.zeros(6000)
    late[5400:5600] = piece

    a = momel_segmented(early, [Segment(4.0, 6.0, "sound")], duration=60.0)
    b = momel_segmented(late, [Segment(54.0, 56.0, "sound")], duration=60.0)
    assert len(a.times) == len(b.times)
    np.testing.assert_allclose(b.times - 50.0, a.times, atol=1e-9)
    np.testing.assert_allclose(b.f0, a.f0, rtol=1e-12)


def test_anchors_come_out_in_time_order_when_extrapolations_cross():
    """Two extracts either side of a short pause project boundary anchors into
    it, and those can cross: the anchor the *second* extract projects backwards
    may precede the one the *first* projects forwards.

    The reference collects anchors into a Praat PitchTier, which keeps its
    points ordered, so the merged output must be sorted — not left in the order
    the extracts were analysed.  Verified against the plugin pipeline running
    under Praat on synthesised speech.
    """
    n = 600
    u = np.linspace(0, 1, 200)
    f0 = np.zeros(n)
    f0[50:250] = 130 + 60 * np.sin(np.pi * u ** 0.5)      # pico temprano
    f0[310:510] = 130 + 60 * np.sin(np.pi * u ** 2.0)     # pico tardío
    segments = [Segment(0.5, 2.5, "sound"), Segment(3.1, 5.1, "sound")]

    merged = momel_segmented(f0, segments, duration=6.0)
    assert list(merged.times) == sorted(merged.times)

    # ...and the case really does cross, otherwise the assertion above is vacuous
    per_segment = []
    for seg in segments:
        per_segment += list(momel_segmented(f0, [seg], duration=6.0).times)
    assert per_segment != sorted(per_segment)
    assert sorted(per_segment) == list(merged.times)


def test_anchor_frame_units_stay_consistent_with_times():
    f0 = np.zeros(600)
    f0[50:250] = _arch(200)
    f0[310:510] = _arch(200)
    result = momel_segmented(f0, [Segment(0.5, 2.5, "sound"), Segment(3.1, 5.1, "sound")],
                             duration=6.0)
    np.testing.assert_allclose([t.x * 0.01 for t in result.targets], result.times, atol=1e-12)
    np.testing.assert_allclose([t.y for t in result.targets], result.f0, atol=1e-12)
