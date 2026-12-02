"""The plugin's default pipeline: MOMEL applied per pause-separated extract.

``calculate_momel_targets_extracts.praat`` does not hand the whole contour to
MOMEL.  It splits the recording at silences, runs the algorithm once per
sounding stretch, and reassembles the anchors into a single PitchTier.  The
plugin's own manual calls this the default method, and Hirst et al. (2007)
report it as a systematic improvement on treating the contour as one block.

Two things fall out of that design and both matter:

* frame indices restart at 0 in every extract, which keeps the candidate
  regression well conditioned no matter how long the recording is;
* anchors are post-processed — F0 clipped to the pitch range, times shifted by
  the extract's onset and clipped to the recording — so an anchor pinned at
  exactly the floor/ceiling, or several anchors stacked at t=0, are expected
  outputs rather than bugs.

The silence segmentation itself is Praat's, not MOMEL's; it is an *input* here.
"""

from __future__ import annotations

import math
from typing import Iterable, NamedTuple, Sequence

import numpy as np

from .core import momel_frames
from .types import FRAME_STEP_MS, MomelParameters, MomelResult, Target


class Segment(NamedTuple):
    """A labelled interval of the recording, in seconds."""

    start: float
    end: float
    label: str = "sound"


def extract_bounds(segment: Segment, n_frames: int,
                   frame_step_s: float = FRAME_STEP_MS / 1000.0) -> tuple[int, int]:
    """Frame range of a segment as a 0-based half-open slice.

    The reference computes 1-based Praat matrix columns
    ``ceiling(start/step) … floor(end/step)``, clamped to the matrix, and that
    rounding is reproduced rather than recentred: it is what decides which
    frames a given extract sees.
    """
    first = max(1, math.ceil(segment.start / frame_step_s))
    last = min(n_frames, math.floor(segment.end / frame_step_s))
    return first - 1, last


def sounding_segments(segments: Iterable[Segment], sound_label: str = "sound") -> list[Segment]:
    """Keep the intervals the silence detector labelled as speech."""
    return [s for s in segments if s.label == sound_label]


def momel_segmented(f0, segments: Sequence[Segment],
                    params: MomelParameters | None = None,
                    duration: float | None = None,
                    frame_step_s: float = FRAME_STEP_MS / 1000.0,
                    f0_floor: float = 60.0,
                    f0_ceiling: float = 750.0,
                    sound_label: str = "sound") -> MomelResult:
    """Run MOMEL once per sounding segment and merge the anchors.

    Parameters
    ----------
    f0:
        The whole recording's F0, one value per frame, unvoiced as NaN or 0.
    segments:
        Intervals from the silence segmentation.  Those labelled ``sound_label``
        are analysed; the rest are skipped.
    duration:
        Recording length in seconds, used to clip anchor times.  Defaults to
        ``len(f0) * frame_step_s``.
    f0_floor, f0_ceiling:
        Anchors outside this band are clipped to it, as the reference does.

    Returns
    -------
    MomelResult
        Anchor times in seconds over the whole recording.  ``targets`` carries
        the same anchors in frame units of the *recording* (not of the extract).
    """
    params = params or MomelParameters()
    params.validate()

    values = np.asarray(f0, dtype=np.float64).ravel()
    values = np.where(np.isnan(values) | (values < 0.0), 0.0, values).astype(np.float32)
    n_frames = int(values.size)
    if duration is None:
        duration = n_frames * frame_step_s

    times: list[float] = []
    freqs: list[float] = []
    targets: list[Target] = []

    for segment in sounding_segments(segments, sound_label):
        start_i, stop_i = extract_bounds(segment, n_frames, frame_step_s)
        if stop_i <= start_i:
            continue

        for target in momel_frames(values[start_i:stop_i], params):
            f0_hz = min(max(target.y, f0_floor), f0_ceiling)
            t = target.x * frame_step_s + segment.start
            t = min(max(t, 0.0), duration)
            times.append(t)
            freqs.append(f0_hz)
            targets.append(Target(t / frame_step_s, f0_hz, target.weight))

    # The reference collects anchors into a PitchTier, which keeps its points in
    # time order.  Extracts are analysed in order but their extrapolated
    # boundary anchors can cross: the anchor a segment projects backwards into
    # the preceding pause may precede the one the previous segment projects
    # forwards.  A stable sort matches insertion into the tier, and leaves
    # anchors that land on the same instant in the order they were produced.
    order = sorted(range(len(times)), key=times.__getitem__)
    times = [times[i] for i in order]
    freqs = [freqs[i] for i in order]
    targets = [targets[i] for i in order]

    return MomelResult(np.array(times, dtype=np.float64),
                       np.array(freqs, dtype=np.float64),
                       targets)


def segment_by_silence(sound, min_f0: float = 60.0,
                       frame_step_s: float = FRAME_STEP_MS / 1000.0,
                       silence_threshold_db: float = -25.0,
                       min_silent_interval_s: float = 0.25,
                       min_sounding_interval_s: float = 0.05,
                       silence_label: str = "#",
                       sound_label: str = "sound") -> list[Segment]:
    """Silence segmentation, delegated to Praat through parselmouth.

    The plugin calls Praat's ``To TextGrid (silences)``; that algorithm is
    Praat's, not MOMEL's, so it is delegated rather than reimplemented.  The
    defaults are the plugin's own (``-25 dB / 0.25 s / 0.05 s``).

    Verified against the pinned Praat 6.4.30 on the four plugin recordings: the
    interval boundaries are identical, even though parselmouth embeds Praat
    6.1.38.

    ``sound`` may be a path or a ``parselmouth.Sound``.
    """
    try:
        import parselmouth
        from parselmouth.praat import call
    except ImportError as exc:      # pragma: no cover - depends on environment
        raise ImportError(
            "segment_by_silence needs praat-parselmouth; install it, or supply "
            "the segmentation yourself and call momel_segmented directly."
        ) from exc

    if not isinstance(sound, parselmouth.Sound):
        sound = parselmouth.Sound(str(sound))

    grid = call(sound, "To TextGrid (silences)", min_f0, frame_step_s,
                silence_threshold_db, min_silent_interval_s,
                min_sounding_interval_s, silence_label, sound_label)

    n = int(call(grid, "Get number of intervals", 1))
    return [Segment(float(call(grid, "Get start point", 1, i)),
                    float(call(grid, "Get end point", 1, i)),
                    str(call(grid, "Get label of interval", 1, i)))
            for i in range(1, n + 1)]


def momel_from_sound(sound, params: MomelParameters | None = None,
                     f0_floor: float = 60.0, f0_ceiling: float = 750.0,
                     frame_step_s: float = FRAME_STEP_MS / 1000.0) -> MomelResult:
    """End-to-end convenience: audio → pitch → silence split → anchors.

    Reproduces what ``calculate_momel_targets_extracts.praat`` does to a
    recording, with pitch extraction and silence detection delegated to Praat
    via parselmouth.

    Caveat on equivalence: the anchors are only as reproducible as the pitch
    track feeding them, and Praat's pitch values shift slightly between
    versions (~0.002 Hz between 6.1.38 and 6.4.30 on the plugin's recordings).
    For a controlled comparison, extract F0 once and call
    :func:`momel_segmented` with it.
    """
    import parselmouth

    if not isinstance(sound, parselmouth.Sound):
        sound = parselmouth.Sound(str(sound))

    pitch = sound.to_pitch(time_step=frame_step_s,
                           pitch_floor=f0_floor, pitch_ceiling=f0_ceiling)
    f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    segments = segment_by_silence(sound, min_f0=f0_floor, frame_step_s=frame_step_s)
    return momel_segmented(f0, segments, params, duration=sound.duration,
                           frame_step_s=frame_step_s,
                           f0_floor=f0_floor, f0_ceiling=f0_ceiling)


def read_segments(path) -> list[Segment]:
    """Load a segmentation dumped by ``reference/praat/dump_context.praat``.

    Format: one interval per line, ``<start> <end> <label>``.
    """
    out: list[Segment] = []
    with open(path) as handle:
        for line in handle:
            fields = line.split()
            if len(fields) < 2:
                continue
            label = fields[2] if len(fields) > 2 else ""
            out.append(Segment(float(fields[0]), float(fields[1]), label))
    return out
