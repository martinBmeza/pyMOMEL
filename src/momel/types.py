"""Parameter and result types for MOMEL.

Units follow the reference implementation: internally everything is measured in
*frames* of a uniform 10 ms grid; only the public API converts to seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

#: Frame step assumed by the reference implementation (``PAS_TRAME``), in ms.
FRAME_STEP_MS = 10.0

#: Voicing threshold hard-coded in the reference (``SEUILV``), in Hz.
VOICING_THRESHOLD_HZ = 50.0

#: Number of standard deviations kept when trimming a partition (``FSIGMA``).
SIGMA_FACTOR = 1.0

#: Distance, in frames, from a voicing edge beyond which a boundary target is
#: created (``HALO_BORNE_TRAME``).
BOUNDARY_HALO_FRAMES = 4

#: Relative height above both neighbours that defines a glitch (``RAPP_GLITCH``).
GLITCH_RATIO = 0.05


@dataclass(frozen=True)
class MomelParameters:
    """The seven command-line parameters of the reference program.

    Defaults are the ones the Praat plugin puts in its forms
    (``30 60 750 1.04 20 5 0.05``).
    """

    win1: int = 30
    """Length of the ``cible`` analysis window, in frames (300 ms)."""

    lo: float = 60.0
    """Lower bound for an accepted candidate, in Hz (``hzinf``)."""

    hi: float = 750.0
    """Upper bound for an accepted candidate, in Hz (``hzsup``)."""

    maxerr: float = 1.04
    """Largest tolerated estimated/measured F0 ratio (``maxec``)."""

    win2: int = 20
    """Length of the ``reduc`` window, in frames (200 ms)."""

    mind: float = 5.0
    """Minimum distance between two targets, in frames (``seuildiff_x``)."""

    minr: float = 0.05
    """Minimum relative F0 difference between two targets (``seuilrapp_y``)."""

    eliminate_glitches: bool = False
    """Run the glitch-removal pre-pass.

    ``False`` reproduces ``momel_linux`` / ``momel_win.exe`` / ``momel_osx_ppc``,
    which do not contain that code.  ``True`` reproduces ``momel_osx_intel`` and
    the C source shipped in the plugin.
    """

    def validate(self) -> None:
        if not self.hi > self.lo:
            raise ValueError(f"hi must exceed lo (got lo={self.lo}, hi={self.hi})")
        if self.win1 <= 0:
            raise ValueError(f"win1 must be positive (got {self.win1})")
        if self.minr <= 0.0:
            raise ValueError(f"minr must be positive (got {self.minr})")

    def as_argv(self) -> list[str]:
        """The parameters as the reference binary's command line."""
        return [str(self.win1), str(self.lo), str(self.hi), str(self.maxerr),
                str(self.win2), str(self.mind), str(self.minr)]


class Candidate(NamedTuple):
    """One per input frame; ``(0.0, 0.0)`` means "no candidate here"."""

    x: float
    """Frame position of the parabola's vertex (fractional)."""
    y: float
    """F0 of the vertex, in Hz."""


class Target(NamedTuple):
    """A reduced target (anchor point) with the weight used to arbitrate merges."""

    x: float
    """Frame position (fractional; may be negative for a left boundary target)."""
    y: float
    """F0 in Hz."""
    weight: int
    """Number of candidates the target summarises (``p`` in the reference)."""


class MomelResult(NamedTuple):
    """Output of :func:`momel.core.momel`."""

    times: object
    """Anchor times in seconds (numpy array of float)."""
    f0: object
    """Anchor F0 in Hz (numpy array of float)."""
    targets: list
    """The same anchors as :class:`Target` records, in frame units."""
