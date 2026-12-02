"""Tolerance policy for comparisons against the reference.

The numbers here are not arbitrary; each is tied to a measured deviation of
the reference against itself or against pyMOMEL.

1. The oracle prints anchors with ``%g`` — 6 significant digits.  Both sides are
   rounded through that format before comparing, so "exact" means *identical as
   printed*, and no tolerance finer than ~1e-6 relative can even be observed.

2. Four cases are architecture-sensitive: the plugin's own C source, recompiled
   on this x86-64 host, disagrees with the shipped i386 binary on them (and on
   seven more where pyMOMEL agrees with the binary).  Requiring bit-agreement
   there would demand emulating x87 80-bit registers, not implementing MOMEL.
   Those cases get a tolerance sized to the divergence the reference shows
   against itself.
"""

#: Cases where pyMOMEL reproduces the i386 oracle exactly, as printed.
#: Everything not listed as architecture-sensitive belongs here.
EXACT_TOLERANCE_MS = 0.0
EXACT_TOLERANCE_HZ = 0.0

#: Cases where the reference is not reproducible across FP architectures.
#: Value: (max time error in ms, max absolute F0 error in Hz).
ARCH_SENSITIVE = {
    # last-digit-of-%g differences in the extrapolated boundary target
    "rise_fall": (0.0, 2e-3),
    "fall_then_silence": (0.0, 2e-3),
    # one ±1σ trimming decision flips on the final partition
    "microprosody": (10.0, 0.3),
}

#: Documented, unresolved divergence (see the README).
#: 6000 frames: the candidate regression uses absolute frame indices, so its
#: normal equations lose conditioning as the contour grows.  The i386 binary,
#: the same source rebuilt for x86-64, and pyMOMEL each produce a different
#: anchor count (53 / 55 / 54).
UNRESOLVED = {"very_long"}

#: Number of leading anchors that remain stable even in the unresolved case.
UNRESOLVED_STABLE_PREFIX = 10
