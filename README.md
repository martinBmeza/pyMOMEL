# pyMOMEL

pyMOMEL is a Python implementation of MOMEL [1], as implemented in the C program of Daniel Hirst's *momel-intsint* plugin for Praat [2].
MOMEL models the macroprosodic component of an F0 contour as a quadratic spline through a sequence of target points.
The plugin computes these targets with a precompiled binary, called from Praat scripts.
pyMOMEL reproduces the output of that binary without Praat or the plugin at runtime, and depends only on NumPy.

## Installation

```bash
pip install git+https://github.com/martinBmeza/pyMOMEL
```

It requires Python 3.9 or later.

## Usage

The input is an F0 contour on a uniform 10 ms grid, the only frame step that the reference program accepts.
Unvoiced frames are given as NaN or 0.

```python
import numpy as np
from momel import momel
from momel.spline import quadratic_spline

times = np.arange(len(f0)) * 0.01   # f0 in Hz, one value every 10 ms
result = momel(times, f0)
result.times, result.f0             # target times (s) and F0 values (Hz)
curve = quadratic_spline(result.times, result.f0, times)
```

The default parameters are those of the plugin (`win1=30, lo=60, hi=750, maxerr=1.04, win2=20, mind=5, minr=0.05`), and can be changed through `MomelParameters`.
Targets at the edges are extrapolated, so they can fall outside the signal; the plugin scripts clip them afterwards, while `momel` does not.
The C source of the plugin includes a pre-pass that removes glitches, but the Linux and Windows binaries do not.
Hence, it is off by default (`eliminate_glitches=False`).
The spline is not computed by the reference program, and `quadratic_spline` was not compared against the plugin.

The plugin's default command, *Calculate Momel*, splits the recording at pauses and analyzes each extract separately.
`momel_from_sound("recording.wav")` reproduces it, with pitch extraction and silence detection delegated to Praat through `praat-parselmouth`.
Since Praat's pitch estimate changes slightly across versions, this path is validated only from a fixed F0 and segmentation (`momel_segmented`).

## Validation

The reference is the Linux binary of the plugin (`momel_linux`, 32-bit i386) from `Momel-Intsint.zip` [3].
The binary prints targets with 6 significant digits, and both outputs are compared after the same formatting.
That is, a case is exact when both give the same targets as printed.
Both implementations receive the same F0, so the differences come only from MOMEL.

On a bank of 33 synthetic contours (218 targets), which covers voicing boundaries and pathological inputs, pyMOMEL reproduces the binary exactly in 29 cases.
The C source of the plugin, compiled on x86-64, does so in only 22.
The binary uses the 80-bit x87 arithmetic of i386, so the reference itself is not reproducible across floating-point architectures.
In three of the four remaining cases, the targets differ by at most 8.9 ms and 0.26 Hz.
The fourth is a 60 s contour, where the regression over absolute frame indices is ill-conditioned: the binary, the recompiled source and pyMOMEL give 53, 55 and 54 targets, and only the first 10 agree.

On the four recordings shipped with the plugin, processed as a single contour, pyMOMEL gives the same number of targets as the binary in three of them.
The largest differences are 2.6 ms and 0.75 Hz, the same as those of the recompiled source.
On the fourth recording, pyMOMEL gives one more target.
There, two candidates of a partition lie exactly at one standard deviation from the mean, and the last bit of the variance decides whether they are removed.
With the default command of the plugin, run end to end by Praat 6.4.30, pyMOMEL matches the recompiled source target by target in every extract of the four recordings.
Against the binary, two recordings differ by one target, due to the same tie.

## Reproducing the validation

The plugin declares no license, only a CNRS copyright in its C source.
Hence, it is not distributed here, and no code from it was copied or translated.
It is used only as an oracle in the tests, which are skipped when it is missing.

1. Download `Momel-Intsint.zip` from [3] (the page requires a browser), save it as `reference/plugin/original.zip`, extract it into `reference/plugin/extracted/` and check the hashes:

   ```bash
   cd reference/plugin
   grep original.zip SHA256SUMS | sha256sum -c
   cd extracted && grep -v original.zip ../SHA256SUMS | sha256sum -c --quiet
   ```

2. Only for the end-to-end tests of the default command: save the Praat 6.4.30 *barren* binary for Linux [4] as `reference/praat/praat6430_barren` (SHA-256 `1bcfee0217d76625019ac4cb2fd6f6af2798777b120b522d72d00c46b0c1cf9c`).

3. Run the tests:

   ```bash
   pip install -e ".[dev]"
   python -m pytest tests -q                 # 224 tests
   python -m pytest tests -q -m "not slow"   # without the Praat end-to-end tests
   python tools/build_regression.py          # regenerates the frozen outputs of the binary
   ```

The reference outputs on the synthetic bank are stored in `tests/regression/`, so those tests run without the plugin.

## Citation

```bibtex
@misc{pymomel,
  author = {Meza, Martin},
  title  = {{pyMOMEL}: A {Python} implementation of the {MOMEL} pitch stylization algorithm},
  note   = {Version 1.0.0},
  year   = {2026},
  url    = {https://github.com/martinBmeza/pyMOMEL}
}
```

Please also cite the algorithm [1] and the plugin [2].

## License

pyMOMEL is released under the MIT license.

## References

[1] D. Hirst and R. Espesser, "Automatic modelling of fundamental frequency using a quadratic spline function," *Travaux de l'Institut de Phonétique d'Aix*, vol. 15, 1993.

[2] D. Hirst, "A Praat plugin for Momel and INTSINT with improved algorithms for modelling and coding intonation," in *Proc. ICPhS XVI*, Saarbrücken, 2007.

[3] D. Hirst, *plugin momel-intsint*, https://www.researchgate.net/publication/342039069_plugin_momel-intsint. `Momel-Intsint.zip`, SHA-256 `f20029142c2199ae704507651b9a2aea48ecabc78868952f9dc57cb8c3496b39`.

[4] https://github.com/praat/praat/releases/download/v6.4.30/praat6430_linux-intel64-barren.tar.gz
