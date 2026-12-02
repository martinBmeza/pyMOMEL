"""Deterministic synthetic F0 contours used across the test suite.

Every contour is a float64 vector on the 10 ms grid, unvoiced frames = 0.
Randomness is seeded per case, so the whole bank is reproducible from this file
alone; nothing is read from disk.

Coverage follows the plan: the 22 shape/pathology families of Phase 5 plus the
voicing-boundary situations of Phase 9.
"""

from __future__ import annotations

import numpy as np

MS = 0.01  # frame step, seconds


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _sine(n, f0_mean, amp, cycles, phase=0.0):
    t = np.linspace(0.0, cycles * 2 * np.pi, n, endpoint=False)
    return f0_mean + amp * np.sin(t + phase)


# --- Phase 5: shape families -------------------------------------------------

def constant(n=300, hz=150.0):
    return np.full(n, float(hz))


def rise(n=300, lo=100.0, hi=200.0):
    return np.linspace(lo, hi, n)


def fall(n=300, hi=200.0, lo=100.0):
    return np.linspace(hi, lo, n)


def rise_fall(n=300, base=100.0, amp=80.0):
    return base + amp * np.sin(np.linspace(0, np.pi, n))


def fall_rise(n=300, base=180.0, amp=80.0):
    return base - amp * np.sin(np.linspace(0, np.pi, n))


def multiple_peaks(n=600, base=130.0, amp=45.0, peaks=4):
    return _sine(n, base, amp, peaks)


def multiple_valleys(n=600, base=130.0, amp=45.0, valleys=4):
    return _sine(n, base, amp, valleys, phase=np.pi)


def microprosody(n=400, base=140.0, amp=35.0, jitter=4.0, seed=11):
    slow = _sine(n, base, amp, 1.5)
    fast = jitter * np.sin(np.linspace(0, 40 * np.pi, n))
    return slow + fast + _rng(seed).normal(0.0, 1.0, n)


def voiced_unvoiced_voiced(n=400, gap=(150, 220)):
    out = _sine(n, 140.0, 40.0, 2.0)
    out[gap[0]:gap[1]] = 0.0
    return out


def initial_silence(n=400, silence=120):
    out = _sine(n, 140.0, 40.0, 1.5)
    out[:silence] = 0.0
    return out


def final_silence(n=400, silence=120):
    out = _sine(n, 140.0, 40.0, 1.5)
    out[-silence:] = 0.0
    return out


def internal_silences(n=700, seed=12):
    out = _sine(n, 145.0, 40.0, 3.0)
    for start, stop in ((120, 160), (330, 400), (540, 570)):
        out[start:stop] = 0.0
    return out


def abrupt_jump(n=400, low=110.0, high=190.0):
    out = np.full(n, low)
    out[n // 2:] = high
    return out


def very_short(n=12, hz=150.0):
    return np.full(n, float(hz))


def very_long(n=6000, base=140.0, amp=40.0):
    return _sine(n, base, amp, 25.0)


def single_voiced_segment(n=400, span=(180, 230), hz=160.0):
    out = np.zeros(n)
    out[span[0]:span[1]] = hz
    return out


def sparse(n=500, seed=13, keep=0.35):
    rng = _rng(seed)
    out = _sine(n, 140.0, 35.0, 2.0)
    out[rng.random(n) > keep] = 0.0
    return out


def outliers(n=400, seed=14, count=8):
    rng = _rng(seed)
    out = _sine(n, 140.0, 30.0, 2.0)
    idx = rng.choice(n, size=count, replace=False)
    out[idx] += rng.choice([-1.0, 1.0], size=count) * 120.0
    return np.clip(out, 0.0, None)


def octave_errors(n=400, seed=15, count=10):
    rng = _rng(seed)
    out = _sine(n, 150.0, 30.0, 2.0)
    idx = rng.choice(n, size=count, replace=False)
    out[idx] *= rng.choice([0.5, 2.0], size=count)
    return out


def low_range(n=400):
    return _sine(n, 85.0, 15.0, 2.0)


def high_range(n=400):
    return _sine(n, 320.0, 70.0, 2.0)


def all_unvoiced(n=200):
    return np.zeros(n)


def near_threshold(n=300):
    """Values straddling SEUILV (50 Hz), where "voiced" flips."""
    return np.linspace(40.0, 65.0, n)


def glitch_spikes(n=400, seed=16, count=6):
    """Isolated single-frame spikes: the input `eliminer_glitch` targets."""
    rng = _rng(seed)
    out = _sine(n, 140.0, 25.0, 2.0)
    idx = rng.choice(np.arange(5, n - 5), size=count, replace=False)
    out[idx] *= 1.35
    return out


# --- Phase 9: voicing-boundary situations ------------------------------------

def rise_then_silence(n=400, voiced=200):
    out = np.zeros(n)
    out[:voiced] = np.linspace(110.0, 190.0, voiced)
    return out


def silence_then_rise(n=400, silence=200):
    out = np.zeros(n)
    out[silence:] = np.linspace(110.0, 190.0, n - silence)
    return out


def fall_then_silence(n=400, voiced=200):
    out = np.zeros(n)
    out[:voiced] = np.linspace(190.0, 110.0, voiced)
    return out


def silence_then_fall(n=400, silence=200):
    out = np.zeros(n)
    out[silence:] = np.linspace(190.0, 110.0, n - silence)
    return out


def rise_silence_rise(n=600, seg=200, gap=80):
    out = np.zeros(n)
    out[:seg] = np.linspace(110.0, 175.0, seg)
    out[seg + gap:] = np.linspace(120.0, 185.0, n - seg - gap)
    return out


def fall_silence_rise(n=600, seg=200, gap=80):
    out = np.zeros(n)
    out[:seg] = np.linspace(185.0, 115.0, seg)
    out[seg + gap:] = np.linspace(115.0, 185.0, n - seg - gap)
    return out


def short_pause(n=500, gap=6):
    out = _sine(n, 145.0, 35.0, 2.0)
    out[250:250 + gap] = 0.0
    return out


def long_pause(n=700, gap=200):
    out = _sine(n, 145.0, 35.0, 2.0)
    out[250:250 + gap] = 0.0
    return out


def peak_inside_pause(n=500):
    """A target whose parabola vertex lands inside the silent stretch."""
    out = np.zeros(n)
    out[:200] = np.linspace(120.0, 178.0, 200)
    out[300:] = np.linspace(178.0, 120.0, n - 300)
    return out


#: Every case, keyed by the name used in test ids and regression directories.
CASES = {
    "constant": constant(),
    "rise": rise(),
    "fall": fall(),
    "rise_fall": rise_fall(),
    "fall_rise": fall_rise(),
    "multiple_peaks": multiple_peaks(),
    "multiple_valleys": multiple_valleys(),
    "microprosody": microprosody(),
    "voiced_unvoiced_voiced": voiced_unvoiced_voiced(),
    "initial_silence": initial_silence(),
    "final_silence": final_silence(),
    "internal_silences": internal_silences(),
    "abrupt_jump": abrupt_jump(),
    "very_short": very_short(),
    "very_long": very_long(),
    "single_voiced_segment": single_voiced_segment(),
    "sparse": sparse(),
    "outliers": outliers(),
    "octave_errors": octave_errors(),
    "low_range": low_range(),
    "high_range": high_range(),
    "all_unvoiced": all_unvoiced(),
    "near_threshold": near_threshold(),
    "glitch_spikes": glitch_spikes(),
    "rise_then_silence": rise_then_silence(),
    "silence_then_rise": silence_then_rise(),
    "fall_then_silence": fall_then_silence(),
    "silence_then_fall": silence_then_fall(),
    "rise_silence_rise": rise_silence_rise(),
    "fall_silence_rise": fall_silence_rise(),
    "short_pause": short_pause(),
    "long_pause": long_pause(),
    "peak_inside_pause": peak_inside_pause(),
}

#: Cases exercising voicing boundaries specifically (Phase 9).
BOUNDARY_CASES = [
    "rise_then_silence", "silence_then_rise", "fall_then_silence",
    "silence_then_fall", "rise_silence_rise", "fall_silence_rise",
    "short_pause", "long_pause", "peak_inside_pause",
    "initial_silence", "final_silence", "internal_silences",
    "voiced_unvoiced_voiced", "single_voiced_segment",
]
