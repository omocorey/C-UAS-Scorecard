"""DEMO adapter: a simple rotor-harmonic detector (no machine learning).

Stands in for the design team's CNN so the scorecard can be tried end to end.
It looks for a comb of harmonics (blade-pass tone 150-260 Hz) in each 1 s window.
"""
import numpy as np

NAME = "Demo: harmonic-comb detector"
DEFAULT_THRESHOLD = 0.5
WINDOW_S, HOP_S = 1.0, 0.5
TRAINING_RECORDINGS: list[str] = []   # tuned on nothing from the test set

_F0 = np.arange(150, 261)
_H = np.arange(2, 11)


def predict(waveform, sample_rate):
    win, hop = int(WINDOW_S * sample_rate), int(HOP_S * sample_rate)
    nfft = win
    freqs = np.fft.rfftfreq(nfft, 1 / sample_rate)
    df = freqs[1]
    band = (freqs > 250) & (freqs < min(3500, sample_rate / 2 - 100))
    idx = np.clip(np.round(np.outer(_F0, _H) / df).astype(int), 0, len(freqs) - 1)
    taper = np.hanning(win)
    scores = []
    for i in range(0, len(waveform) - win + 1, hop):
        P = np.abs(np.fft.rfft(waveform[i:i + win] * taper, nfft)) ** 2 + 1e-12
        L = 10 * np.log10(P)
        Lmax = np.maximum.reduce([np.roll(L, k) for k in (-2, -1, 0, 1, 2)])  # tolerate small pitch wobble
        sal = Lmax[idx].mean(axis=1) - np.median(L[band])
        best = sal.max()
        scores.append(1 / (1 + np.exp(-(best - 12.0) / 1.5)))
    return np.array(scores)
