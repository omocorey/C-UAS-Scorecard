"""DEMO adapter: a naive loudness detector, used as a stand-in "baseline".

It alarms when 150-2000 Hz energy is high, so wind and vehicles fool it.
It also declares that one test recording (IN01) was in its training set, to show
the leakage check (H1) catching it.
"""
import numpy as np

NAME = "Demo: loudness baseline"
DEFAULT_THRESHOLD = 0.5
WINDOW_S, HOP_S = 1.0, 0.5
TRAINING_RECORDINGS = ["IN01", "OLD_CLIP_017"]


def predict(waveform, sample_rate):
    win, hop = int(WINDOW_S * sample_rate), int(HOP_S * sample_rate)
    freqs = np.fft.rfftfreq(win, 1 / sample_rate)
    band = (freqs > 150) & (freqs < 2000)
    out = []
    for i in range(0, len(waveform) - win + 1, hop):
        P = np.abs(np.fft.rfft(waveform[i:i + win])) ** 2
        db = 10 * np.log10(P[band].sum() + 1e-12)
        out.append(1 / (1 + np.exp(-(db - 22.0) / 2.0)))
    return np.array(out)
