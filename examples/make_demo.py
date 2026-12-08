"""Make a SYNTHETIC demo dataset so the scorecard can be tried before real data is plugged in.

Writes examples/demo_data/truth.csv and examples/demo_data/audio/*.wav.
Nothing here is real field data: the audio is simulated harmonic "rotor" tones,
wind rumble, a generator and a passing vehicle.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scorecard.io import write_wav  # noqa: E402

SR = 8000
FLOOR = 0.01
rng = np.random.default_rng(7)
OUT = Path(__file__).resolve().parent / "demo_data"
(OUT / "audio").mkdir(parents=True, exist_ok=True)


def shaped_noise(n, fc, hp=0.0):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    g = 1 / np.sqrt(1 + (f / fc) ** 2)
    if hp:
        g *= (f / hp) / np.sqrt(1 + (f / hp) ** 2)
    x = np.fft.irfft(X * g, n)
    return x / x.std()


def wind_rms(w):
    return 0.0035 * w ** 2


def wind_noise(n, w):
    t = np.arange(n) / SR
    gust = 1 + 0.5 * np.sin(2 * np.pi * 0.07 * t + rng.uniform(0, 6)) + 0.3 * np.sin(2 * np.pi * 0.23 * t)
    return wind_rms(w) * shaped_noise(n, 40) * gust / np.sqrt(np.mean(gust ** 2))


def drone_rms(r):
    return 0.25 * (10 / np.maximum(r, 5)) * np.exp(-0.002 * r)


def drone_signal(t, f0):
    f = f0 * (1 + 0.02 * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 6)))
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = sum((h ** -0.7) * np.sin(h * ph + rng.uniform(0, 6)) for h in range(1, 13))
    x = x / x.std() + 0.3 * shaped_noise(len(t), 3000, hp=500)
    return x / x.std()


def snr_db(r, w):
    return 20 * np.log10(drone_rms(r) / np.sqrt(FLOOR ** 2 + wind_rms(w) ** 2))


rows = []


def save(rec, x, segs, wind, site, date):
    write_wav(OUT / "audio" / f"{rec}.wav", x, SR)
    for s in segs:
        rows.append(dict(recording_id=rec, audio_file=f"audio/{rec}.wav", wind_mps=wind, site=site, date=date, **s))


# Inbound/outbound passes: straight line past the sensor at 15 m/s, 25 m offset
for i, w in enumerate([1.5, 1.5, 4.5, 4.5, 8.0, 8.0]):
    rec, dur = f"IN{i + 1:02d}", 60
    n = dur * SR
    t = np.arange(n) / SR
    x_pos = -450 + 15 * t
    r = np.sqrt(x_pos ** 2 + 25 ** 2)
    sig = drone_rms(r) * drone_signal(t, rng.uniform(170, 230))
    audio = sig + wind_noise(n, w) + FLOOR * rng.standard_normal(n)
    segs = []
    for a in range(0, dur, 2):
        rm = float(np.sqrt((-450 + 15 * (a + 1)) ** 2 + 25 ** 2))
        segs.append(dict(t_start_s=a, t_end_s=a + 2, drone_present=1, pass_id=1, range_m=round(rm, 1),
                         snr_db=round(float(snr_db(rm, w)), 1), drone_model="sim-quad"))
    save(rec, audio, segs, w, "SimRange", f"2026-10-{10 + i:02d}")

# Hovers at a fixed range, with a quiet lead-in
for i, (rm, w) in enumerate([(60, 2.0), (120, 7.0), (200, 2.0), (350, 7.0)]):
    rec, dur = f"HV{i + 1:02d}", 40
    n = dur * SR
    t = np.arange(n) / SR
    on = (t >= 10).astype(float)
    audio = on * drone_rms(rm) * drone_signal(t, rng.uniform(170, 230)) + wind_noise(n, w) + FLOOR * rng.standard_normal(n)
    segs = [dict(t_start_s=0, t_end_s=10, drone_present=0),
            dict(t_start_s=10, t_end_s=40, drone_present=1, pass_id=1, range_m=rm,
                 snr_db=round(float(snr_db(rm, w)), 1), drone_model="sim-quad")]
    save(rec, audio, segs, w, "SimRange", f"2026-10-{20 + i:02d}")

# Background only, some with confusers
for i, w in enumerate([1.0, 2.0, 4.0, 5.0, 7.0, 9.0, 2.0, 3.0]):
    rec, dur = f"ND{i + 1:02d}", 60
    n = dur * SR
    t = np.arange(n) / SR
    audio = wind_noise(n, w) + FLOOR * rng.standard_normal(n)
    note = "background"
    if i == 6:   # diesel generator: tonal, harmonics of 120 Hz
        g = sum((h ** -0.8) * np.sin(2 * np.pi * 120 * h * t + rng.uniform(0, 6)) for h in range(1, 15))
        audio += 0.006 * g / g.std() * ((t > 20) & (t < 45))
        note = "generator 20-45 s"
    if i == 7:   # vehicle drive-by
        env = np.exp(-0.5 * ((t - 30) / 5) ** 2)
        audio += 0.08 * env * shaped_noise(n, 400)
        note = "vehicle drive-by at 30 s"
    save(rec, audio, [dict(t_start_s=0, t_end_s=dur, drone_present=0, notes=note)], w, "SimRange", f"2026-11-{1 + i:02d}")

df = pd.DataFrame(rows)
cols = ["recording_id", "audio_file", "t_start_s", "t_end_s", "drone_present", "pass_id", "range_m",
        "wind_mps", "snr_db", "drone_model", "site", "date", "notes"]
df.reindex(columns=cols).to_csv(OUT / "truth.csv", index=False)
print(f"wrote {df.recording_id.nunique()} recordings, {len(df)} truth segments to {OUT}")
