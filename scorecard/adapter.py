"""Load a team's model through a small adapter file and run it on the test recordings.

An adapter is a .py file that defines:

    def predict(waveform, sample_rate):
        # waveform: 1-D numpy float32 array in [-1, 1] (mono); sample_rate: int
        # return EITHER a list of (t_start_s, t_end_s, score) tuples
        #        OR a 1-D array of scores, one per window, and set WINDOW_S / HOP_S below
        ...

Optional:
    NAME = "AY27 CNN v3"
    DEFAULT_THRESHOLD = 0.5          # the threshold the developer would field
    WINDOW_S, HOP_S = 1.0, 0.5       # needed only if predict returns a plain array of scores
    TRAINING_RECORDINGS = [...]      # recording_ids used to train or tune the model
    TRAINING_MANIFEST = "train.csv"  # or a CSV with recording_id (and site, date) columns
    def setup(): ...                 # load weights once before scoring starts
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from .io import DataError, clean_detections, read_wav


def load_adapter(path: str | Path) -> ModuleType:
    path = Path(path).resolve()
    if not path.exists():
        raise DataError(f"Model adapter {path} not found.")
    sys.path.insert(0, str(path.parent))  # let the adapter import files sitting next to it
    spec = importlib.util.spec_from_file_location(f"adapter_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    if not hasattr(mod, "predict"):
        raise DataError(f"{path.name} must define predict(waveform, sample_rate).")
    if hasattr(mod, "setup"):
        mod.setup()
    mod.__adapter_path__ = str(path)
    return mod


def _audio_path(rec: str, audio_file, audio_root: Path) -> Path:
    if audio_file is not None and str(audio_file).strip() and str(audio_file) != "nan":
        p = Path(str(audio_file))
        return p if p.is_absolute() else audio_root / p
    return audio_root / f"{rec}.wav"


def run_adapter(mod: ModuleType, truth: pd.DataFrame, audio_root: str | Path) -> tuple[pd.DataFrame, dict]:
    audio_root = Path(audio_root)
    files = truth.groupby("recording_id", sort=False)["audio_file"].first()
    rows, audio_s, compute_s, missing = [], 0.0, 0.0, []
    for rec, af in files.items():
        p = _audio_path(rec, af, audio_root)
        if not p.exists():
            missing.append(str(p))
            continue
        x, sr = read_wav(p)
        t0 = time.perf_counter()
        out = mod.predict(x, sr)
        compute_s += time.perf_counter() - t0
        audio_s += len(x) / sr
        arr = np.asarray(out, dtype=float)
        if arr.ndim == 2 and arr.shape[1] == 3:
            for a, b, s in arr:
                rows.append((rec, a, b, s))
        elif arr.ndim == 1:
            if not (hasattr(mod, "WINDOW_S") and hasattr(mod, "HOP_S")):
                raise DataError("predict returned one score per window; set WINDOW_S and HOP_S in the adapter.")
            for i, s in enumerate(arr):
                a = i * float(mod.HOP_S)
                rows.append((rec, a, a + float(mod.WINDOW_S), s))
        else:
            raise DataError(f"predict returned shape {arr.shape}; expected (n, 3) or (n,).")
    if not rows:
        raise DataError(f"No audio could be scored. Missing files, e.g. {missing[:3]}")
    det = clean_detections(pd.DataFrame(rows, columns=["recording_id", "t_start_s", "t_end_s", "score"]))
    info = dict(audio_seconds=audio_s, compute_seconds=compute_s,
                real_time_factor=compute_s / audio_s if audio_s else float("nan"),
                missing_audio=missing)
    return det, info


def training_info(mod: ModuleType | None, manifest_path: str | Path | None) -> pd.DataFrame | None:
    """Collect what the developer says they trained on, or None if they didn't say."""
    frames = []
    if mod is not None and hasattr(mod, "TRAINING_RECORDINGS"):
        frames.append(pd.DataFrame({"recording_id": [str(r) for r in mod.TRAINING_RECORDINGS]}))
    paths = [manifest_path] if manifest_path else []
    if mod is not None and getattr(mod, "TRAINING_MANIFEST", None):
        paths.append(Path(mod.__adapter_path__).parent / mod.TRAINING_MANIFEST)
    for p in paths:
        t = pd.read_csv(p)
        if "recording_id" not in t.columns:
            raise DataError(f"Training manifest {p} needs a recording_id column.")
        t["recording_id"] = t["recording_id"].astype(str).str.strip()
        frames.append(t)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def leakage_check(train: pd.DataFrame | None, truth: pd.DataFrame) -> dict:
    if train is None:
        return dict(checked=False, leakage_free=None,
                    message="The developer didn't declare training data (TRAINING_RECORDINGS or "
                            "--training-manifest), so leakage can't be ruled out.")
    test_ids = set(truth["recording_id"])
    overlap = sorted(test_ids & set(train["recording_id"]))
    warn = []
    if {"site", "date"} <= set(train.columns) and truth["site"].notna().any():
        tr = set(zip(train["site"].astype(str), train["date"].astype(str)))
        te = set(zip(truth["site"].astype(str), truth["date"].astype(str)))
        warn = sorted(f"{s} on {d}" for s, d in tr & te if s != "None")
    msg = (f"{len(overlap)} test recordings were also used in training: {overlap[:10]}" if overlap
           else "No test recording appears in the declared training data.")
    if warn:
        msg += (f" Warning: training and test share site/day sessions ({', '.join(warn[:5])}). "
                "Clips from the same session are near-duplicates, so scores may be optimistic.")
    return dict(checked=True, leakage_free=not overlap, overlap=overlap, same_session=warn, message=msg)
