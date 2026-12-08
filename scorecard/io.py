"""Loading and checking the ground-truth log, detector output, criteria and audio."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

TRUTH_REQUIRED = ["recording_id", "t_start_s", "t_end_s", "drone_present"]
TRUTH_OPTIONAL = ["audio_file", "pass_id", "range_m", "wind_mps", "snr_db",
                  "drone_model", "site", "date", "notes"]
DET_REQUIRED = ["recording_id", "t_start_s", "t_end_s", "score"]

_TRUE = {"1", "true", "yes", "y", "drone", "t"}
_FALSE = {"0", "false", "no", "n", "none", "nodrone", "no drone", "f", ""}


class DataError(ValueError):
    """Raised when an input file can't be scored; the message says how to fix it."""


def load_criteria(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _to_bool01(v) -> int:
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v):
        return int(v != 0)
    s = str(v).strip().lower()
    if s in _TRUE:
        return 1
    if s in _FALSE or s == "nan":
        return 0
    raise DataError(f"drone_present value {v!r} is not understood (use 1/0, yes/no, true/false)")


def load_truth(path: str | Path, column_map: dict | None = None) -> pd.DataFrame:
    """Read the ground-truth log: one row per time segment of a recording."""
    path = Path(path)
    df = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    if column_map:
        df = df.rename(columns={v: k for k, v in column_map.items()})

    missing = [c for c in TRUTH_REQUIRED if c not in df.columns]
    if missing:
        raise DataError(
            f"Ground-truth file {path.name} is missing columns {missing}. "
            f"It has {list(df.columns)}. Rename them or set truth_column_map in criteria.yaml.")

    df = df.copy()
    df["recording_id"] = df["recording_id"].astype(str).str.strip()
    for c in ["t_start_s", "t_end_s", "range_m", "wind_mps", "snr_db"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan
    df["drone_present"] = df["drone_present"].map(_to_bool01)
    for c in ["audio_file", "pass_id", "drone_model", "site", "date", "notes"]:
        if c not in df.columns:
            df[c] = None

    bad = df[df["t_start_s"].isna() | df["t_end_s"].isna() | (df["t_end_s"] <= df["t_start_s"])]
    if len(bad):
        raise DataError(f"{len(bad)} truth rows have missing or reversed start/end times, "
                        f"e.g. rows {list(bad.index[:5] + 2)} (spreadsheet row numbers).")

    df = df.sort_values(["recording_id", "t_start_s"]).reset_index(drop=True)

    # Overlapping segments in the same recording are ambiguous: reject them.
    for rec, g in df.groupby("recording_id"):
        ends = g["t_end_s"].to_numpy()[:-1]
        starts = g["t_start_s"].to_numpy()[1:]
        if np.any(starts < ends - 1e-6):
            raise DataError(f"Recording {rec}: truth segments overlap. Each moment must have exactly one label.")

    # Give every drone pass an id. Consecutive drone segments with no gap are one pass.
    pid = df["pass_id"].astype(object)
    auto = []
    for rec, g in df.groupby("recording_id", sort=False):
        n, prev_end, prev_drone = 0, None, False
        for i, row in g.iterrows():
            if row["drone_present"] == 1:
                given = pid.at[i]
                if given is not None and not (isinstance(given, float) and np.isnan(given)) and str(given).strip():
                    g = int(given) if isinstance(given, float) and given.is_integer() else given
                    auto.append((i, f"{rec}:{str(g).strip()}"))
                else:
                    if not (prev_drone and prev_end is not None and row["t_start_s"] - prev_end < 1e-6):
                        n += 1
                    auto.append((i, f"{rec}:p{n}"))
                prev_drone = True
            else:
                auto.append((i, None))
                prev_drone = False
            prev_end = row["t_end_s"]
    for i, v in auto:
        pid.at[i] = v
    df["pass_id"] = pid
    df["duration_s"] = df["t_end_s"] - df["t_start_s"]
    return df


def load_detections(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in DET_REQUIRED if c not in df.columns]
    if missing:
        raise DataError(f"Detections file is missing columns {missing}; needs {DET_REQUIRED}.")
    return clean_detections(df)


def clean_detections(df: pd.DataFrame) -> pd.DataFrame:
    df = df[DET_REQUIRED].copy()
    df["recording_id"] = df["recording_id"].astype(str).str.strip()
    for c in ["t_start_s", "t_end_s", "score"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n_bad = int(df[["t_start_s", "t_end_s", "score"]].isna().any(axis=1).sum())
    if n_bad:
        raise DataError(f"{n_bad} detector windows have missing or non-numeric times/scores.")
    if (df["t_end_s"] <= df["t_start_s"]).any():
        raise DataError("Some detector windows end before they start.")
    return df.sort_values(["recording_id", "t_start_s"]).reset_index(drop=True)


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Return (mono float32 waveform in [-1, 1], sample_rate). Uses soundfile if installed."""
    try:
        import soundfile as sf  # type: ignore
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return x.mean(axis=1), int(sr)
    except ImportError:
        pass
    try:
        with wave.open(str(path), "rb") as w:
            sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            raw = w.readframes(n)
    except wave.Error as e:
        raise DataError(f"{path}: {e}. For float or compressed audio run `pip install soundfile`.") from e
    if width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        i = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        i = np.where(i & 0x800000, i - 0x1000000, i)
        x = i.astype(np.float32) / 8388608
    elif width == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648
    else:
        raise DataError(f"{path}: unsupported sample width {width}")
    return x.reshape(-1, ch).mean(axis=1), sr


def write_wav(path: str | Path, x: np.ndarray, sr: int) -> None:
    x = np.clip(np.asarray(x, dtype=np.float64), -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())
