"""End-to-end: inputs -> metrics -> judgement -> files on disk."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .adapter import leakage_check, load_adapter, run_adapter, training_info
from .criteria import judge
from .io import DataError, load_criteria, load_detections, load_truth
from .metrics import HOURS_FOR_ZERO_FA, Scorer, Settings, label_windows


def _sha(path) -> str | None:
    if not path:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def score(truth_path, criteria_path, out_dir, *, detections_path=None, model_path=None,
          audio_root=None, name=None, training_manifest=None, threshold=None) -> dict:
    if bool(detections_path) == bool(model_path):
        raise DataError("Give exactly one of --detections (a CSV) or --model (an adapter .py).")
    criteria = load_criteria(criteria_path)
    s = Settings.from_criteria(criteria)
    truth = load_truth(truth_path, criteria.get("truth_column_map") or None)
    warnings: list[str] = []

    mod, run_info = None, {}
    if model_path:
        mod = load_adapter(model_path)
        root = Path(audio_root) if audio_root else Path(truth_path).parent
        det, run_info = run_adapter(mod, truth, root)
        if run_info["missing_audio"]:
            warnings.append(f"{len(run_info['missing_audio'])} audio files not found, those recordings were skipped.")
    else:
        det = load_detections(detections_path)

    name = name or (getattr(mod, "NAME", None) if mod else None) or Path(model_path or detections_path).stem
    if threshold is None:
        threshold = float(getattr(mod, "DEFAULT_THRESHOLD", 0.5)) if mod else 0.5
    smin, smax = det["score"].min(), det["score"].max()
    if (smin < 0 or smax > 1) and threshold == 0.5:
        warnings.append(f"Scores range {smin:.3g} to {smax:.3g} (not 0 to 1), so the default "
                        "delivered threshold of 0.5 may be meaningless. Pass --threshold.")

    # coverage checks
    t_recs, d_recs = set(truth["recording_id"]), set(det["recording_id"])
    if t_recs - d_recs:
        warnings.append(f"{len(t_recs - d_recs)} recordings in the truth log have no detector output: "
                        f"{sorted(t_recs - d_recs)[:5]}")
    if d_recs - t_recs:
        warnings.append(f"{len(d_recs - t_recs)} recordings have detector output but no truth (ignored): "
                        f"{sorted(d_recs - t_recs)[:5]}")
        det = det[det["recording_id"].isin(t_recs)]

    windows = label_windows(det, truth, float(criteria.get("alarm_logic", {}).get("min_window_overlap", 0.5)))
    n_unlab = int(windows["label"].isna().sum())
    if n_unlab:
        warnings.append(f"{n_unlab} of {len(windows)} windows straddle a drone/no-drone boundary or fall "
                        "outside the truth log, so they are left out of the window metrics.")

    sc = Scorer(windows, truth, s)
    target = float(criteria["operating_point"]["fa_per_hour_target"])
    sweep = sc.sweep()
    fa_thr, reachable = sc.fa_matched_threshold(sweep, target)
    delivered = sc.evaluate(float(threshold))
    matched = sc.evaluate(fa_thr)
    method = criteria["operating_point"].get("method", "fa_matched")
    op = matched if method == "fa_matched" else delivered
    if not reachable:
        warnings.append(f"No threshold reaches {target} false alarms/hour; the operating point uses the lowest rate found.")
    if method == "fa_matched" and not (op["recall"] and op["recall"] > 0):
        warnings.append(f"To stay at or below {target:g} false alarms/hour this system has to be so insensitive "
                        "that it detects nothing. It can't meet the false-alarm target and still detect drones.")

    leak = leakage_check(training_info(mod, training_manifest), truth)
    op["leakage_free"] = leak["leakage_free"]
    op["real_time_factor"] = run_info.get("real_time_factor", float("nan"))
    judgement = judge(op, criteria)

    hours_needed = HOURS_FOR_ZERO_FA / target if target > 0 else float("nan")
    if sc.nodrone_hours < hours_needed:
        warnings.append(f"Only {sc.nodrone_hours:.2f} h of no-drone audio. Showing <= {target:g} false "
                        f"alarms/hour at 95% confidence needs at least {hours_needed:.1f} h, even with zero false alarms.")

    coverage = dict(
        recordings=len(d_recs & t_recs),
        total_hours=float(truth[truth["recording_id"].isin(d_recs)]["duration_s"].sum() / 3600),
        drone_hours=float(sc.truth[sc.truth["drone_present"] == 1]["duration_s"].sum() / 3600),
        nodrone_hours=sc.nodrone_hours,
        nodrone_hours_by_wind={k: float(v) for k, v in sc.nodrone_hours_by_wind.items()},
        passes=int(len(sc.passes)), inbound_passes=int(sc.passes["inbound"].sum()) if len(sc.passes) else 0,
        windows=int(len(windows)), labelled_windows=int(len(windows) - n_unlab),
        window_s=float((det["t_end_s"] - det["t_start_s"]).median()),
        hours_needed_for_fa_claim=hours_needed,
        drone_models=sorted(str(m) for m in truth["drone_model"].dropna().unique()),
        sites=sorted(str(m) for m in truth["site"].dropna().unique()),
    )

    result = dict(
        system=name, scored_at=dt.datetime.now().isoformat(timespec="seconds"),
        scorer_version=__version__, criteria_version=criteria.get("criteria_version"),
        provenance=dict(truth_file=str(truth_path), truth_sha=_sha(truth_path),
                        criteria_sha=_sha(criteria_path),
                        system_file=str(model_path or detections_path), system_sha=_sha(model_path or detections_path)),
        operating_point=dict(method=method, fa_target=target, threshold=op["threshold"],
                             fa_matched_threshold=fa_thr, delivered_threshold=float(threshold),
                             target_reachable=reachable),
        settings=criteria, coverage=coverage, run_info=run_info, leakage=leak,
        operating=op, delivered=delivered, matched=matched, sweep=sweep,
        judgement=judgement, warnings=warnings,
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if model_path:
        det.to_csv(out / "detections.csv", index=False)
    w = windows.copy()
    w["alarmed_at_operating_point"] = op["alarmed"]
    w.to_csv(out / "windows_scored.csv", index=False)
    op["passes"].to_csv(out / "passes.csv", index=False)
    sweep.to_csv(out / "tradeoff_curve.csv", index=False)
    (out / "scorecard.json").write_text(json.dumps(to_jsonable(summary(result)), indent=2), encoding="utf-8")
    from .report import write_html
    write_html(result, out / "scorecard.html")
    return result


KEY_METRICS = ["accuracy", "precision", "recall", "f1", "specificity", "balanced_accuracy",
               "fa_per_hour", "detection_range_m", "median_warning_time_s", "pass_pd",
               "min_detectable_snr_db", "wind_range_retention", "real_time_factor", "threshold"]


def summary(r: dict) -> dict:
    def pick(res):
        d = {k: res.get(k) for k in KEY_METRICS}
        d["by_wind"] = {wl: {k: v for k, v in wr.items() if k != "range_table"} for wl, wr in res["by_wind"].items()}
        return d
    return dict(system=r["system"], scored_at=r["scored_at"], scorer_version=r["scorer_version"],
                criteria_version=r["criteria_version"], provenance=r["provenance"],
                verdict=r["judgement"]["verdict"], verdict_reason=r["judgement"]["why"],
                competing_score=r["judgement"]["competing_score"],
                operating_point=r["operating_point"], coverage=r["coverage"],
                leakage=r["leakage"], run_info={k: v for k, v in r["run_info"].items()},
                metrics_at_operating_point=pick(r["operating"]),
                metrics_at_delivered_threshold=pick(r["delivered"]),
                hard_constraints=r["judgement"]["hard"], competing_measures=r["judgement"]["competing"],
                warnings=r["warnings"])


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if math.isnan(o) else float(o)
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    return o
