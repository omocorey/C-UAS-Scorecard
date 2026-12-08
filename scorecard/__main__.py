"""Command line:

  python -m scorecard score    --truth truth.csv --model adapter.py   [--audio-root DIR] --out results/X
  python -m scorecard score    --truth truth.csv --detections det.csv --out results/X
  python -m scorecard compare  results/A/scorecard.json results/B/scorecard.json --out compare.html
  python -m scorecard validate --truth truth.csv
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .io import DataError, load_criteria, load_truth

HERE = Path(__file__).resolve().parent.parent
DEFAULT_CRITERIA = HERE / "criteria.yaml"


def _f(v, pct=False, unit=""):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if pct:
        return f"{100 * v:.1f}%"
    return f"{v:.0f}{unit}" if unit == " m" else f"{v:.2f}{unit}"


def cmd_score(a) -> int:
    from .pipeline import score
    r = score(a.truth, a.criteria, a.out, detections_path=a.detections, model_path=a.model,
              audio_root=a.audio_root, name=a.name, training_manifest=a.training_manifest,
              threshold=a.threshold)
    j, op = r["judgement"], r["operating"]
    print(f"\n  {r['system']}")
    print(f"  VERDICT: {j['verdict']}   (competing score {j['competing_score']:.0f}/100)")
    print(f"  {j['why']}\n")
    print(f"  threshold judged at  {op['threshold']:.4g}  ({r['operating_point']['method']})")
    for lbl, k, pct, unit in [("accuracy", "accuracy", True, ""), ("precision", "precision", True, ""),
                              ("recall", "recall", True, ""), ("F1", "f1", True, ""),
                              ("false alarms/hour", "fa_per_hour", False, ""),
                              ("detection range", "detection_range_m", False, " m"),
                              ("median warning time", "median_warning_time_s", False, " s")]:
        print(f"  {lbl:<20} {_f(op.get(k), pct, unit)}")
    print("\n  hard constraints:")
    for h in j["hard"]:
        print(f"    [{h['status']:<11}] {h['id']} {h['name']}")
    if r["warnings"]:
        print("\n  warnings:")
        for w in r["warnings"]:
            print(f"    - {w}")
    print(f"\n  report: {Path(a.out) / 'scorecard.html'}\n")
    return 0


def cmd_compare(a) -> int:
    from .report import write_compare
    sums = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.scorecards]
    shas = {(s["provenance"]["truth_sha"], s["provenance"]["criteria_sha"]) for s in sums}
    if len(shas) > 1:
        print("  WARNING: these scorecards used different truth data or criteria. Don't compare them directly.")
    marking = load_criteria(a.criteria).get("report_marking", "") if Path(a.criteria).exists() else ""
    write_compare(sums, a.out, marking)
    print(f"  comparison: {a.out}")
    return 0


def cmd_validate(a) -> int:
    c = load_criteria(a.criteria)
    t = load_truth(a.truth, c.get("truth_column_map") or None)
    print(f"  OK: {t['recording_id'].nunique()} recordings, {len(t)} segments, "
          f"{t[t.drone_present == 1].pass_id.nunique()} drone passes, "
          f"{t[t.drone_present == 1].duration_s.sum() / 3600:.2f} h drone / "
          f"{t[t.drone_present == 0].duration_s.sum() / 3600:.2f} h no drone.")
    drone = t[t.drone_present == 1]
    for col in ["range_m", "wind_mps", "snr_db", "site", "date", "audio_file"]:
        filled = (drone if col in ("range_m", "snr_db") else t)[col].notna().mean()
        if filled < 1:
            needed = {"range_m": "detection range and warning time", "wind_mps": "wind breakdown",
                      "snr_db": "minimum detectable SNR", "site": "leakage checks",
                      "date": "leakage checks", "audio_file": "running models (else <recording_id>.wav)"}[col]
            where = "drone rows" if col in ("range_m", "snr_db") else "rows"
            print(f"  note: {col} filled in {filled:.0%} of {where} (needed for {needed})")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="scorecard", description="Acoustic C-UAS T&E scorecard")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="score one system")
    s.add_argument("--truth", required=True, help="ground-truth log (.csv or .xlsx)")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", help="model adapter .py (the scorer runs the model on the audio)")
    g.add_argument("--detections", help="CSV of recording_id,t_start_s,t_end_s,score")
    s.add_argument("--audio-root", help="folder the truth log's audio_file paths are relative to")
    s.add_argument("--criteria", default=str(DEFAULT_CRITERIA))
    s.add_argument("--out", required=True, help="output folder")
    s.add_argument("--name", help="system name shown on the scorecard")
    s.add_argument("--threshold", type=float, help="the developer's delivered threshold")
    s.add_argument("--training-manifest", help="CSV of recordings the developer trained on")
    s.set_defaults(fn=cmd_score)

    c = sub.add_parser("compare", help="compare several scorecard.json files side by side")
    c.add_argument("scorecards", nargs="+")
    c.add_argument("--out", default="comparison.html")
    c.add_argument("--criteria", default=str(DEFAULT_CRITERIA))
    c.set_defaults(fn=cmd_compare)

    v = sub.add_parser("validate", help="check a ground-truth log before a test")
    v.add_argument("--truth", required=True)
    v.add_argument("--criteria", default=str(DEFAULT_CRITERIA))
    v.set_defaults(fn=cmd_validate)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except DataError as e:
        print(f"\n  INPUT PROBLEM: {e}\n", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        print(f"\n  FILE NOT FOUND: {e.filename}\n", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
