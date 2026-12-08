"""Self-contained HTML scorecard (charts embedded, works offline, no external requests)."""
from __future__ import annotations

import base64
import html
import io
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Reference palette: categorical slots in fixed order, status colors reserved.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STATUS = {"good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d"}
STATUS_ICON = {"PASS": "✔", "PASS*": "◐", "FAIL": "✖", "NO DATA": "?", "NOT CHECKED": "–"}
STATUS_TONE = {"PASS": "good", "PASS*": "warning", "FAIL": "critical", "NO DATA": "warning", "NOT CHECKED": "none"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
})


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _fmt(v, nd=2, unit=""):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{v}{unit}"
    if abs(v) >= 100:
        return f"{v:,.0f}{unit}"
    return f"{v:.{nd}f}{unit}"


def _pct(v):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.1f}%"


def _ci(ci, pct=False):
    if not ci or any(c is None or (isinstance(c, float) and math.isnan(c)) for c in ci):
        return ""
    f = _pct if pct else (lambda x: _fmt(x))
    return f'<span class="ci">95% CI {f(ci[0])} to {f(ci[1])}</span>'


PCT_METRICS = {"recall", "precision", "accuracy", "specificity", "f1", "balanced_accuracy", "pass_pd",
               "wind_range_retention"}


def _metric_fmt(metric, v):
    base = metric.split("@")[0]
    if base in PCT_METRICS:
        return _pct(v)
    if base.endswith("_m"):
        return _fmt(v, 0, " m")
    if base.endswith("_s"):
        return _fmt(v, 1, " s")
    if base.endswith("_db"):
        return _fmt(v, 1, " dB")
    return _fmt(v)


# ------------------------------------------------------------------ charts
def _frontier(fa, y):
    """Best y achievable at or below each false-alarm rate (the trade-off curve)."""
    o = np.argsort(fa, kind="stable")
    fa, y = np.asarray(fa)[o], np.nan_to_num(np.asarray(y, float)[o], nan=0.0)
    return fa, np.maximum.accumulate(y)


def chart_tradeoff(r) -> str:
    sw, s = r["sweep"], r["settings"]
    target = r["operating_point"]["fa_target"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    series = [("All conditions", "detection_range_m", "fa_per_hour")] + [
        (f"Wind: {w}", f"detection_range_m@wind={w}", f"fa_per_hour@wind={w}") for w in s["wind_labels"]]
    for i, (lab, ycol, xcol) in enumerate(series):
        xs = sw[xcol].to_numpy(float)
        ok = np.isfinite(xs)
        if not ok.any():
            continue
        fa, y = _frontier(xs[ok], sw[ycol].to_numpy(float)[ok])
        axes[0].step(fa, y, where="post", color=SERIES[i], label=lab,
                     linewidth=2.5 if i == 0 else 1.8)
    fa, rc = _frontier(sw["fa_per_hour"].to_numpy(float), sw["recall"].to_numpy(float))
    axes[1].step(fa, rc * 100, where="post", color=SERIES[0], label="All conditions")
    op = r["operating"]
    for ax, yv in [(axes[0], op["detection_range_m"]), (axes[1], (op["recall"] or 0) * 100)]:
        ax.axvline(target, color=INK2, linestyle="--", linewidth=1)
        ax.text(target, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1, f" target {target:g}/h",
                color=INK2, va="top", fontsize=8)
        if yv is not None and not (isinstance(yv, float) and math.isnan(yv)):
            ax.plot([op["fa_per_hour"]], [yv], "o", color=INK, markersize=8,
                    markeredgecolor="white", markeredgewidth=2, zorder=5)
            ax.annotate("operating point", (op["fa_per_hour"], yv), textcoords="offset points",
                        xytext=(8, -12), fontsize=8, color=INK)
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xlabel("False alarms per hour (lower is better)")
    axes[0].set_ylabel("Detection range (m)")
    axes[0].set_title("Detection range vs false-alarm rate", loc="left", color=INK, fontsize=10)
    axes[1].set_ylabel("Recall (%)")
    axes[1].set_ylim(0, 102)
    axes[1].set_title("Recall vs false-alarm rate", loc="left", color=INK, fontsize=10)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8)
    fig.tight_layout()
    return _png(fig)


def chart_pd(r, key, col_label, title, by_wind=False) -> str:
    op, s = r["operating"], r["settings"]
    pdreq = s.get("pd_required", 0.9)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    tables = [("All conditions", op[key])]
    if by_wind:
        tables += [(f"Wind: {w}", op["by_wind"][w]["range_table"]) for w in s["wind_labels"]]
    for i, (lab, t) in enumerate(tables):
        mid = (t["lo"] + t["hi"]) / 2
        good = t["enough"].to_numpy()
        y = t["pd"].to_numpy(float) * 100
        ax.plot(mid[good], y[good], "-o", color=SERIES[i], label=lab, markersize=5,
                markeredgecolor="white", markeredgewidth=1.5, linewidth=2.5 if i == 0 else 1.6)
        if i == 0:
            ax.fill_between(mid[good], t["pd_lo"].to_numpy(float)[good] * 100,
                            t["pd_hi"].to_numpy(float)[good] * 100, color=SERIES[0], alpha=0.12, linewidth=0)
            thin = ~good & (t["n"].to_numpy() > 0)
            ax.plot(mid[thin], y[thin], "o", color=AXIS, markersize=5, label="too few samples")
    ax.axhline(pdreq * 100, color=INK2, linestyle="--", linewidth=1)
    ax.set_ylim(0, 112)
    ax.text(ax.get_xlim()[1], pdreq * 100 + 2, f"required Pd {pdreq:.0%} ", color=INK2, fontsize=8, ha="right")
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel(col_label)
    ax.set_ylabel("Pd: share of drone time alarmed (%)")
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    fig.tight_layout()
    return _png(fig)


def chart_confusion(conf, title) -> str:
    m = np.array([[conf["tp"], conf["fn"]], [conf["fp"], conf["tn"]]], float)
    rows = m.sum(1, keepdims=True)
    pct = np.divide(m, rows, out=np.zeros_like(m), where=rows > 0)
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(m[i, j]):,}\n({pct[i, j]:.1%})", ha="center", va="center",
                    color="white" if pct[i, j] > 0.55 else INK, fontsize=9)
    ax.set_xticks([0, 1], ["Drone", "No drone"])
    ax.set_yticks([0, 1], ["Drone", "No drone"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    return _png(fig)


# ------------------------------------------------------------------ html
CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:#191919;background:#f9f9f9;margin:0}
main{max-width:1100px;margin:0 auto;padding:24px 28px 60px}
.marking{text-align:center;font-weight:700;letter-spacing:.08em;font-size:12px;color:#191919;padding:4px;background:#fff;border-bottom:1px solid #e7e7e7}
h1{font-size:22px;margin:8px 0 2px} h2{font-size:16px;margin:30px 0 8px;padding-top:8px;border-top:1px solid #e7e7e7}
.sub{color:#666;font-size:13px}
.verdict{display:flex;gap:18px;align-items:center;background:#fff;border:1px solid #e7e7e7;border-left:8px solid var(--tone);border-radius:8px;padding:14px 18px;margin:16px 0}
.verdict .big{font-size:22px;font-weight:700}
.verdict .score{margin-left:auto;text-align:right}
.verdict .score b{font-size:26px}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;margin:12px 0}
.tile{background:#fff;border:1px solid #e7e7e7;border-radius:8px;padding:10px 12px}
.tile .l{color:#666;font-size:12px} .tile .v{font-size:20px;font-weight:650;margin-top:2px}
.tile .ci{display:block;font-size:11px;color:#666;font-weight:400}
table{border-collapse:collapse;width:100%;background:#fff;border:1px solid #e7e7e7;border-radius:8px;font-size:13px;margin:6px 0}
th,td{padding:7px 10px;border-bottom:1px solid #eee;text-align:left;vertical-align:top}
th{color:#666;font-weight:600;font-size:12px;background:#fcfcfc}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.ci{color:#666;font-size:11px;display:block}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:12px;font-weight:650;white-space:nowrap}
.good{background:#e3f6e6;color:#006c10}.warning{background:#fff4d6;color:#7a5200}.critical{background:#fde6e6;color:#a11e1f}.none{background:#eee;color:#555}
.bar{height:8px;background:#eee;border-radius:4px;overflow:hidden;min-width:80px}.bar>i{display:block;height:100%;background:#257de0;border-radius:4px}
img{max-width:100%;background:#fff;border:1px solid #e7e7e7;border-radius:8px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:12px;align-items:start}
.note{background:#fff;border:1px solid #e7e7e7;border-radius:8px;padding:10px 14px;font-size:13px;color:#333}
.warn li{margin:4px 0}
details{margin:8px 0} summary{cursor:pointer;color:#1b64be}
dl{display:grid;grid-template-columns:200px 1fr;gap:4px 14px;font-size:13px} dt{font-weight:600}
"""

DEFS = [
    ("Window", "One detector output: a short slice of audio (e.g. 1 s) with a score."),
    ("Alarm", "Consecutive windows above threshold. Declared when the last required window ends, the moment a fielded system would alert."),
    ("False alarm", "An alarm that doesn't touch any logged drone segment (allowing the tolerance in criteria.yaml)."),
    ("False alarms per hour", "False alarms ÷ hours of no-drone audio. The field-relevant false-alarm measure. It doesn't depend on how many drone clips are in the test set."),
    ("Recall", "Share of drone time the system was alarming (TP ÷ (TP+FN))."),
    ("Precision", "Share of alarmed windows that really had a drone (TP ÷ (TP+FP)). Depends on how often drones appear in the data."),
    ("F1", "Harmonic mean of precision and recall."),
    ("Accuracy", "Share of all windows labelled correctly. Shown but not judged: it rewards silence when drones are rare."),
    ("Pd at range", "Recall computed only over windows where the drone was in that range bin."),
    ("Detection range", "Farthest range bin where Pd ≥ required Pd in that bin and every closer bin with enough samples. Never claimed past the farthest range actually tested."),
    ("Warning time", "For inbound passes: closest-approach time minus first alarm time. A missed pass counts as 0 s."),
    ("Min detectable SNR", "Lowest signal-to-noise bin where Pd ≥ required Pd in that bin and every stronger bin."),
    ("Operating point", "The threshold every criterion is judged at. 'fa_matched' picks, for each system, the most sensitive threshold that still meets the false-alarm target, so systems are compared on equal terms."),
    ("PASS*", "Meets the requirement on the point estimate, but the 95% confidence bound doesn't. More test data is needed to claim it."),
]


def write_html(r: dict, path) -> None:
    j, op, cov = r["judgement"], r["operating"], r["coverage"]
    e = html.escape
    tone = STATUS.get(j["tone"], STATUS["warning"])
    opp = r["operating_point"]

    tiles = [
        ("Recall", _pct(op["recall"]), _ci(op["confusion"]["recall_ci"], True)),
        ("Precision", _pct(op["precision"]), _ci(op["confusion"]["precision_ci"], True)),
        ("F1 score", _pct(op["f1"]), ""),
        ("Accuracy", _pct(op["accuracy"]), _ci(op["confusion"]["accuracy_ci"], True)),
        ("False alarms / hour", _fmt(op["fa_per_hour"]), _ci(op["fa_per_hour_ci"])),
        ("Detection range", _fmt(op["detection_range_m"], 0, " m"), f'<span class="ci">at Pd ≥ {r["settings"].get("pd_required", 0.9):.0%}</span>'),
        ("Median warning time", _fmt(op["median_warning_time_s"], 1, " s"), f'<span class="ci">{op.get("inbound_passes", 0)} inbound passes</span>'),
        ("Passes detected", _pct(op["pass_pd"]), _ci(op["pass_pd_ci"], True)),
        ("Min detectable SNR", _fmt(op["min_detectable_snr_db"], 1, " dB"), ""),
    ]
    tiles_html = "".join(f'<div class="tile"><div class="l">{a}</div><div class="v">{b}{c}</div></div>' for a, b, c in tiles)

    def hard_row(h):
        st = h["status"]
        badge = f'<span class="badge {STATUS_TONE[st]}">{STATUS_ICON[st]} {st}</span>'
        ci = h.get("ci")
        ci_html = ""
        if ci:
            ci_html = _ci(ci, h["metric"] in PCT_METRICS)
        req = h["required"]
        req_s = ("yes" if req else "no") if isinstance(req, bool) else _metric_fmt(h["metric"], req)
        return (f'<tr><td>{badge}</td><td><b>{e(h["id"])}</b> {e(h["name"])}</td>'
                f'<td class="num">{_metric_fmt(h["metric"], h["value"]) if not isinstance(h["value"], bool) else _fmt(h["value"])}{ci_html}</td>'
                f'<td class="num">{e(h["op"])} {req_s}</td><td class="sub">{e(h["rationale"])}</td></tr>')

    hard_html = "".join(hard_row(h) for h in j["hard"])
    comp_html = "".join(
        f'<tr><td><b>{e(c["id"])}</b> {e(c["name"])}</td><td class="num">{_metric_fmt(c["metric"], c["value"])}</td>'
        f'<td class="num">{_metric_fmt(c["metric"], c["threshold"])}</td><td class="num">{_metric_fmt(c["metric"], c["objective"])}</td>'
        f'<td><div class="bar"><i style="width:{100 * c["score"]:.0f}%"></i></div></td>'
        f'<td class="num">{100 * c["score"]:.0f}</td><td class="num">{c["weight"]:.2f}</td>'
        f'<td class="sub">{e(c["note"])}</td></tr>' for c in j["competing"])

    def cls_row(lbl, key, ci_key=None):
        out = f"<tr><td>{lbl}</td>"
        for res in (r["delivered"], r["matched"]):
            v = res["confusion"][key]
            ci = _ci(res["confusion"][ci_key], True) if ci_key else ""
            out += f'<td class="num">{_pct(v)}{ci}</td>'
        return out + "</tr>"
    d, m = r["delivered"], r["matched"]
    cls_html = (cls_row("Accuracy", "accuracy", "accuracy_ci") + cls_row("Precision", "precision", "precision_ci")
                + cls_row("Recall", "recall", "recall_ci") + cls_row("F1 score", "f1")
                + cls_row("Specificity", "specificity", "specificity_ci")
                + cls_row("Balanced accuracy", "balanced_accuracy")
                + f'<tr><td>False alarms / hour</td><td class="num">{_fmt(d["fa_per_hour"])} ({d["fa_count"]} alarms)</td>'
                  f'<td class="num">{_fmt(m["fa_per_hour"])} ({m["fa_count"]} alarms)</td></tr>'
                + f'<tr><td>Detection range</td><td class="num">{_fmt(d["detection_range_m"], 0, " m")}</td>'
                  f'<td class="num">{_fmt(m["detection_range_m"], 0, " m")}</td></tr>')

    wind_html = "".join(
        f'<tr><td>{e(w)}</td><td class="num">{wr["drone_windows"]:,}</td><td class="num">{_fmt(wr["nodrone_hours"], 2, " h")}</td>'
        f'<td class="num">{_pct(wr["recall"])}</td><td class="num">{_pct(wr["precision"])}</td><td class="num">{_pct(wr["f1"])}</td>'
        f'<td class="num">{_fmt(wr["fa_per_hour"])}</td><td class="num">{_fmt(wr["detection_range_m"], 0, " m")}</td></tr>'
        for w, wr in op["by_wind"].items())

    def rng_rows(t, unit):
        return "".join(
            f'<tr><td>{b.lo:g}–{b.hi:g} {unit}</td><td class="num">{b.n:,}</td>'
            f'<td class="num">{_pct(b.pd)}{_ci((b.pd_lo, b.pd_hi), True)}</td>'
            f'<td>{"" if b.enough else "<span class=sub>too few samples</span>"}</td></tr>'
            for b in t.itertuples() if b.n > 0)

    passes = op["passes"]
    yes, missed = '<span class="badge good">✔ yes</span>', '<span class="badge critical">✖ missed</span>'
    pass_html = "".join(
        f'<tr><td>{e(str(p.pass_id))}</td><td>{"inbound" if p.inbound else "hover/other"}</td>'
        f'<td class="num">{_fmt(p.min_range_m, 0)}–{_fmt(p.max_range_m, 0)} m</td><td class="num">{_fmt(p.wind_mps, 1)}</td>'
        f'<td>{yes if p.detected else missed}</td>'
        f'<td class="num">{_fmt(p.range_at_first_detect_m, 0, " m")}</td><td class="num">{_fmt(p.warning_time_s, 1, " s")}</td></tr>'
        for p in passes.itertuples()) if len(passes) else ""

    warn_html = "".join(f"<li>{e(w)}</li>" for w in r["warnings"]) or "<li>None.</li>"
    leak = r["leakage"]
    ri = r["run_info"]
    rt = (f'{ri["compute_seconds"]:.1f} s compute for {ri["audio_seconds"] / 60:.1f} min of audio '
          f'(real-time factor {ri["real_time_factor"]:.3f}) on the scoring machine.') if ri else \
        "Scored from a detections file, so speed was not measured."

    defs_html = "".join(f"<dt>{e(a)}</dt><dd>{e(b)}</dd>" for a, b in DEFS)
    prov = r["provenance"]

    mk = e(str(r["settings"].get("report_marking") or ""))
    mark = f'<div class="marking">{mk}</div>' if mk else ""
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Scorecard: {e(r["system"])}</title><style>{CSS}</style></head><body>
{mark}
<main>
<div class="sub">Acoustic C-UAS Test &amp; Evaluation Scorecard · criteria v{e(str(r["criteria_version"]))} · scorer v{e(r["scorer_version"])}</div>
<h1>{e(r["system"])}</h1>
<div class="sub">Scored {e(r["scored_at"])} on {cov["recordings"]} recordings ({cov["total_hours"]:.2f} h:
{cov["drone_hours"]:.2f} h drone, {cov["nodrone_hours"]:.2f} h no drone, {cov["passes"]} passes).</div>

<div class="verdict" style="--tone:{tone}">
  <div><div class="big">{e(j["verdict"])}</div><div class="sub">{e(j["why"])}</div></div>
  <div class="score"><div class="sub">Competing-measure score</div><b>{j["competing_score"]:.0f}</b><span class="sub"> / 100</span></div>
</div>
<div class="sub">Judged at the <b>{e(opp["method"].replace("_", "-"))}</b> operating point: threshold {opp["threshold"]:.4g}
(the delivered threshold is {opp["delivered_threshold"]:.4g}; the false-alarm-matched threshold for {opp["fa_target"]:g}/h is {opp["fa_matched_threshold"]:.4g}).</div>

<div class="tiles">{tiles_html}</div>

<h2>Hard constraints: all must pass</h2>
<table><tr><th>Status</th><th>Constraint</th><th>Measured</th><th>Required</th><th>Why</th></tr>{hard_html}</table>

<h2>Competing measures: how good, beyond good enough</h2>
<table><tr><th>Measure</th><th>Measured</th><th>Threshold (0)</th><th>Objective (100)</th><th></th><th>Score</th><th>Weight</th><th></th></tr>{comp_html}</table>

<h2>The trade-off: detection range vs false alarms</h2>
<p class="sub">Each line shows the best the system can do at each false-alarm rate, across every threshold. Move left for fewer false alarms and the range drops.</p>
<img src="{chart_tradeoff(r)}" alt="Detection range and recall versus false alarms per hour">

<h2>Classification metrics</h2>
<div class="grid2">
<table><tr><th>Metric</th><th>Delivered threshold ({d["threshold"]:.3g})</th><th>FA-matched threshold ({m["threshold"]:.3g})</th></tr>{cls_html}</table>
<img src="{chart_confusion(op["confusion"], "Confusion matrix (operating point, windows)")}" alt="Confusion matrix">
</div>
<p class="sub">Drones are present in {_pct(op["confusion"]["prevalence"])} of scored windows. Precision and accuracy change with that share; recall and false alarms per hour do not.</p>

<h2>Where it stops working: range and wind</h2>
<div class="grid2">
<img src="{chart_pd(r, "range_table", "Range to drone (m)", "Pd by range", by_wind=True)}" alt="Pd by range">
<img src="{chart_pd(r, "snr_table", "Signal-to-noise ratio (dB)", "Pd by SNR")}" alt="Pd by SNR">
</div>
<table><tr><th>Wind</th><th>Drone windows</th><th>No-drone audio</th><th>Recall</th><th>Precision</th><th>F1</th><th>False alarms / h</th><th>Detection range</th></tr>{wind_html}</table>
<details><summary>Pd by range table</summary><table><tr><th>Range bin</th><th>Windows</th><th>Pd</th><th></th></tr>{rng_rows(op["range_table"], "m")}</table></details>
<details><summary>Pd by SNR table</summary><table><tr><th>SNR bin</th><th>Windows</th><th>Pd</th><th></th></tr>{rng_rows(op["snr_table"], "dB")}</table></details>

<h2>Pass-by-pass results</h2>
<table><tr><th>Pass</th><th>Type</th><th>Range</th><th>Wind (m/s)</th><th>Detected</th><th>Range at first alarm</th><th>Warning time</th></tr>{pass_html}</table>

<h2>Test integrity and data sufficiency</h2>
<div class="note"><b>Training/test leakage:</b> {e(leak["message"])}<br>
<b>Speed:</b> {e(rt)}<br>
<b>Data needed:</b> showing ≤ {opp["fa_target"]:g} false alarms/hour at 95% confidence takes at least
{cov["hours_needed_for_fa_claim"]:.1f} h of no-drone audio with zero false alarms. This test has {cov["nodrone_hours"]:.2f} h.</div>
<h3 style="font-size:14px">Warnings</h3><ul class="warn">{warn_html}</ul>

<h2>Definitions</h2><dl>{defs_html}</dl>
<p class="sub">Provenance: truth {e(prov["truth_file"])} (sha {prov["truth_sha"]}), system {e(prov["system_file"])} (sha {prov["system_sha"]}),
criteria sha {prov["criteria_sha"]}. The same inputs always produce the same scorecard.</p>
</main>{mark}</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


def write_compare(summaries: list[dict], path, marking: str = "") -> None:
    """Side-by-side table for several scorecard.json files (e.g. AY26 baseline vs AY27 vs vendor)."""
    e = html.escape
    mark = f'<div class="marking">{e(marking)}</div>' if marking else ""
    rows = [("Verdict", lambda s: e(s["verdict"])),
            ("Competing score", lambda s: f'{s["competing_score"]:.0f}'),
            ("Threshold judged at", lambda s: f'{s["operating_point"]["threshold"]:.3g}')]
    for k in ["recall", "precision", "f1", "accuracy", "fa_per_hour", "detection_range_m",
              "median_warning_time_s", "pass_pd", "min_detectable_snr_db", "wind_range_retention"]:
        rows.append((k.replace("_", " "), lambda s, k=k: _metric_fmt(k, s["metrics_at_operating_point"].get(k))))
    hard_ids = [h["id"] for h in summaries[0]["hard_constraints"]]
    for hid in hard_ids:
        def f(s, hid=hid):
            h = next((h for h in s["hard_constraints"] if h["id"] == hid), None)
            return "—" if not h else f'<span class="badge {STATUS_TONE[h["status"]]}">{STATUS_ICON[h["status"]]} {h["status"]}</span>'
        name = next(h["name"] for h in summaries[0]["hard_constraints"] if h["id"] == hid)
        rows.append((f"{hid} {name}", f))
    head = "".join(f"<th>{e(s['system'])}</th>" for s in summaries)
    body = "".join(f"<tr><td>{e(lbl)}</td>" + "".join(f'<td class="num">{fn(s)}</td>' for s in summaries) + "</tr>"
                   for lbl, fn in rows)
    doc = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Scorecard comparison</title>'
           f'<style>{CSS}</style></head><body>{mark}<main><h1>Scorecard comparison</h1>'
           f'<p class="sub">Every system was scored on the same truth data with the same criteria. Check the provenance hashes match.</p>'
           f'<table><tr><th></th>{head}</tr>{body}</table>'
           + "".join(f'<p class="sub">{e(s["system"])}: truth sha {s["provenance"]["truth_sha"]}, criteria sha {s["provenance"]["criteria_sha"]}</p>' for s in summaries)
           + f'</main>{mark}</body></html>')
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
