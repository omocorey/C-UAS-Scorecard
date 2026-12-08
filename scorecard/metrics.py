"""Scoring engine: turns detector windows + ground truth into metrics.

Vocabulary
  window : one detector output (recording_id, t_start_s, t_end_s, score).
  alarm  : a run of consecutive windows above threshold (at least
           min_consecutive_windows long). It is "declared" at the end of the
           window that completes the run, the moment a live system would alarm.
  false alarm : an alarm that does not touch any drone segment (+/- tolerance).
  pass   : one continuous drone presence in a recording (auto-numbered or from pass_id).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

Z95 = 1.959964


# ----------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _chi2_ppf(p: float, v: float) -> float:
    """Wilson-Hilferty approximation of the chi-square quantile (good to ~1% for v >= 2)."""
    if v <= 0:
        return 0.0
    # inverse normal by Acklam's rational approximation
    z = _norm_ppf(p)
    t = 2.0 / (9.0 * v)
    return v * (1 - t + z * math.sqrt(t)) ** 3


def _norm_ppf(p: float) -> float:
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    pl = 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > 1 - pl:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def poisson_rate_ci(k: int, hours: float) -> tuple[float, float]:
    """95% interval for a false-alarm rate (k alarms over `hours`), Garwood method."""
    if hours <= 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else _chi2_ppf(0.025, 2 * k) / 2
    hi = _chi2_ppf(0.975, 2 * k + 2) / 2
    return (lo / hours, hi / hours)


HOURS_FOR_ZERO_FA = 2.996  # chi2(0.95, 2)/2: with 0 false alarms, the 95% upper bound is 3.0/hours


# ----------------------------------------------------------------- labelling
def label_windows(det: pd.DataFrame, truth: pd.DataFrame, min_overlap: float) -> pd.DataFrame:
    """Give each detector window a truth label (1 drone, 0 no drone, NaN unclear) and its conditions."""
    out = []
    truth_by_rec = {r: g.reset_index(drop=True) for r, g in truth.groupby("recording_id")}
    for rec, w in det.groupby("recording_id", sort=False):
        w = w.reset_index(drop=True).copy()
        segs = truth_by_rec.get(rec)
        n = len(w)
        cols = {k: np.full(n, np.nan) for k in ["label", "range_m", "wind_mps", "snr_db"]}
        objs = {k: np.full(n, None, dtype=object) for k in ["pass_id", "site", "date"]}
        if segs is not None and len(segs):
            ws, we = w["t_start_s"].to_numpy()[:, None], w["t_end_s"].to_numpy()[:, None]
            ss, se = segs["t_start_s"].to_numpy()[None, :], segs["t_end_s"].to_numpy()[None, :]
            ov = np.clip(np.minimum(we, se) - np.maximum(ws, ss), 0, None)
            wlen = (we - ws)[:, 0]
            is_d = segs["drone_present"].to_numpy() == 1
            dfrac = ov[:, is_d].sum(1) / wlen
            nfrac = ov[:, ~is_d].sum(1) / wlen
            lab = np.where(dfrac >= min_overlap, 1.0, np.where(nfrac >= min_overlap, 0.0, np.nan))
            cls_mask = np.where(lab[:, None] == 1, is_d[None, :], ~is_d[None, :])
            best = np.argmax(np.where(cls_mask, ov, -1), axis=1)
            ok = ~np.isnan(lab)
            cols["label"] = lab
            for k in ["range_m", "wind_mps", "snr_db"]:
                v = segs[k].to_numpy(dtype=float)[best]
                cols[k] = np.where(ok, v, np.nan)
            for k in ["pass_id", "site", "date"]:
                v = segs[k].to_numpy(dtype=object)[best]
                objs[k] = np.where(ok, v, None)
        for k, v in {**cols, **objs}.items():
            w[k] = v
        out.append(w)
    return pd.concat(out, ignore_index=True) if out else det.assign(label=np.nan)


def bin_labels(values: np.ndarray, edges: list[float], labels: list[str] | None = None) -> np.ndarray:
    labels = labels or [f"{edges[i]:g}-{edges[i+1]:g}" for i in range(len(edges) - 1)]
    idx = np.digitize(values, edges[1:-1], right=False)
    out = np.array(labels, dtype=object)[np.clip(idx, 0, len(labels) - 1)]
    out[np.isnan(values)] = None
    return out


# ----------------------------------------------------------------- core scorer
@dataclass
class Settings:
    min_consecutive: int
    tolerance_s: float
    pd_required: float
    range_bins: list[float]
    wind_bins: list[float]
    wind_labels: list[str]
    snr_bins: list[float]
    min_samples: int

    @classmethod
    def from_criteria(cls, c: dict) -> "Settings":
        a = c.get("alarm_logic", {})
        return cls(
            min_consecutive=int(a.get("min_consecutive_windows", 1)),
            tolerance_s=float(a.get("truth_tolerance_s", 2.0)),
            pd_required=float(c.get("pd_required", 0.9)),
            range_bins=list(c.get("range_bins_m", [0, 50, 100, 150, 200, 300, 400, 600, 1000])),
            wind_bins=list(c.get("wind_bins_mps", [0, 3, 6, 100])),
            wind_labels=list(c.get("wind_labels", ["calm", "moderate", "high"])),
            snr_bins=list(c.get("snr_bins_db", [-30, -20, -15, -10, -5, 0, 5, 10, 20, 40])),
            min_samples=int(c.get("min_samples_per_bin", 20)),
        )


class Scorer:
    def __init__(self, windows: pd.DataFrame, truth: pd.DataFrame, s: Settings):
        self.s = s
        self.truth = truth[truth["recording_id"].isin(windows["recording_id"].unique())].copy()
        self.truth["wind_bin"] = bin_labels(self.truth["wind_mps"].to_numpy(float), s.wind_bins, s.wind_labels)
        self.w = windows.sort_values(["recording_id", "t_start_s"]).reset_index(drop=True)
        self.w["wind_bin"] = bin_labels(self.w["wind_mps"].to_numpy(float), s.wind_bins, s.wind_labels)

        # per-recording arrays for fast threshold sweeps
        self.recs = []
        for rec, g in self.w.groupby("recording_id", sort=False):
            t = self.truth[self.truth["recording_id"] == rec]
            d = t[t["drone_present"] == 1]
            self.recs.append(dict(
                rec=rec, idx=g.index.to_numpy(),
                ws=g["t_start_s"].to_numpy(), we=g["t_end_s"].to_numpy(), sc=g["score"].to_numpy(),
                ds=d["t_start_s"].to_numpy(), de=d["t_end_s"].to_numpy(),
                ts=t["t_start_s"].to_numpy(), te=t["t_end_s"].to_numpy(),
                twind=t["wind_bin"].to_numpy(dtype=object), tdrone=t["drone_present"].to_numpy(),
            ))
        nd = self.truth[self.truth["drone_present"] == 0]
        self.nodrone_hours = float(nd["duration_s"].sum() / 3600)
        self.nodrone_hours_by_wind = (nd.groupby("wind_bin")["duration_s"].sum() / 3600).to_dict()
        self.passes = self._build_passes()

    # ---------------------------------------------------------- alarms
    def _alarms(self, r: dict, thr: float):
        """Return (alarmed mask for the recording's windows, list of alarm events)."""
        k = self.s.min_consecutive
        ws, we, sc = r["ws"], r["we"], r["sc"]
        above = sc >= thr
        n = len(sc)
        alarmed = np.zeros(n, bool)
        events = []
        if not above.any():
            return alarmed, events
        contig = np.r_[False, ws[1:] <= we[:-1] + 1e-6]
        start = above & ~(np.r_[False, above[:-1]] & contig)
        run = np.cumsum(start)
        run[~above] = 0
        ids, first, counts = np.unique(run[above], return_index=True, return_counts=True)
        first_idx = np.flatnonzero(above)[first]
        for i0, cnt in zip(first_idx, counts):
            if cnt < k:
                continue
            i1 = i0 + cnt - 1
            alarmed[i0 + k - 1: i1 + 1] = True
            s0, s1 = ws[i0], we[i1]
            true = bool(np.any((s0 < r["de"] + self.s.tolerance_s) & (s1 > r["ds"] - self.s.tolerance_s)))
            mid = 0.5 * (s0 + s1)
            seg = np.flatnonzero((r["ts"] <= mid) & (r["te"] > mid))
            wind = r["twind"][seg[0]] if len(seg) else None
            events.append(dict(recording_id=r["rec"], start_s=float(s0), end_s=float(s1),
                               declared_s=float(we[i0 + k - 1]), true=true, wind_bin=wind))
        return alarmed, events

    def alarms_at(self, thr: float):
        alarmed = np.zeros(len(self.w), bool)
        events = []
        for r in self.recs:
            a, e = self._alarms(r, thr)
            alarmed[r["idx"]] = a
            events.extend(e)
        return alarmed, pd.DataFrame(events, columns=["recording_id", "start_s", "end_s",
                                                      "declared_s", "true", "wind_bin"])

    # ---------------------------------------------------------- passes
    def _build_passes(self) -> pd.DataFrame:
        d = self.truth[self.truth["drone_present"] == 1]
        rows = []
        for pid, g in d.groupby("pass_id", sort=False):
            g = g.sort_values("t_start_s")
            rng = g["range_m"].to_numpy(float)
            has_rng = np.isfinite(rng).any()
            cpa = None
            inbound = False
            if has_rng:
                j = int(np.nanargmin(rng))
                cpa = float(0.5 * (g["t_start_s"].iloc[j] + g["t_end_s"].iloc[j]))
                inbound = bool(np.nanmax(rng) - np.nanmin(rng) > 10 and np.nanargmax(rng) < j)
            rows.append(dict(pass_id=pid, recording_id=g["recording_id"].iloc[0],
                             start_s=float(g["t_start_s"].min()), end_s=float(g["t_end_s"].max()),
                             min_range_m=float(np.nanmin(rng)) if has_rng else np.nan,
                             max_range_m=float(np.nanmax(rng)) if has_rng else np.nan,
                             cpa_s=cpa, inbound=inbound,
                             wind_mps=float(g["wind_mps"].mean()) if g["wind_mps"].notna().any() else np.nan,
                             drone_model=g["drone_model"].iloc[0],
                             seg_t0=g["t_start_s"].to_numpy(), seg_t1=g["t_end_s"].to_numpy(), seg_r=rng))
        return pd.DataFrame(rows)

    def pass_results(self, events: pd.DataFrame) -> pd.DataFrame:
        if self.passes.empty:
            return self.passes
        tol = self.s.tolerance_s
        out = []
        for _, p in self.passes.iterrows():
            e = events[(events["recording_id"] == p["recording_id"]) & events["true"]
                       & (events["start_s"] < p["end_s"] + tol) & (events["end_s"] > p["start_s"] - tol)]
            detected = len(e) > 0
            first = float(max(e["declared_s"].min(), p["start_s"])) if detected else np.nan
            rng_first = np.nan
            if detected and np.isfinite(p["seg_r"]).any():
                t = min(first, p["end_s"] - 1e-6)
                k = np.flatnonzero((p["seg_t0"] <= t) & (p["seg_t1"] > t))
                rng_first = float(p["seg_r"][k[0]]) if len(k) else np.nan
            warn = np.nan
            if p["inbound"] and p["cpa_s"] is not None:
                warn = max(0.0, p["cpa_s"] - first) if detected else 0.0
            out.append(dict(pass_id=p["pass_id"], recording_id=p["recording_id"],
                            start_s=p["start_s"], end_s=p["end_s"], inbound=p["inbound"],
                            min_range_m=p["min_range_m"], max_range_m=p["max_range_m"],
                            wind_mps=p["wind_mps"], drone_model=p["drone_model"],
                            detected=detected, first_detect_s=first,
                            range_at_first_detect_m=rng_first, warning_time_s=warn))
        return pd.DataFrame(out)

    # ---------------------------------------------------------- binned Pd
    def pd_by_bin(self, mask_rows: np.ndarray, alarmed: np.ndarray, col: str, edges: list[float]) -> pd.DataFrame:
        v = self.w[col].to_numpy(float)
        m = mask_rows & (self.w["label"].to_numpy() == 1) & np.isfinite(v)
        rows = []
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            b = m & (v >= lo) & (v < hi)
            n = int(b.sum())
            k = int((alarmed & b).sum())
            lo_ci, hi_ci = wilson(k, n)
            rows.append(dict(lo=lo, hi=hi, n=n, detected=k, pd=k / n if n else np.nan,
                             pd_lo=lo_ci, pd_hi=hi_ci,
                             max_seen=float(v[b].max()) if n else np.nan,
                             min_seen=float(v[b].min()) if n else np.nan,
                             enough=n >= self.s.min_samples))
        return pd.DataFrame(rows)

    def detection_range(self, table: pd.DataFrame) -> float:
        """Farthest range where Pd >= pd_required in this bin and every closer bin with enough data.

        NaN means no bin had enough data. 0 means the closest tested bin already fails.
        """
        R = np.nan
        for _, b in table.iterrows():
            if not b["enough"]:
                continue
            if b["pd"] >= self.s.pd_required:
                R = float(min(b["hi"], b["max_seen"]))
            else:
                if math.isnan(R):
                    R = 0.0
                break
        return R

    def min_snr(self, table: pd.DataFrame) -> float:
        """Lowest SNR where Pd >= pd_required in this bin and every stronger bin with enough data."""
        S = np.nan
        for _, b in table.iloc[::-1].iterrows():
            if not b["enough"]:
                continue
            if b["pd"] >= self.s.pd_required:
                S = float(max(b["lo"], b["min_seen"]))
            else:
                break
        return S

    # ---------------------------------------------------------- one threshold
    def confusion(self, alarmed: np.ndarray, mask: np.ndarray | None = None) -> dict:
        lab = self.w["label"].to_numpy()
        m = ~np.isnan(lab) if mask is None else (mask & ~np.isnan(lab))
        y, p = lab[m] == 1, alarmed[m]
        tp, fp = int((y & p).sum()), int((~y & p).sum())
        fn, tn = int((y & ~p).sum()), int((~y & ~p).sum())
        n = tp + fp + fn + tn

        def ratio(a, b):
            return a / b if b else float("nan")
        prec, rec = ratio(tp, tp + fp), ratio(tp, tp + fn)
        spec = ratio(tn, tn + fp)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) and not math.isnan(prec + rec) else float("nan")
        return dict(tp=tp, fp=fp, fn=fn, tn=tn, n=n,
                    accuracy=ratio(tp + tn, n), accuracy_ci=wilson(tp + tn, n),
                    precision=prec, precision_ci=wilson(tp, tp + fp),
                    recall=rec, recall_ci=wilson(tp, tp + fn),
                    specificity=spec, specificity_ci=wilson(tn, tn + fp),
                    f1=f1, balanced_accuracy=(rec + spec) / 2,
                    prevalence=ratio(tp + fn, n))

    def evaluate(self, thr: float, light: bool = False) -> dict:
        alarmed, events = self.alarms_at(thr)
        n_fa = int((~events["true"]).sum()) if len(events) else 0
        fa_hr = n_fa / self.nodrone_hours if self.nodrone_hours > 0 else float("nan")
        everything = np.ones(len(self.w), bool)
        rng_tab = self.pd_by_bin(everything, alarmed, "range_m", self.s.range_bins)
        res = dict(threshold=float(thr), fa_count=n_fa, fa_per_hour=fa_hr,
                   fa_per_hour_ci=poisson_rate_ci(n_fa, self.nodrone_hours),
                   detection_range_m=self.detection_range(rng_tab))
        conf = self.confusion(alarmed)
        res.update({k: conf[k] for k in ["recall", "precision", "f1"]})

        wind_rows = {}
        for wl in self.s.wind_labels:
            wm = self.w["wind_bin"].to_numpy() == wl
            hrs = self.nodrone_hours_by_wind.get(wl, 0.0)
            k = int(((~events["true"]) & (events["wind_bin"] == wl)).sum()) if len(events) else 0
            tab = self.pd_by_bin(wm, alarmed, "range_m", self.s.range_bins)
            c = self.confusion(alarmed, wm)
            wind_rows[wl] = dict(detection_range_m=self.detection_range(tab),
                                 fa_count=k, nodrone_hours=hrs,
                                 fa_per_hour=k / hrs if hrs > 0 else float("nan"),
                                 recall=c["recall"], precision=c["precision"], f1=c["f1"],
                                 drone_windows=c["tp"] + c["fn"], range_table=tab)
        res["by_wind"] = wind_rows
        if light:
            return res

        res["confusion"] = conf
        res["accuracy"] = conf["accuracy"]
        res["specificity"] = conf["specificity"]
        res["balanced_accuracy"] = conf["balanced_accuracy"]
        res["range_table"] = rng_tab
        snr_tab = self.pd_by_bin(everything, alarmed, "snr_db", self.s.snr_bins)
        res["snr_table"] = snr_tab
        res["min_detectable_snr_db"] = self.min_snr(snr_tab)
        pr = self.pass_results(events)
        res["passes"] = pr
        if len(pr):
            res["pass_pd"] = float(pr["detected"].mean())
            res["pass_pd_ci"] = wilson(int(pr["detected"].sum()), len(pr))
            inb = pr[pr["inbound"]]
            res["median_warning_time_s"] = float(inb["warning_time_s"].median()) if len(inb) else float("nan")
            res["inbound_passes"] = int(len(inb))
        else:
            res.update(pass_pd=float("nan"), pass_pd_ci=(float("nan"),) * 2,
                       median_warning_time_s=float("nan"), inbound_passes=0)
        calm, high = self.s.wind_labels[0], self.s.wind_labels[-1]
        rc, rh = wind_rows[calm]["detection_range_m"], wind_rows[high]["detection_range_m"]
        res["wind_range_retention"] = rh / rc if (rc and not math.isnan(rc) and not math.isnan(rh)) else float("nan")
        res["events"] = events
        res["alarmed"] = alarmed
        return res

    # ---------------------------------------------------------- sweep
    def candidate_thresholds(self, n: int = 200) -> np.ndarray:
        sc = np.unique(self.w["score"].to_numpy())
        if len(sc) > n:
            sc = np.unique(np.quantile(sc, np.linspace(0, 1, n)))
        top = sc.max() + max(1e-9, abs(sc.max()) * 1e-9)
        return np.r_[sc, top]

    def sweep(self, n: int = 200) -> pd.DataFrame:
        rows = []
        for t in self.candidate_thresholds(n):
            r = self.evaluate(float(t), light=True)
            row = {k: r[k] for k in ["threshold", "fa_per_hour", "fa_count", "recall", "precision",
                                     "f1", "detection_range_m"]}
            for wl, wr in r["by_wind"].items():
                row[f"detection_range_m@wind={wl}"] = wr["detection_range_m"]
                row[f"fa_per_hour@wind={wl}"] = wr["fa_per_hour"]
            rows.append(row)
        return pd.DataFrame(rows)

    def fa_matched_threshold(self, sweep: pd.DataFrame, target: float) -> tuple[float, bool]:
        """Threshold with the most recall while FA/hr <= target. Returns (threshold, reachable)."""
        ok = sweep[sweep["fa_per_hour"] <= target + 1e-12]
        if len(ok):
            best = ok.sort_values(["recall", "threshold"], ascending=[False, True]).iloc[0]
            return float(best["threshold"]), True
        best = sweep.sort_values(["fa_per_hour", "recall"], ascending=[True, False]).iloc[0]
        return float(best["threshold"]), False
