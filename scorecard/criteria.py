"""Judge a set of results against criteria.yaml: hard constraints and competing measures."""
from __future__ import annotations

import math

PASS, PASS_ND, FAIL, NO_DATA, NOT_CHECKED = "PASS", "PASS*", "FAIL", "NO DATA", "NOT CHECKED"

# Metrics whose confidence interval lives under "<metric>_ci" in the results
_CI_KEYS = {"recall": ("confusion", "recall_ci"), "precision": ("confusion", "precision_ci"),
            "accuracy": ("confusion", "accuracy_ci"), "specificity": ("confusion", "specificity_ci"),
            "fa_per_hour": (None, "fa_per_hour_ci"), "pass_pd": (None, "pass_pd_ci")}


def get_metric(res: dict, name: str):
    """Look up a metric by name. "metric@wind=high" reads the high-wind breakdown."""
    if "@wind=" in name:
        base, wl = name.split("@wind=")
        return res.get("by_wind", {}).get(wl, {}).get(base)
    if name in res:
        return res[name]
    return res.get("confusion", {}).get(name)


def get_ci(res: dict, name: str):
    if name not in _CI_KEYS:
        return None
    parent, key = _CI_KEYS[name]
    src = res.get(parent, {}) if parent else res
    ci = src.get(key)
    if ci is None or any(c is None or (isinstance(c, float) and math.isnan(c)) for c in ci):
        return None
    return tuple(ci)


def _isnan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def judge_hard(res: dict, c: dict) -> dict:
    v = get_metric(res, c["metric"])
    op, req = c["op"], c["value"]
    out = dict(id=c["id"], name=c["name"], metric=c["metric"], op=op, required=req,
               value=v, ci=get_ci(res, c["metric"]), rationale=c.get("rationale", ""))
    if _isnan(v):
        out["status"] = NOT_CHECKED if c["metric"] == "real_time_factor" else NO_DATA
        return out
    ok = {"==": v == req, ">=": v >= req, "<=": v <= req}[op]
    if not ok:
        out["status"] = FAIL
        return out
    ci = out["ci"]
    demonstrated = True
    if ci is not None:
        demonstrated = ci[0] >= req if op == ">=" else (ci[1] <= req if op == "<=" else True)
    out["status"] = PASS if demonstrated else PASS_ND
    return out


def judge_competing(res: dict, c: dict) -> dict:
    v = get_metric(res, c["metric"])
    thr, obj = float(c["threshold"]), float(c["objective"])
    if _isnan(v):
        s = 0.0
        note = "no data, scored 0"
    else:
        s = (float(v) - thr) / (obj - thr) if obj != thr else float(v >= thr)
        s = min(1.0, max(0.0, s))
        note = ""
    return dict(id=c["id"], name=c["name"], metric=c["metric"], direction=c["direction"],
                threshold=thr, objective=obj, weight=float(c["weight"]), value=v,
                score=s, note=note)


def judge(res: dict, criteria: dict) -> dict:
    hard = [judge_hard(res, c) for c in criteria.get("hard_constraints", [])]
    comp = [judge_competing(res, c) for c in criteria.get("competing_measures", [])]
    # A system that never alarms has zero false alarms for free; don't reward that.
    rec = get_metric(res, "recall")
    if _isnan(rec) or rec == 0:
        for c in comp:
            if c["metric"].startswith("fa_per_hour"):
                c["score"], c["note"] = 0.0, "system never alarms at this threshold, so no credit"
    total_w = sum(c["weight"] for c in comp) or 1.0
    score = 100 * sum(c["score"] * c["weight"] for c in comp) / total_w

    statuses = [h["status"] for h in hard]
    if FAIL in statuses:
        verdict, tone = "NOT GOOD ENOUGH", "critical"
        why = "Fails: " + ", ".join(f'{h["id"]} {h["name"]}' for h in hard if h["status"] == FAIL)
    elif NO_DATA in statuses:
        verdict, tone = "INCOMPLETE", "warning"
        why = "Can't judge yet. Missing data for: " + ", ".join(
            f'{h["id"]} {h["name"]}' for h in hard if h["status"] == NO_DATA)
    elif PASS_ND in statuses:
        verdict, tone = "GOOD ENOUGH, NOT YET DEMONSTRATED", "warning"
        why = ("Meets every hard constraint, but the 95% confidence bound doesn't clear the line for: "
               + ", ".join(f'{h["id"]}' for h in hard if h["status"] == PASS_ND)
               + ". Collect more data before claiming it.")
    else:
        verdict, tone = "GOOD ENOUGH", "good"
        why = "Meets every hard constraint at 95% confidence."
    return dict(verdict=verdict, tone=tone, why=why, hard=hard, competing=comp,
                competing_score=score)
