"""Gates, sign checks, monotonicity warning, DM test, per-segment verdicts,
and champion/leaderboard/LESSONS bookkeeping.

Hard gates (REJECT regardless of score):
  - ECT coefficient negative AND p < gates.ect_pvalue
  - every long-run coefficient sign matches the spec's expected_sign ('any' skipped)
Win rule: gates pass AND rmse below that segment's champion -> PROMOTE (per segment).
Monotonicity across segments is a WARNING only.
"""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps


# ------------------------------------------------------------------ gates
def check_gates(seg_res: dict, spec: dict, cfg: dict) -> dict:
    g = cfg["gates"]
    ect = seg_res["ect"]
    ect_ok = ect["coef"] < 0 and ect["pvalue"] < g["ect_pvalue"]
    sign_failures = []
    if g.get("sign_check", True):
        for f in spec["features"]:
            exp = f["expected_sign"]
            if exp == "any":
                continue
            got = seg_res["long_run"].get(f["name"], {}).get("coef")
            if got is None:
                continue
            if (exp == "+" and got < 0) or (exp == "-" and got > 0):
                sign_failures.append(
                    f"{f['name']}: expected {exp}, estimated {got:+.4f}")
    return {
        "ect_ok": bool(ect_ok),
        "ect_detail": f"coef={ect['coef']:+.4f}, p={ect['pvalue']:.4f}",
        "sign_ok": not sign_failures,
        "sign_failures": sign_failures,
        "pass": bool(ect_ok and not sign_failures),
    }


# ------------------------------------------------------------ monotonicity
def check_monotonicity(results: dict, cfg: dict) -> list[dict]:
    """|long-run beta| expected non-decreasing along monotonicity.segment_order
    for features whose name contains a configured driver substring."""
    mono_cfg = cfg.get("monotonicity", {})
    order = mono_cfg.get("segment_order", [])
    checks = []
    feature_names = {f["name"] for f in results["spec"]["features"]}
    for drv in mono_cfg.get("drivers", []):
        matched = sorted(n for n in feature_names if drv in n)
        for name in matched:
            betas = {}
            for seg in order:
                lr = results["segments"].get(seg, {}).get("long_run", {}).get(name)
                if lr:
                    betas[seg] = abs(lr["coef"])
            if len(betas) < 2:
                continue
            vals = [betas[s] for s in order if s in betas]
            ok = all(a <= b + 1e-12 for a, b in zip(vals, vals[1:]))
            checks.append({"feature": name, "ok": bool(ok),
                           "betas": {s: round(b, 4) for s, b in betas.items()},
                           "expected_order": " <= ".join(order)})
    return checks


# ---------------------------------------------------------------- DM test
def diebold_mariano(e1: pd.DataFrame, e2: pd.DataFrame, horizon: int) -> float | None:
    """DM test on squared errors of matched (origin, date) forecasts.
    Newey-West variance with lag horizon-1, Harvey small-sample adjustment.
    Returns p-value (H1: challenger more accurate), or None if not computable."""
    m = pd.merge(e1, e2, on=["origin", "date"], suffixes=("_c", "_b"))
    if len(m) < 20:
        return None
    d = m["error_c"] ** 2 - m["error_b"] ** 2     # <0 -> challenger better
    n = len(d)
    dbar = d.mean()
    dd = d - dbar
    lag = min(horizon - 1, n - 2)
    var = float(dd @ dd) / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        var += 2 * w * float(dd.iloc[k:].values @ dd.iloc[:-k].values) / n
    if var <= 0:
        return None
    dm = dbar / np.sqrt(var / n)
    h = horizon
    adj = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)  # Harvey adjustment
    return float(sps.t.cdf(dm * adj, df=n - 1))           # one-sided: challenger better


# ----------------------------------------------------------- champion state
def load_champions(cfg: dict) -> dict:
    p = Path(cfg["paths"]["champions_json"])
    return json.loads(p.read_text()) if p.exists() else {}


def save_champions(champions: dict, cfg: dict):
    Path(cfg["paths"]["champions_json"]).write_text(json.dumps(champions, indent=1))
    lines = ["# Current champions (per segment)", ""]
    for seg, c in champions.items():
        lines.append(f"- **{seg}**: `{c['experiment']}` — {c['title']} "
                     f"(rmse_12m_path = {c['rmse']:.4f}, promoted {c['promoted_on']})")
    lines.append("")
    Path(cfg["paths"]["champions_md"]).write_text("\n".join(lines))


# ----------------------------------------------------------------- verdict
def evaluate_experiment(results: dict, cfg: dict) -> dict:
    """Per-segment verdicts vs current champions. Updates champions/leaderboard/LESSONS."""
    spec = results["spec"]
    metric = cfg["win"]["metric"]
    horizon = cfg["model"]["horizon"]
    champions = load_champions(cfg)
    mono = check_monotonicity(results, cfg)
    mono_ok = all(c["ok"] for c in mono) if mono else True

    verdicts = {}
    for seg, seg_res in results["segments"].items():
        gates = check_gates(seg_res, spec, cfg)
        rmse = seg_res["stats"].get(metric)
        champ = champions.get(seg)
        champ_rmse = champ["rmse"] if champ else None
        dm_p = None
        n_common = None
        # compare on the INTERSECTION of backtest (origin, date) pairs — RMSEs
        # over different origin sets are not comparable
        if champ and champ.get("results_path") and Path(champ["results_path"]).exists():
            champ_res = json.loads(Path(champ["results_path"]).read_text())
            if seg in champ_res["segments"]:
                e_c = pd.DataFrame(seg_res["backtest_records"])[["origin", "date", "error"]]
                e_b = pd.DataFrame(champ_res["segments"][seg]["backtest_records"])[["origin", "date", "error"]]
                m = pd.merge(e_c, e_b, on=["origin", "date"], suffixes=("_c", "_b"))
                if len(m):
                    rmse = float(np.sqrt((m["error_c"] ** 2).mean()))
                    champ_rmse = float(np.sqrt((m["error_b"] ** 2).mean()))
                    n_common = int(m["origin"].nunique())
                    dm_p = diebold_mariano(e_c, e_b, horizon)

        reasons = []
        if not gates["ect_ok"]:
            reasons.append(f"ECT gate failed ({gates['ect_detail']})")
        reasons += [f"wrong sign — {s}" for s in gates["sign_failures"]]
        if gates["pass"]:
            if champ is None:
                verdict = "PROMOTE"
                reasons.append("initial champion")
            elif rmse is not None and rmse < champ_rmse:
                verdict = "PROMOTE"
                reasons.append(f"rmse {rmse:.4f} < champion {champ_rmse:.4f}"
                               + (f" on {n_common} common origins" if n_common else "")
                               + (f" (DM p={dm_p:.3f})" if dm_p is not None else ""))
            else:
                verdict = "REJECT"
                reasons.append(f"rmse {rmse:.4f} >= champion {champ_rmse:.4f}"
                               + (f" on {n_common} common origins" if n_common else ""))
        else:
            verdict = "REJECT"

        verdicts[seg] = {
            "verdict": verdict, "rmse": rmse, "champion_rmse": champ_rmse,
            "delta_pct": (100 * (rmse - champ_rmse) / champ_rmse
                          if rmse is not None and champ_rmse else None),
            "dm_pvalue": dm_p, "gates": gates, "reasons": reasons,
        }
        if verdict == "PROMOTE":
            champions[seg] = {
                "experiment": results["experiment"], "title": spec["title"],
                # stored value = full-sample metric (stable display); comparisons
                # always recompute on common origins from results.json
                "rmse": seg_res["stats"].get(metric), "promoted_on": str(date.today()),
                "results_path": str(Path(cfg["paths"]["experiments_dir"])
                                    / results["experiment"] / "results.json"),
            }

    evaluation = {"experiment": results["experiment"], "verdicts": verdicts,
                  "monotonicity": {"ok": mono_ok, "checks": mono}}
    save_champions(champions, cfg)
    _append_leaderboard(results, evaluation, cfg)
    _append_lessons(results, evaluation, cfg)
    out_dir = Path(cfg["paths"]["experiments_dir"]) / results["experiment"]
    (out_dir / "evaluation.json").write_text(json.dumps(evaluation, indent=1))
    return evaluation


# -------------------------------------------------------------- leaderboard
LEADERBOARD_COLS = ["experiment", "segment", "change_type", "driver", "title", "rmse",
                    "champion_rmse", "delta_pct", "ect_ok", "sign_ok", "monotonic_ok",
                    "dm_pvalue", "verdict", "reasons", "report"]


def _append_leaderboard(results: dict, evaluation: dict, cfg: dict):
    path = Path(cfg["paths"]["leaderboard_csv"])
    new = not path.exists()
    spec = results["spec"]
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LEADERBOARD_COLS)
        if new:
            w.writeheader()
        for seg, v in evaluation["verdicts"].items():
            w.writerow({
                "experiment": results["experiment"], "segment": seg,
                "change_type": spec["change_type"], "driver": spec.get("driver_changed") or "",
                "title": spec["title"],
                "rmse": f"{v['rmse']:.4f}" if v["rmse"] is not None else "",
                "champion_rmse": f"{v['champion_rmse']:.4f}" if v["champion_rmse"] else "",
                "delta_pct": f"{v['delta_pct']:+.2f}" if v["delta_pct"] is not None else "",
                "ect_ok": v["gates"]["ect_ok"], "sign_ok": v["gates"]["sign_ok"],
                "monotonic_ok": evaluation["monotonicity"]["ok"],
                "dm_pvalue": f"{v['dm_pvalue']:.3f}" if v["dm_pvalue"] is not None else "",
                "verdict": v["verdict"], "reasons": "; ".join(v["reasons"]),
                "report": f"experiments/{results['experiment']}/report.html",
            })
    _rewrite_leaderboard_md(cfg)


def _rewrite_leaderboard_md(cfg: dict):
    df = pd.read_csv(cfg["paths"]["leaderboard_csv"]).fillna("")
    cols = list(df.columns)
    md = ["# Trials leaderboard", "",
          "| " + " | ".join(cols) + " |",
          "| " + " | ".join("---" for _ in cols) + " |"]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    Path(cfg["paths"]["leaderboard_md"]).write_text("\n".join(md) + "\n")


def _append_lessons(results: dict, evaluation: dict, cfg: dict):
    path = Path(cfg["paths"]["lessons_md"])
    if not path.exists():
        path.write_text("# Lessons learned\n\nAuto-appended verdicts + human feedback. "
                        "The /improve-ecm skill reads this before every hypothesis.\n")
    spec = results["spec"]
    lines = [f"\n## {results['experiment']} ({date.today()})",
             f"- change: {spec['change']} [{spec['change_type']}"
             + (f", driver={spec['driver_changed']}" if spec.get("driver_changed") else "") + "]"]
    for seg, v in evaluation["verdicts"].items():
        lines.append(f"- {seg}: **{v['verdict']}** — {'; '.join(v['reasons'])}")
    if not evaluation["monotonicity"]["ok"]:
        bad = [c for c in evaluation["monotonicity"]["checks"] if not c["ok"]]
        for c in bad:
            lines.append(f"- WARNING monotonicity violated for {c['feature']}: {c['betas']}")
    with path.open("a") as fh:
        fh.write("\n".join(lines) + "\n")
