"""Adapter: spec -> features -> ECMModeling per segment -> normalized results dict.

SINGLE INTEGRATION POINT with the modeling engine. If the real ECMModeling's
signatures differ from the stub, this module is the only place to adjust.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from autocm.model_build import ECMModeling
from .features import build_frame
from .spec import ModelSpec


def load_config(path: str | Path = "challenger_runs/config.yaml") -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["_config_path"] = str(path)
    return cfg


def load_data(cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    df = pd.read_csv(d["path"], parse_dates=[d["date_col"]]).set_index(d["date_col"]).sort_index()
    return df


def _error_decomposition(bt: pd.DataFrame) -> dict:
    """Per-year and per-origin breakdown of dynamic-path forecast errors."""
    by_year = {}
    for year, g in bt.groupby(bt["date"].dt.year):
        by_year[int(year)] = {
            "bias": float(g["error"].mean()),          # >0 = overforecast
            "rmse": float(np.sqrt((g["error"] ** 2).mean())),
            "n": int(len(g)),
        }
    by_origin = [
        {"origin": str(o.date()), "rmse": float(np.sqrt((g["error"] ** 2).mean())),
         "bias": float(g["error"].mean())}
        for o, g in bt.groupby("origin")
    ]
    return {"by_year": by_year, "by_origin": by_origin}


def run_segment(raw: pd.DataFrame, spec: ModelSpec, target_col: str, cfg: dict) -> dict:
    frame = build_frame(raw, spec, target_col)
    m = cfg["model"]
    model = ECMModeling(
        data=frame,
        target=target_col,
        features=[f.name for f in spec.features],
        dummies=[d.name for d in spec.dummies],
        horizon=m["horizon"],
        backtest_window=m["backtest_window"],
        backtest_step=m["backtest_step"],
    )
    stats_df, coef_df, train_res, diagnostics = model.run()
    bt = train_res.attrs.get("backtest")
    if bt is None:                       # real class: backtest() is separate
        bt = model.backtest()

    stats = dict(zip(stats_df["stat"], stats_df["value"]))
    ect_row = coef_df[coef_df["type"] == "ect"].iloc[0]
    long_run = coef_df[coef_df["type"] == "long_run"].copy()
    long_run["term"] = long_run["term"].str.removeprefix("lr.")

    tr = train_res.dropna(subset=["fitted"])
    return {
        "stats": {k: (None if pd.isna(v) else float(v)) for k, v in stats.items()},
        "ect": {"coef": float(ect_row["coef"]), "se": float(ect_row["se"]),
                "pvalue": float(ect_row["pval"])},
        "coefficients": coef_df.assign(
            coef=coef_df["coef"].astype(float)).to_dict(orient="records"),
        "long_run": {r["term"]: {"coef": float(r["coef"]), "se": float(r["se"]),
                                 "pvalue": float(r["pval"])}
                     for _, r in long_run.iterrows()},
        "errors": _error_decomposition(bt),
        "backtest_records": bt.assign(origin=bt["origin"].astype(str),
                                      date=bt["date"].astype(str)).to_dict(orient="records"),
        "diagnostics": diagnostics,
        "train_res": {
            "dates": [str(d.date()) for d in tr.index],
            "actual": tr["actual"].round(6).tolist(),
            "fitted": tr["fitted"].round(6).tolist(),
            "resid": tr["resid"].round(6).tolist(),
            "ect": tr["ect"].round(6).tolist(),
        },
        "n_obs": int(len(frame)),
    }


def run_experiment(spec_path: str | Path, cfg: dict) -> dict:
    spec = ModelSpec.from_yaml(spec_path)
    errors = spec.validate()
    if errors:
        raise ValueError("invalid spec:\n  - " + "\n  - ".join(errors))

    raw = load_data(cfg)
    segments = {}
    for seg_name, target_col in cfg["data"]["segments"].items():
        segments[seg_name] = run_segment(raw, spec, target_col, cfg)

    results = {"experiment": spec.id, "spec": spec.to_dict(), "segments": segments}
    out_dir = Path(cfg["paths"]["experiments_dir"]) / spec.id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    if Path(spec_path).resolve() != (out_dir / "spec.yaml").resolve():
        spec.to_yaml(out_dir / "spec.yaml")
    return results
