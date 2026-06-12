"""Feature engineering: ModelSpec -> model input frame for ECMModeling.

All engineered features are produced as LEVEL series; the one-step ECM
internally uses their first differences (short-run) and lagged levels (long-run).
Asymmetric betas use the Granger-Lee decomposition: cumulative positive vs
negative monthly changes, so d(pos_cum) = max(dx, 0).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .spec import ModelSpec, Feature, Dummy


def build_feature(df: pd.DataFrame, f: Feature) -> pd.Series:
    x = df[f.driver]
    t = f.transform
    if t == "level":
        s = x
    elif t == "lag":
        s = x.shift(int(f.params["k"]))
    elif t == "diff":
        s = x.diff(int(f.params["k"]))
    elif t == "ma":
        s = x.rolling(int(f.params["window"])).mean()
    elif t == "spline_below":
        s = np.minimum(x, float(f.params["knot"]))
    elif t == "spline_above":
        s = np.maximum(x - float(f.params["knot"]), 0.0)
    elif t == "pos_cum":
        s = x.diff().clip(lower=0).fillna(0).cumsum() + x.iloc[0]
    elif t == "neg_cum":
        s = x.diff().clip(upper=0).fillna(0).cumsum()
    else:
        raise ValueError(f"unknown transform: {t}")
    return s.rename(f.name)


def build_dummy(index: pd.DatetimeIndex, d: Dummy) -> pd.Series:
    start = pd.Timestamp(d.start + "-01") if len(d.start) == 7 else pd.Timestamp(d.start)
    end = pd.Timestamp(d.end + "-01") if len(d.end) == 7 else pd.Timestamp(d.end)
    return pd.Series(((index >= start) & (index <= end)).astype(float), index=index, name=d.name)


def build_frame(raw: pd.DataFrame, spec: ModelSpec, target_col: str) -> pd.DataFrame:
    """Date-indexed frame: target + engineered features + dummies, NaN rows dropped."""
    cols = [raw[target_col]]
    cols += [build_feature(raw, f) for f in spec.features]
    cols += [build_dummy(raw.index, d) for d in spec.dummies]
    return pd.concat(cols, axis=1).dropna()
