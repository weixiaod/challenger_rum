"""PLACEHOLDER stub for the real ECMModeling class (work repo: src/autocm/model_build).

Mirrors the real interface so the challenger layer can be developed against it:
    fit(), coef_df, predict(), backtest(), compute_residual_diagnositcs(),
    run() -> (stats_df, coef_df, train_res, diagnostics)

One-step ECM:
    dy_t = alpha + sum_i beta_i * dx_{i,t} + gamma * y_{t-1} + sum_i delta_i * x_{i,t-1}
           + dummy terms + eps_t
Long-run betas recovered as theta_i = -delta_i / gamma (delta-method SEs).

INTEGRATION: replace this module's import with the real class. The only consumer is
autocm.challenger.runner — adjust signatures there if the real class differs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


class ECMModeling:
    def __init__(
        self,
        data: pd.DataFrame,
        target: str,
        features: list[str],
        dummies: list[str] | None = None,
        horizon: int = 12,
        backtest_window: int = 120,
        backtest_step: int = 3,
    ):
        self.data = data.copy()
        self.target = target
        self.features = list(features)
        self.dummies = list(dummies or [])
        self.horizon = horizon
        self.backtest_window = backtest_window
        self.backtest_step = backtest_step

        self.coef_df: pd.DataFrame | None = None
        self.params_: dict | None = None
        self._train_res: pd.DataFrame | None = None

    # ------------------------------------------------------------------ fit
    def _design(self, df: pd.DataFrame):
        y = df[self.target]
        dy = y.diff()
        cols, names = [], []
        cols.append(pd.Series(1.0, index=df.index)); names.append("const")
        for f in self.features:
            cols.append(df[f].diff()); names.append(f"d.{f}")
        cols.append(y.shift(1)); names.append(f"l.{self.target}")
        for f in self.features:
            cols.append(df[f].shift(1)); names.append(f"l.{f}")
        for d in self.dummies:
            cols.append(df[d].astype(float)); names.append(d)
        X = pd.concat(cols, axis=1)
        X.columns = names
        frame = pd.concat([dy.rename("dy"), X], axis=1).dropna()
        return frame["dy"], frame.drop(columns="dy")

    def fit(self, df: pd.DataFrame | None = None):
        df = self.data if df is None else df
        y, X = self._design(df)
        # drop zero-variance columns (e.g., an event dummy outside the training
        # window) — unidentified, and they make X'X singular. predict() treats
        # their coefficients as 0.
        dropped = [c for c in X.columns if c != "const" and X[c].std() < 1e-12]
        X = X.drop(columns=dropped)
        Xv, yv = X.values, y.values
        beta, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
        resid = yv - Xv @ beta
        n, k = Xv.shape
        sigma2 = resid @ resid / (n - k)
        cov = sigma2 * np.linalg.inv(Xv.T @ Xv)
        se = np.sqrt(np.diag(cov))
        tval = beta / se
        pval = 2 * stats.t.sf(np.abs(tval), df=n - k)

        names = list(X.columns)
        rows = []
        for i, nm in enumerate(names):
            kind = ("ect" if nm == f"l.{self.target}"
                    else "short_run" if nm.startswith("d.") or nm == "const" or nm in self.dummies
                    else "lr_level")
            rows.append({"term": nm, "type": kind, "coef": beta[i], "se": se[i],
                         "tval": tval[i], "pval": pval[i]})

        # recover long-run betas: theta_i = -delta_i / gamma, delta-method SE
        ig = names.index(f"l.{self.target}")
        g, vg = beta[ig], cov[ig, ig]
        for f in self.features:
            if f"l.{f}" not in names:   # feature constant in this window — theta unidentified
                continue
            idx = names.index(f"l.{f}")
            d, vd, cdg = beta[idx], cov[idx, idx], cov[idx, ig]
            theta = -d / g
            vtheta = vd / g**2 + d**2 * vg / g**4 - 2 * d * cdg / g**3
            se_t = np.sqrt(max(vtheta, 0.0))
            t_t = theta / se_t if se_t > 0 else np.nan
            rows.append({"term": f"lr.{f}", "type": "long_run", "coef": theta, "se": se_t,
                         "tval": t_t, "pval": 2 * stats.t.sf(abs(t_t), df=n - k) if se_t > 0 else np.nan})

        self.coef_df = pd.DataFrame(rows)
        self.params_ = {"names": names, "beta": beta, "cov": cov, "sigma2": sigma2,
                        "n": n, "k": k, "index": y.index}

        fitted_dy = pd.Series(Xv @ beta, index=y.index)
        actual = df.loc[y.index, self.target]
        train_res = pd.DataFrame({
            "actual": actual,
            "fitted": actual.shift(1) + fitted_dy,
            "d_actual": y,
            "d_fitted": fitted_dy,
            "resid": pd.Series(resid, index=y.index),
        })
        # error-correction term path: y_{t-1} - theta' x_{t-1}
        lr_rows = self.coef_df[self.coef_df["type"] == "long_run"].set_index("term")["coef"]
        thetas = {f: float(lr_rows.get(f"lr.{f}", 0.0)) for f in self.features}
        ect = df[self.target].shift(1).loc[y.index].copy()
        for f, th in thetas.items():
            ect = ect - th * df[f].shift(1).loc[y.index]
        train_res["ect"] = ect
        self._train_res = train_res
        return self

    # -------------------------------------------------------------- predict
    def predict(self, df: pd.DataFrame, start_idx: int, horizon: int | None = None) -> pd.Series:
        """Dynamic level forecast for df.index[start_idx : start_idx+horizon],
        conditioning on actual exogenous paths and the last observed target level."""
        assert self.params_ is not None, "call fit() first"
        horizon = horizon or self.horizon
        names, beta = self.params_["names"], self.params_["beta"]
        bm = dict(zip(names, beta))   # columns dropped in fit() default to 0
        y_prev = df[self.target].iloc[start_idx - 1]
        out_idx = df.index[start_idx: start_idx + horizon]
        preds = []
        for t in out_idx:
            i = df.index.get_loc(t)
            dy = bm["const"]
            for f in self.features:
                dy += bm.get(f"d.{f}", 0.0) * (df[f].iloc[i] - df[f].iloc[i - 1])
                dy += bm.get(f"l.{f}", 0.0) * df[f].iloc[i - 1]
            dy += bm[f"l.{self.target}"] * y_prev
            for d in self.dummies:
                dy += bm.get(d, 0.0) * df[d].iloc[i]
            y_prev = y_prev + dy
            preds.append(y_prev)
        return pd.Series(preds, index=out_idx, name="forecast")

    # ------------------------------------------------------------- backtest
    def backtest(self) -> pd.DataFrame:
        """Rolling fixed-window dynamic 12m backtest.
        Returns long DataFrame: origin, date, h, actual, forecast, error."""
        df = self.data
        n = len(df)
        rows = []
        # origin grid anchored to the END of the sample so different specs
        # (whose transforms may shave leading rows) share the same origin dates
        last_origin = n - self.horizon
        origins = [o for o in range(self.backtest_window, last_origin + 1)
                   if (last_origin - o) % self.backtest_step == 0]
        for o in origins:
            train = df.iloc[o - self.backtest_window: o]
            m = ECMModeling(train, self.target, self.features, self.dummies,
                            self.horizon, self.backtest_window, self.backtest_step)
            try:
                m.fit()
            except np.linalg.LinAlgError:
                continue
            fc = m.predict(df, start_idx=o, horizon=self.horizon)
            actual = df[self.target].loc[fc.index]
            for h, (dt, f, a) in enumerate(zip(fc.index, fc.values, actual.values), start=1):
                rows.append({"origin": df.index[o - 1], "date": dt, "h": h,
                             "actual": a, "forecast": f, "error": f - a})
        return pd.DataFrame(rows)

    # ---------------------------------------------------------- diagnostics
    def compute_residual_diagnositcs(self) -> dict:
        """(sic — name matches the real class) Residual tests on the fitted model."""
        assert self._train_res is not None, "call fit() first"
        r = self._train_res["resid"].dropna().values
        out = {}
        out["ljung_box_12"] = self._ljung_box(r, 12)
        jb = stats.jarque_bera(r)
        out["jarque_bera"] = {"stat": float(jb.statistic), "pvalue": float(jb.pvalue)}
        out["arch_lb_12"] = self._ljung_box(r**2 - np.mean(r**2), 12)
        return out

    @staticmethod
    def _ljung_box(x: np.ndarray, lags: int) -> dict:
        n = len(x)
        xd = x - x.mean()
        denom = xd @ xd
        q = 0.0
        for k in range(1, lags + 1):
            rk = (xd[k:] @ xd[:-k]) / denom
            q += rk**2 / (n - k)
        q *= n * (n + 2)
        return {"stat": float(q), "pvalue": float(stats.chi2.sf(q, lags))}

    # ----------------------------------------------------------------- run
    def run(self):
        """Fit + backtest + diagnostics.
        Returns (stats_df, coef_df, train_res, diagnostics)."""
        self.fit()
        bt = self.backtest()
        r = self._train_res["resid"].dropna()
        n, k = self.params_["n"], self.params_["k"]
        ssr = float(r @ r)
        sst = float(((self._train_res["d_actual"] - self._train_res["d_actual"].mean()) ** 2).sum())
        r2 = 1 - ssr / sst
        stats_rows = {
            "n_obs": n,
            "r2_diff": r2,
            "adj_r2_diff": 1 - (1 - r2) * (n - 1) / (n - k),
            "aic": n * np.log(ssr / n) + 2 * k,
            "bic": n * np.log(ssr / n) + k * np.log(n),
            "rmse_12m_path": float(np.sqrt((bt["error"] ** 2).mean())) if len(bt) else np.nan,
            "rmse_h12": float(np.sqrt((bt.loc[bt.h == self.horizon, "error"] ** 2).mean())) if len(bt) else np.nan,
            "mae_12m_path": float(bt["error"].abs().mean()) if len(bt) else np.nan,
            "n_origins": int(bt["origin"].nunique()) if len(bt) else 0,
        }
        stats_df = pd.DataFrame({"stat": list(stats_rows), "value": list(stats_rows.values())})
        diagnostics = self.compute_residual_diagnositcs()
        train_res = self._train_res.copy()
        train_res.attrs["backtest"] = bt
        return stats_df, self.coef_df.copy(), train_res, diagnostics
