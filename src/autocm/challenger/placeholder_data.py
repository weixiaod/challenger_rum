"""Synthetic 2007-2024 monthly econ inputs + segment APRs.

PLACEHOLDER until the real econ file is wired in (challenger_runs/config.yaml -> data.path).
Driver paths are stylized versions of history (GFC, ZIRP, 2020 spike, 2022-23 hikes).
APRs are generated as partial-adjustment (ECM-consistent) processes with long-run betas
ordered by segment, plus a PLANTED nonlinearity for the agent to discover:
subprime (and mildly near-prime) unemployment sensitivity steepens above 6%.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

SEED = 42


def _anchored_path(dates: pd.DatetimeIndex, anchors: dict[str, float],
                   noise_sd: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(len(dates))
    at = [dates.get_loc(pd.Timestamp(k)) for k in anchors]
    path = PchipInterpolator(at, list(anchors.values()))(t)
    noise = rng.normal(0, noise_sd, len(t)).cumsum() * 0.15
    return np.clip(path + noise - noise.mean(), 0.05, None)


def make_data() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2007-01-01", "2024-12-01", freq="MS")

    t2y = _anchored_path(dates, {
        "2007-01-01": 4.8, "2008-01-01": 2.2, "2009-01-01": 0.8, "2011-06-01": 0.4,
        "2013-01-01": 0.25, "2015-01-01": 0.6, "2017-01-01": 1.2, "2018-12-01": 2.9,
        "2019-12-01": 1.6, "2020-04-01": 0.2, "2021-12-01": 0.7, "2022-12-01": 4.4,
        "2023-06-01": 4.9, "2024-12-01": 4.2,
    }, 0.10, rng)

    unrate = _anchored_path(dates, {
        "2007-01-01": 4.6, "2008-06-01": 5.6, "2009-10-01": 10.0, "2011-01-01": 9.1,
        "2013-01-01": 8.0, "2016-01-01": 4.9, "2019-12-01": 3.5, "2020-03-01": 4.4,
        "2020-04-01": 14.7, "2020-08-01": 8.4, "2021-06-01": 5.9, "2022-06-01": 3.6,
        "2024-12-01": 4.1,
    }, 0.06, rng)

    bbb = _anchored_path(dates, {
        "2007-01-01": 1.4, "2008-03-01": 3.0, "2008-11-01": 7.8, "2010-01-01": 2.8,
        "2012-06-01": 3.2, "2014-06-01": 1.5, "2016-02-01": 3.5, "2018-01-01": 1.5,
        "2019-12-01": 1.6, "2020-04-01": 4.0, "2021-12-01": 1.2, "2023-03-01": 2.0,
        "2024-12-01": 1.3,
    }, 0.05, rng)

    # long-run APR targets; unemployment effect has a planted kink above 6%
    un_excess = np.maximum(unrate - 6.0, 0.0)
    segments = {
        # const, b_t2y, b_un, b_un_excess, b_bbb, adjustment speed, noise sd
        "apr_prime":     (4.0, 0.90, 0.10, 0.00, 0.30, 0.20, 0.04),
        "apr_nearprime": (8.0, 1.00, 0.20, 0.10, 0.55, 0.15, 0.06),
        "apr_subprime":  (13.0, 1.10, 0.35, 0.25, 0.85, 0.12, 0.09),
    }
    out = {"t2y": t2y, "unrate": unrate, "bbb_spread": bbb}
    for name, (c, b1, b2, b2x, b3, speed, sd) in segments.items():
        ystar = c + b1 * t2y + b2 * unrate + b2x * un_excess + b3 * bbb
        y = np.empty(len(dates))
        y[0] = ystar[0]
        eps = rng.normal(0, sd, len(dates))
        for t in range(1, len(dates)):
            y[t] = y[t - 1] + speed * (ystar[t] - y[t - 1]) + eps[t]
        out[name] = y

    df = pd.DataFrame(out, index=dates)
    df.index.name = "date"
    return df


def main(path: str):
    df = make_data()
    df.to_csv(path)
    print(f"wrote {len(df)} monthly rows ({df.index[0]:%Y-%m} .. {df.index[-1]:%Y-%m}) -> {path}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "challenger_runs/data/placeholder_econs.csv")
