"""HTML reporting: per-experiment report + all-trials dashboard.

Self-contained files (matplotlib figures embedded as base64 PNG) so they can be
opened anywhere / attached to review emails.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jinja2 import Template

SEG_COLORS = {"prime": "#1f77b4", "nearprime": "#ff7f0e", "subprime": "#d62728"}


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------ figures
def _fig_fit(seg: str, seg_res: dict) -> str:
    tr = seg_res["train_res"]
    dates = pd.to_datetime(tr["dates"])
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1, 1]})
    axes[0].plot(dates, tr["actual"], label="actual", color="black", lw=1.2)
    axes[0].plot(dates, tr["fitted"], label="fitted", color=SEG_COLORS.get(seg, "tab:blue"),
                 lw=1.0, alpha=0.8)
    axes[0].set_title(f"{seg}: actual vs fitted (levels)")
    axes[0].legend(loc="best", fontsize=8)
    axes[1].bar(dates, tr["resid"], width=20, color="gray")
    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].set_title("residuals (short-run equation)")
    axes[2].plot(dates, tr["ect"], color="purple", lw=1.0)
    axes[2].set_title("error-correction term path (y - θ'x)")
    fig.tight_layout()
    return _b64(fig)


def _fig_backtest(seg: str, seg_res: dict, champ_by_origin: list | None) -> str:
    bt = pd.DataFrame(seg_res["backtest_records"])
    bt["date"] = pd.to_datetime(bt["date"])
    fig, axes = plt.subplots(2, 1, figsize=(9, 6),
                             gridspec_kw={"height_ratios": [2, 1]})
    actual = bt.drop_duplicates("date").set_index("date")["actual"].sort_index()
    axes[0].plot(actual.index, actual.values, color="black", lw=1.4, label="actual")
    for i, (_, g) in enumerate(bt.groupby("origin")):
        axes[0].plot(g["date"], g["forecast"], color=SEG_COLORS.get(seg, "tab:blue"),
                     alpha=0.45, lw=0.9, label="12m dynamic forecasts" if i == 0 else None)
    axes[0].set_title(f"{seg}: rolling 12m out-of-sample forecasts vs actual")
    axes[0].legend(loc="best", fontsize=8)

    bo = pd.DataFrame(seg_res["errors"]["by_origin"])
    bo["origin"] = pd.to_datetime(bo["origin"])
    axes[1].bar(bo["origin"], bo["rmse"], width=40,
                color=SEG_COLORS.get(seg, "tab:blue"), alpha=0.7, label="challenger")
    if champ_by_origin:
        cb = pd.DataFrame(champ_by_origin)
        cb["origin"] = pd.to_datetime(cb["origin"])
        axes[1].plot(cb["origin"], cb["rmse"], color="black", lw=1.2, marker=".",
                     ms=3, label="champion")
    axes[1].set_title("RMSE by backtest origin (12m path)")
    axes[1].legend(loc="best", fontsize=8)
    fig.tight_layout()
    return _b64(fig)


# ----------------------------------------------------------- report template
REPORT_TMPL = Template("""<!doctype html><html><head><meta charset="utf-8">
<title>{{ r.experiment }}</title><style>
body{font-family:-apple-system,Segoe UI,sans-serif;margin:24px;max-width:1100px}
h1{font-size:22px} h2{font-size:18px;border-bottom:1px solid #ddd;padding-bottom:4px;margin-top:32px}
table{border-collapse:collapse;font-size:13px;margin:8px 0}
td,th{border:1px solid #ccc;padding:4px 8px;text-align:right}
th{background:#f2f2f2} td:first-child,th:first-child{text-align:left}
.promote{background:#e6f4e6;color:#1a7f1a;font-weight:600;padding:2px 8px;border-radius:4px}
.reject{background:#fbeaea;color:#b22222;font-weight:600;padding:2px 8px;border-radius:4px}
.warn{background:#fff6e0;color:#9a6700;font-weight:600;padding:2px 8px;border-radius:4px}
.ok{color:#1a7f1a}.bad{color:#b22222}
.rationale{background:#f7f7f9;border-left:3px solid #888;padding:8px 12px;white-space:pre-wrap}
img{max-width:100%}</style></head><body>
<h1>{{ r.experiment }} — {{ r.spec.title }}</h1>
<p><b>Change:</b> {{ r.spec.change }} <i>[{{ r.spec.change_type }}{% if r.spec.driver_changed %}, driver: {{ r.spec.driver_changed }}{% endif %}]</i>
{% if r.spec.parent %} | <b>Parent:</b> {{ r.spec.parent }}{% endif %}</p>
<div class="rationale"><b>Economic rationale</b><br>{{ r.spec.rationale }}</div>

<h2>Verdicts</h2>
<table><tr><th>segment</th><th>verdict</th><th>rmse (12m path)</th><th>champion</th>
<th>Δ%</th><th>DM p</th><th>ECT gate</th><th>signs</th><th>reasons</th></tr>
{% for seg, v in ev.verdicts.items() %}
<tr><td>{{ seg }}</td>
<td><span class="{{ 'promote' if v.verdict=='PROMOTE' else 'reject' }}">{{ v.verdict }}</span></td>
<td>{{ "%.4f"|format(v.rmse) if v.rmse is not none }}</td>
<td>{{ "%.4f"|format(v.champion_rmse) if v.champion_rmse else "—" }}</td>
<td>{{ "%+.2f"|format(v.delta_pct) if v.delta_pct is not none else "—" }}</td>
<td>{{ "%.3f"|format(v.dm_pvalue) if v.dm_pvalue is not none else "—" }}</td>
<td class="{{ 'ok' if v.gates.ect_ok else 'bad' }}">{{ v.gates.ect_detail }}</td>
<td class="{{ 'ok' if v.gates.sign_ok else 'bad' }}">{{ 'ok' if v.gates.sign_ok else v.gates.sign_failures|join('; ') }}</td>
<td style="text-align:left">{{ v.reasons|join('; ') }}</td></tr>
{% endfor %}</table>

<h2>Cross-segment monotonicity {% if ev.monotonicity.ok %}<span class="ok">(ok)</span>{% else %}<span class="warn">VIOLATED — review</span>{% endif %}</h2>
{% if ev.monotonicity.checks %}
<table><tr><th>feature</th><th>expected (|β| order)</th>{% for seg in segs %}<th>{{ seg }}</th>{% endfor %}<th>status</th></tr>
{% for c in ev.monotonicity.checks %}
<tr><td>{{ c.feature }}</td><td>{{ c.expected_order }}</td>
{% for seg in segs %}<td>{{ c.betas.get(seg, "—") }}</td>{% endfor %}
<td class="{{ 'ok' if c.ok else 'bad' }}">{{ 'ok' if c.ok else 'violated' }}</td></tr>
{% endfor %}</table>
{% else %}<p>No monotonicity-tracked features in this spec.</p>{% endif %}

{% for seg, s in r.segments.items() %}
<h2>{{ seg }}</h2>
<p><b>n_obs:</b> {{ s.n_obs }} | <b>adj R² (Δy):</b> {{ "%.3f"|format(s.stats.adj_r2_diff) }}
| <b>AIC:</b> {{ "%.1f"|format(s.stats.aic) }} | <b>origins:</b> {{ s.stats.n_origins }}</p>
<h3>Long-run coefficients (recovered θ = −δ/γ)</h3>
<table><tr><th>term</th><th>expected</th><th>coef</th><th>se</th><th>p</th></tr>
{% for f in r.spec.features %}{% set lr = s.long_run.get(f.name) %}{% if lr %}
<tr><td>{{ f.name }}</td><td>{{ f.expected_sign }}</td>
<td class="{{ 'bad' if (f.expected_sign=='+' and lr.coef<0) or (f.expected_sign=='-' and lr.coef>0) else '' }}">{{ "%+.4f"|format(lr.coef) }}</td>
<td>{{ "%.4f"|format(lr.se) }}</td><td>{{ "%.4f"|format(lr.pvalue) }}</td></tr>
{% endif %}{% endfor %}</table>
<h3>Short-run equation</h3>
<table><tr><th>term</th><th>coef</th><th>se</th><th>t</th><th>p</th></tr>
{% for c in s.coefficients if c.type in ('short_run','ect') %}
<tr><td>{{ c.term }}{{ ' (ECT)' if c.type=='ect' }}</td><td>{{ "%+.4f"|format(c.coef) }}</td>
<td>{{ "%.4f"|format(c.se) }}</td><td>{{ "%.2f"|format(c.tval) }}</td><td>{{ "%.4f"|format(c.pval) }}</td></tr>
{% endfor %}</table>
<h3>Residual diagnostics (informational)</h3>
<table><tr><th>test</th><th>stat</th><th>p-value</th><th></th></tr>
{% for name, t in s.diagnostics.items() %}
<tr><td>{{ name }}</td><td>{{ "%.2f"|format(t.stat) }}</td><td>{{ "%.4f"|format(t.pvalue) }}</td>
<td class="{{ 'bad' if t.pvalue < 0.05 else 'ok' }}">{{ 'warn' if t.pvalue < 0.05 else 'ok' }}</td></tr>
{% endfor %}</table>
<h3>Forecast errors by year (12m dynamic paths; bias &gt; 0 = overforecast)</h3>
<table><tr><th>year</th><th>bias</th><th>rmse</th><th>n</th></tr>
{% for y, e in s.errors.by_year.items() %}
<tr><td>{{ y }}</td><td class="{{ 'bad' if e.bias|abs > 0.25 else '' }}">{{ "%+.3f"|format(e.bias) }}</td>
<td>{{ "%.3f"|format(e.rmse) }}</td><td>{{ e.n }}</td></tr>
{% endfor %}</table>
<img src="data:image/png;base64,{{ figs[seg].fit }}">
<img src="data:image/png;base64,{{ figs[seg].bt }}">
{% endfor %}
</body></html>""")


def write_report(results: dict, evaluation: dict, cfg: dict) -> Path:
    figs = {}
    for seg, seg_res in results["segments"].items():
        champ_by_origin = None
        v = evaluation["verdicts"][seg]
        # champion per-origin RMSE overlay if a different champion exists
        from .evaluate import load_champions
        champ = load_champions(cfg).get(seg)
        if champ and champ["experiment"] != results["experiment"]:
            p = Path(champ["results_path"])
            if p.exists():
                champ_res = json.loads(p.read_text())
                champ_by_origin = champ_res["segments"][seg]["errors"]["by_origin"]
        figs[seg] = {"fit": _fig_fit(seg, seg_res),
                     "bt": _fig_backtest(seg, seg_res, champ_by_origin)}
    html = REPORT_TMPL.render(r=results, ev=evaluation, figs=figs,
                              segs=list(cfg["data"]["segments"]))
    out = Path(cfg["paths"]["experiments_dir"]) / results["experiment"] / "report.html"
    out.write_text(html)
    return out


# ---------------------------------------------------------------- dashboard
DASH_TMPL = Template("""<!doctype html><html><head><meta charset="utf-8">
<title>Challenger trials dashboard</title><style>
body{font-family:-apple-system,Segoe UI,sans-serif;margin:24px;max-width:1200px}
h1{font-size:22px} h2{font-size:18px;border-bottom:1px solid #ddd;padding-bottom:4px;margin-top:32px}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0;width:100%}
td,th{border:1px solid #ccc;padding:4px 7px;text-align:right}
th{background:#f2f2f2} td:first-child,th:first-child{text-align:left}
.promote{color:#1a7f1a;font-weight:700}.reject{color:#b22222}
.warn{color:#9a6700;font-weight:600} img{max-width:100%}</style></head><body>
<h1>Challenger trials dashboard</h1>
<p>{{ n_experiments }} experiments, {{ n_promotions }} promotions. Champions:
{% for seg, c in champions.items() %}<b>{{ seg }}</b>=<code>{{ c.experiment }}</code> ({{ "%.4f"|format(c.rmse) }}){{ ", " if not loop.last }}{% endfor %}</p>
<h2>RMSE trajectory (12m dynamic path, per segment)</h2>
<img src="data:image/png;base64,{{ trajectory_fig }}">
<h2>All trials</h2>
<table><tr><th>#</th><th>title</th><th>change</th><th>segment</th><th>rmse</th><th>Δ% vs champ</th>
<th>DM p</th><th>ECT</th><th>signs</th><th>mono</th><th>verdict</th><th>reasons</th><th>report</th></tr>
{% for row in rows %}
<tr><td>{{ row.experiment }}</td><td>{{ row.title }}</td><td>{{ row.change_type }}{% if row.driver %}/{{ row.driver }}{% endif %}</td>
<td>{{ row.segment }}</td><td>{{ row.rmse }}</td><td>{{ row.delta_pct }}</td><td>{{ row.dm_pvalue }}</td>
<td>{{ '✓' if row.ect_ok else '✗' }}</td><td>{{ '✓' if row.sign_ok else '✗' }}</td>
<td>{{ '✓' if row.monotonic_ok else '<span class=warn>!</span>' }}</td>
<td class="{{ 'promote' if row.verdict=='PROMOTE' else 'reject' }}">{{ row.verdict }}</td>
<td style="text-align:left">{{ row.reasons }}</td>
<td><a href="{{ row.report }}">open</a></td></tr>
{% endfor %}</table>
<h2>Hypothesis families (what's been tried)</h2>
<table><tr><th>change type</th><th>driver</th><th>trials</th><th>promotions</th><th>best Δ%</th></tr>
{% for f in families %}
<tr><td>{{ f.change_type }}</td><td>{{ f.driver or "—" }}</td><td>{{ f.trials }}</td>
<td class="{{ 'promote' if f.promotions else '' }}">{{ f.promotions }}</td><td>{{ f.best_delta }}</td></tr>
{% endfor %}</table>
</body></html>""")


def _fig_trajectory(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    exps = list(dict.fromkeys(df["experiment"]))
    xmap = {e: i for i, e in enumerate(exps)}
    for seg, g in df.groupby("segment"):
        g = g.copy()
        g["x"] = g["experiment"].map(xmap)
        g = g.sort_values("x")
        color = SEG_COLORS.get(seg, None)
        ax.plot(g["x"], g["rmse"], marker="o", ms=4, lw=0.8, alpha=0.6,
                color=color, label=seg)
        # stepped champion line: running best among promoted trials
        best, ys = np.inf, []
        for _, r in g.iterrows():
            if r["verdict"] == "PROMOTE" and pd.notna(r["rmse"]):
                best = min(best, r["rmse"])
            ys.append(best if np.isfinite(best) else np.nan)
        ax.step(g["x"], ys, where="post", color=color, lw=1.8)
        promo = g[g["verdict"] == "PROMOTE"]
        ax.scatter(promo["x"], promo["rmse"], marker="*", s=140, color=color, zorder=5)
    ax.set_xticks(range(len(exps)))
    ax.set_xticklabels(exps, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("rmse_12m_path")
    ax.legend(fontsize=9)
    ax.set_title("trial RMSE (dots), champion level (steps), promotions (stars)")
    fig.tight_layout()
    return _b64(fig)


def write_dashboard(cfg: dict) -> Path | None:
    lb_path = Path(cfg["paths"]["leaderboard_csv"])
    if not lb_path.exists():
        return None
    df = pd.read_csv(lb_path)
    from .evaluate import load_champions
    champions = load_champions(cfg)

    fam = []
    for (ct, drv), g in df.groupby(["change_type", df["driver"].fillna("")]):
        deltas = pd.to_numeric(g["delta_pct"], errors="coerce")
        fam.append({"change_type": ct, "driver": drv, "trials": g["experiment"].nunique(),
                    "promotions": int((g["verdict"] == "PROMOTE").sum()),
                    "best_delta": f"{deltas.min():+.2f}" if deltas.notna().any() else "—"})

    html = DASH_TMPL.render(
        n_experiments=df["experiment"].nunique(),
        n_promotions=int((df["verdict"] == "PROMOTE").sum()),
        champions=champions,
        trajectory_fig=_fig_trajectory(df),
        rows=df.fillna("").to_dict(orient="records"),
        families=fam,
    )
    out = Path(cfg["paths"]["dashboard_html"])
    out.write_text(html)
    return out
