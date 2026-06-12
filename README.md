# ECM Challenger Improvement Agent

Agentic champion/challenger loop for the auto-loan-APR error correction models
(prime / near-prime / subprime). Claude (via the `/improve-ecm` skill) proposes one
economically-justified feature-engineering change per iteration; a deterministic Python
layer estimates it through `ECMModeling`, applies hard gates (ECT negative+significant,
coefficient signs match stated expectations), backtests rolling 12-month dynamic
forecasts, and promotes per segment on any RMSE improvement over common backtest origins.

## Layout

- `src/autocm/model_build/` — **placeholder stub** of the real `ECMModeling`
  (same interface: `fit`, `predict`, `backtest`, `compute_residual_diagnositcs`,
  `run() -> (stats_df, coef_df, train_res, diagnostics)`).
- `src/autocm/challenger/` — the agentic layer:
  `spec.py` (hypothesis YAML), `features.py` (lag/diff/ma/spline/asymmetric/dummy
  transforms), `runner.py` (**single integration point** with `ECMModeling`),
  `evaluate.py` (gates, sign checks, monotonicity warning, Diebold-Mariano,
  per-segment verdicts), `report.py` (per-experiment HTML + trials dashboard), `cli.py`.
- `challenger_runs/` — config + all run artifacts: `experiments/NNN_*/`
  (spec.yaml, results.json, report.html), `leaderboard.csv/md`,
  `trials_dashboard.html`, `CHAMPIONS.md`, `LESSONS.md` (cross-session memory).
- `.claude/skills/improve-ecm/` — the agent loop. Run `/improve-ecm` in Claude Code.

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python -m autocm.challenger.cli make-data        # placeholder data
PYTHONPATH=src .venv/bin/python -m autocm.challenger.cli run-experiment \
    challenger_runs/experiments/000_champion/spec.yaml                    # init champion
# then in Claude Code:  /improve-ecm
```

## Integrating into the work repo

1. Copy `src/autocm/challenger/`, `challenger_runs/`, and `.claude/skills/improve-ecm/`
   into the work repo (challenger sits next to the real `model_build`).
2. Delete the stub `src/autocm/model_build/` from this copy — `runner.py` imports
   `from autocm.model_build import ECMModeling`, which will now resolve to the real class.
   If the real signatures differ, **`runner.py:run_segment` is the only place to adjust.**
3. Point `challenger_runs/config.yaml` `data.path` at the real econ file and set the
   segment APR column names.
4. Reset state (`leaderboard*`, `champions.json`, `CHAMPIONS.md`, `LESSONS.md`,
   `trials_dashboard.html`, `experiments/*` except a re-specced `000_champion`) and
   re-run `000_champion` with the production spec.

## Current dry-run state (placeholder data)

Experiments 000-004 demonstrate every verdict path: initial champion (000), rejection on
worse RMSE (001 spline, 003 covid dummy), auto-reject on wrong expected sign (002),
and a per-segment promotion (004 — unemployment 6m MA wins subprime only, −42% RMSE).
Open `challenger_runs/trials_dashboard.html` for the full picture.
