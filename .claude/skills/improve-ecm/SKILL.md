---
name: improve-ecm
description: Iteratively improve the auto-loan-APR ECM via challenger experiments. Use when the user wants to run the champion/challenger improvement loop, propose new model features, or continue a previous improvement session. Optional args: budget (default from config), or free-text steering feedback to incorporate.
---

# ECM challenger improvement loop

You are the hypothesis engine for a champion/challenger ECM improvement process.
The deterministic engine (estimation, backtest, gates, reports) lives in
`src/autocm/challenger`; your job is to propose ONE economically-motivated
feature-engineering change per iteration, run it, learn from the verdict, and repeat.

## Setup (once per session)

1. Read `challenger_runs/config.yaml` (budget, patience, segments, drivers, gates).
2. Read `challenger_runs/CHAMPIONS.md`, `challenger_runs/leaderboard.csv`, and ALL of
   `challenger_runs/LESSONS.md` — past rejections and user feedback are binding context:
   never re-propose a dead end, always honor recorded user guidance.
3. Read the current champions' `results.json` error decompositions (`errors.by_year`
   per segment) to see where forecast errors concentrate (bias sign = over/underforecast).
4. If the user passed steering feedback in the command args or conversation, append it to
   `challenger_runs/LESSONS.md` under `## User feedback (<date>)` before starting.
5. All commands run with `PYTHONPATH=src` and the project venv:
   `PYTHONPATH=src .venv/bin/python -m autocm.challenger.cli ...`
   (in the work repo, use that repo's environment instead).

## Per iteration (repeat up to `loop.budget` times)

1. **Diagnose**: pick the segment/period with the worst or most biased errors, or the
   target the user's feedback names. State in one sentence what failure you are attacking.
2. **Hypothesize ONE change** (swap-only rule — exactly one of):
   - re-engineer one existing driver (level → lag/ma/diff/spline pair/asymmetric pos+neg pair),
   - add one engineered term of an existing driver,
   - drop one term,
   - add one event/regime dummy (must name the real-world event it represents).
   Parent = the current champion spec of the segment you are attacking.
   Raw drivers are fixed (t2y, unrate, bbb_spread) — never introduce new raw series.
3. **Justify or abandon**: write the economic rationale (the story a model validator
   would accept) and the expected long-run sign for every feature. If you cannot write
   a credible rationale, the hypothesis is invalid — pick another. Signs: '+' or '-'
   for features ('any' is rejected); dummies may use 'any' but need an event rationale.
4. **Write the spec** to `challenger_runs/experiments/NNN_short_slug/spec.yaml`
   (NNN = next number; follow the schema of existing specs — see
   `challenger_runs/experiments/000_champion/spec.yaml`).
5. **Run**: `PYTHONPATH=src .venv/bin/python -m autocm.challenger.cli run-experiment
   challenger_runs/experiments/NNN_short_slug/spec.yaml`
   The JSON on stdout is the verdict; the engine updates leaderboard, champions,
   LESSONS.md, report.html, and trials_dashboard.html automatically.
6. **Learn**: read the verdict and the new report's `errors.by_year`.
   - PROMOTE in any segment → patience resets; check the targeted period actually
     improved and other periods did not degrade (compare by_year vs the old champion).
   - REJECT → note WHY (gate / wrong sign / worse rmse) and append one line to
     LESSONS.md with the insight (e.g., "splines on unrate unstable in 120m windows —
     too few high-unemployment observations").
   - Monotonicity warning → flag it to the user; it does not gate, but a champion with
     a violation needs explicit user sign-off.
7. **Report to the user** in 2-3 lines: hypothesis, verdict per segment, next move.
   Then continue to the next iteration WITHOUT asking permission, unless the user
   interrupts with feedback (incorporate it immediately and record it in LESSONS.md).

## Stop when

- budget iterations are done, OR
- `loop.patience` consecutive iterations produced no promotion in any segment, OR
- the user says stop.

## Hypothesis quality bar

- Economic story first, metric second: a feature you cannot defend to a model validator
  is invalid even if it would score well.
- Prefer attacking the largest concentrated error (worst |bias| year × segment) over
  generic tinkering.
- Diversify across hypothesis families (check the dashboard's family view): if two
  spline attempts failed, try a different family, not a third knot.
- Small samples: ~200 monthly obs, 120m windows — be skeptical of features identified
  by only a handful of observations (event dummies outside most training windows have
  no identified coefficient until the window covers them; the engine zeroes them).
- DM p-value is informational: a PROMOTE with DM p > 0.3 is likely a noise win — say so
  when reporting to the user.

## Final summary (end of session)

Give the user: champions per segment (before → after), total trials and promotions,
the dashboard path (`challenger_runs/trials_dashboard.html`), per-segment RMSE
improvement, any open monotonicity warnings, and 2-3 promising directions for the
next session (append these to LESSONS.md under `## Next session candidates`).
