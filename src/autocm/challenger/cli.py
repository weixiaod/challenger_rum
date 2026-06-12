"""CLI for the challenger loop.

  python -m autocm.challenger.cli make-data
  python -m autocm.challenger.cli run-experiment <spec.yaml> [--config path]
  python -m autocm.challenger.cli rebuild-dashboard

run-experiment prints a compact JSON verdict summary to stdout — that is the
machine-readable handoff the /improve-ecm skill reads after each trial.
"""

from __future__ import annotations

import argparse
import json

from .runner import load_config, run_experiment
from .evaluate import evaluate_experiment
from .report import write_report, write_dashboard


def main():
    p = argparse.ArgumentParser(prog="autocm.challenger")
    p.add_argument("--config", default="challenger_runs/config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make-data")
    rp = sub.add_parser("run-experiment")
    rp.add_argument("spec")
    sub.add_parser("rebuild-dashboard")
    args = p.parse_args()

    cfg = load_config(args.config)

    if args.cmd == "make-data":
        from .placeholder_data import main as make
        make(cfg["data"]["path"])
        return

    if args.cmd == "rebuild-dashboard":
        out = write_dashboard(cfg)
        print(f"dashboard -> {out}" if out else "no leaderboard yet")
        return

    results = run_experiment(args.spec, cfg)
    evaluation = evaluate_experiment(results, cfg)
    report_path = write_report(results, evaluation, cfg)
    write_dashboard(cfg)

    summary = {
        "experiment": results["experiment"],
        "verdicts": {
            seg: {
                "verdict": v["verdict"],
                "rmse": v["rmse"],
                "champion_rmse": v["champion_rmse"],
                "delta_pct": v["delta_pct"],
                "dm_pvalue": v["dm_pvalue"],
                "reasons": v["reasons"],
            }
            for seg, v in evaluation["verdicts"].items()
        },
        "monotonicity_ok": evaluation["monotonicity"]["ok"],
        "worst_year_bias": {
            seg: max(s["errors"]["by_year"].items(),
                     key=lambda kv: abs(kv[1]["bias"]))
            for seg, s in results["segments"].items()
        },
        "report": str(report_path),
    }
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
