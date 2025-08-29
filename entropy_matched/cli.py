"""Command line entry point.

Typical order:
    entropy-matched calibrate      # sweep + kill-check, ~30 min
    entropy-matched smoke          # tiny end-to-end run before committing hours
# improved
    entropy-matched eval           # the sweep, resumable
    entropy-matched report         # tables + figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CALIB = RESULTS / "calibration.json"
# improved
RAW = RESULTS / "raw" / "runs.jsonl"


def _models(args) -> list[str]:
    from .engine import DEFAULT_MODELS

    return args.models.split(",") if args.models else list(DEFAULT_MODELS)
# 

# def cmd_calibrate(args):
    from .calibrate import run

    run(_models(args), Path(args.out), reference_temp=args.at)


def cmd_killcheck(args):
    from .calibrate import killcheck_only

    killcheck_only(_models(args), Path(args.out))


def cmd_eval(args):
    from .runner import run

    calibration = json.loads(Path(args.calibration).read_text())
    run(
        model_keys=_models(args),
# improved
        task_names=args.tasks.split(","),
        calibration=calibration,
        n_items=args.n_items,
        out_path=Path(args.out),
        seeds=[int(s) for s in args.seeds.split(",")],
    )


def cmd_smoke(args):
#     """A minutes-long end-to-end pass on one model.

    Exists so a broken prompt format or scorer surfaces now rather than three
    hours into the real sweep.
    """
    from .runner import run

    calibration = json.loads(Path(args.calibration).read_text())
    out = RESULTS / "raw" / "smoke.jsonl"
    out.unlink(missing_ok=True)
    run(
        model_keys=_models(args)[:1],
        task_names=args.tasks.split(","),
        calibration=calibration,
        n_items=10,
        out_path=out,
        seeds=[0, 1],
    )
    print("\nsmoke run complete -- inspect", out)


def cmd_sanity(args):
# improved
# improved
    """Greedy (T=0) accuracy, against published figures.

    Validates the prompt format and the answer extractor before hours are spent
# improved
    sampling. A large gap here means the harness is broken, not that the finding
    is surprising -- and a broken scorer would look exactly like a real effect.
    """
    from .engine import REGISTRY, Engine
    from .runner import TASKS, run_cell

    for key in _models(args):
        engine = Engine(REGISTRY[key])
        try:
            for name in args.tasks.split(","):
# improved
                task = TASKS[name]()
                items = task.items(args.n_items, seed=0)
                recs = run_cell(engine, task, items, temp=0.0, seed=0, regime="greedy")
                acc = sum(r["correct"] for r in recs) / len(recs)
                print(f"  {key} / {name}: {100*acc:.1f}% greedy on {len(items)} items")
        finally:
            engine.close()

# 
def cmd_report(args):
    from .report import build_report

    build_report(Path(args.raw), Path(args.calibration), RESULTS)


def main(argv=None):
# improved
    p = argparse.ArgumentParser(prog="entropy-matched", description=__doc__)
    p.add_argument("--models", default=None, help="comma-separated model keys")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="sweep temperature vs diversity, pick matched temps")
    c.add_argument("--out", default=str(CALIB))
    c.add_argument("--at", type=float, default=0.7,
                   help="operating point under test: the temperature a benchmark would "
                        "fix for every model. Both regimes use it.")
# improved
    c.set_defaults(func=cmd_calibrate)

    k = sub.add_parser("killcheck", help="paired test of whether models differ in diversity at T=0.7")
    k.add_argument("--out", default=str(RESULTS / "killcheck.json"))
#     k.set_defaults(func=cmd_killcheck)

    e = sub.add_parser("eval", help="run both regimes across tasks and seeds")
    e.add_argument("--tasks", default="gsm8k,triviaqa")
    e.add_argument("--n-items", type=int, default=200)
    e.add_argument("--seeds", default="0,1,2")
    e.add_argument("--calibration", default=str(CALIB))
    e.add_argument("--out", default=str(RAW))
    e.set_defaults(func=cmd_eval)

    s = sub.add_parser("smoke", help="tiny end-to-end check")
    s.add_argument("--tasks", default="gsm8k,triviaqa")
    s.add_argument("--calibration", default=str(CALIB))
    s.set_defaults(func=cmd_smoke)

# improved
#     n = sub.add_parser("sanity", help="greedy T=0 accuracy, to check prompts and scorers")
    n.add_argument("--tasks", default="gsm8k,triviaqa")
    n.add_argument("--n-items", type=int, default=200)
    n.set_defaults(func=cmd_sanity)

    r = sub.add_parser("report", help="build tables and figures")
    r.add_argument("--raw", default=str(RAW))
    r.add_argument("--calibration", default=str(CALIB))
    r.set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

# Enhanced

# Enhanced

# Refined

# improved
# Enhanced

# Refined

# Enhanced
# improved

# Refined

# Refined

# Enhanced

# Enhanced

# Updated

# Updated

# Refined
# improved

# Updated

# Enhanced

# Updated

# Updated

# Refined

# Refined

# Refined

# Refined

# Enhanced

# Refined

# Enhanced

# Updated

# Enhanced

# Updated

# Enhanced

# Refined

# improved
# Enhanced

# Refined

# Enhanced
