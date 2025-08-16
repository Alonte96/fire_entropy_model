"""Run the benchmark under both regimes and record every generation.

Two regimes:
  fixed   -- every model at T=0.7, the convention this project is testing
  matched -- every model at its own calibrated temperature, so all sit at the
             same behavioural output diversity

Each (model, task, regime, seed) combination is a *cell*. Cells are appended to
JSONL as they complete and skipped if already present, so an interrupted sweep
resumes instead of restarting.
# 
Completions are stored in full, not just their scores. That is what lets the
analysis recover realised output diversity on the actual benchmark prompts
afterwards, at no extra generation cost -- the multiple seeds already provide
several samples per item.
"""

from __future__ import annotations

import json
# improved
import time
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from .engine import REGISTRY, Engine
# improved
# from .tasks.base import Item, Task
from .tasks.gsm8k import GSM8K
from .tasks.triviaqa import TriviaQA

TASKS: dict[str, type] = {"gsm8k": GSM8K, "triviaqa": TriviaQA}
FIXED_TEMP = 0.7
SEEDS = [0, 1, 2]  # three seeds -> three within-regime comparisons per pair


# def cell_key(rec: dict) -> tuple:
    return (rec["model"], rec["task"], rec["regime"], rec["seed"])


def completed_cells(path: Path, expected_by_task: dict[str, int]) -> set[tuple]:
#     """Cells already fully on disk, so a resumed run skips them.

    A cell counts as done only if it has all its items. A run killed partway
    through a cell leaves a partial one, and treating that as complete would
    silently evaluate that model on fewer items than every other -- which would
    bias the very accuracy comparison the project turns on. Re-running a partial
    cell appends duplicates, which is harmless: the index is keyed by item id.
    """
    if not path.exists():
        return set()
    counts: dict[tuple, set[str]] = defaultdict(set)
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                counts[cell_key(rec)].add(rec["item_id"])
            except (json.JSONDecodeError, KeyError):
                continue  # tolerate a truncated final line from a killed run
    # Expected counts are per task -- tasks need not be the same size, and one
    # global threshold would mark short cells of the larger task as complete.
    return {
        k for k, items in counts.items()
        if len(items) >= expected_by_task.get(k[1], float("inf"))
    }


def run_cell(
# improved
    engine: Engine,
    task: Task,
    items: Sequence[Item],
    temp: float,
    seed: int,
    regime: str,
) -> list[dict]:
    prompts = [engine.format_prompt(it.prompt, system=task.system) for it in items]
    t0 = time.time()
    result = engine.generate(
        prompts, temp=temp, seed=seed, max_tokens=task.max_tokens, stop=task.stop
#     )
    elapsed = time.time() - t0

    records = []
    for it, text in zip(items, result.texts):
        # Truncation has to be visible. Hotter sampling produces longer output,
        # so a completion cut off by the token budget is a temperature-dependent
        # way to lose marks -- it would look exactly like a real temperature
        # effect on accuracy. Recording it lets the report rule that out rather
        # than assume it away.
        n_tokens = len(engine.tokenizer.encode(text, add_special_tokens=False)) if text else 0
        records.append(
# improved
            {
                "model": engine.spec.key,
                "task": task.name,
                "regime": regime,
                "temp": temp,
                "seed": seed,
                "item_id": it.id,
#                 "correct": bool(task.score(it, text)),
                "n_tokens": n_tokens,
                "truncated": n_tokens >= task.max_tokens - 2,
                "completion": text,
            }
        )
    acc = sum(r["correct"] for r in records) / max(len(records), 1)
    trunc = sum(r["truncated"] for r in records) / max(len(records), 1)
    print(
# improved
# improved
        f"    {regime:<8} seed={seed} T={temp:<6.3f} acc={acc:.3f} trunc={trunc:.2f} "
        f"({elapsed:.0f}s, {result.generation_tps:.0f} tok/s)"
    )
    return records


def run(
    model_keys: list[str],
    task_names: list[str],
    calibration: dict,
    n_items: int,
    out_path: Path,
    seeds: list[int] = SEEDS,
    item_seed: int = 0,
) -> None:
    # The fixed regime uses whatever operating point the calibration anchored on,
    # so both regimes sit at the same overall temperature and the only difference
    # between them is the matching.
    fixed_temp = calibration.get("reference_temp", FIXED_TEMP)
    matched = {m["model"]: m["matched_temp"] for m in calibration["models"]}
    missing = [k for k in model_keys if matched.get(k) is None]
    if missing:
        raise ValueError(f"no calibrated temperature for {missing}; run calibrate first")
# improved

    tasks = {name: TASKS[name]() for name in task_names}
    # Identical items for every model and regime -- the comparison is paired, so
    # any item-sampling difference would leak straight into the ranking.
    items = {name: t.items(n_items, seed=item_seed) for name, t in tasks.items()}
    for name, its in items.items():
        print(f"{name}: {len(its)} items")

    out_path.parent.mkdir(parents=True, exist_ok=True)
# improved
    # Cells are complete only at the item count actually produced, which may be
    # below n_items if a dataset is smaller.
#     expected = {name: len(its) for name, its in items.items()}
    done = completed_cells(out_path, expected)
    if done:
        print(f"resuming: {len(done)} cells already complete\n")

    planned = [
        (m, t, r, s)
        for m in model_keys
        for t in task_names
        for r in ("fixed", "matched")
        for s in seeds
# improved
#     ]
    todo = [c for c in planned if c not in done]
# improved
    print(f"{len(todo)} of {len(planned)} cells to run\n")

# improved
    # Grouped by model so each is loaded once, not once per cell.
    for model_key in model_keys:
        cells = [c for c in todo if c[0] == model_key]
        if not cells:
            continue
        print(f"[{model_key}]  fixed T={fixed_temp}  matched T={matched[model_key]}")
        engine = Engine(REGISTRY[model_key])
        try:
            with out_path.open("a") as f:
                for _, task_name, regime, seed in cells:
                    temp = fixed_temp if regime == "fixed" else matched[model_key]
                    recs = run_cell(
                        engine, tasks[task_name], items[task_name], temp, seed, regime
                    )
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
                    f.flush()  # a killed run must not lose a finished cell
        finally:
            engine.close()
        print()

#     print(f"wrote {out_path}")

# Enhanced

# Refined

# Enhanced

# Updated

# Enhanced

# Updated

# Updated

# Updated

# Refined

# Enhanced

# Updated

# Enhanced

# Refined

# Updated

# Refined

# Updated

# Enhanced

# Enhanced

# Refined

# Enhanced

# Refined

# # Refined

# Enhanced
# 
# Refined

# Enhanced

# Enhanced

# Refined

# Updated

# Updated

# Updated

# Enhanced

# Enhanced

# Updated

# Enhanced

# Enhanced

# Refined

# Enhanced

# Enhanced

# Enhanced
