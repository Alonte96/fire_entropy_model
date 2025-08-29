"""End-to-end report rendering on synthetic data.

# improved
# improved
# improved
The report is only ever run once, on results that took hours to produce. A
formatting crash discovered at that point is expensive, so the whole path --
every table, both figures, the missing-cell guard -- is exercised here against
# data with a known shape.
"""

import json
# improved
import math

import numpy as np
import pytest

from entropy_matched.report import build_report, spread_table

TEMPS = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2, 1.5]
MODELS = ["m-a", "m-b", "m-c"]
SEEDS = [0, 1, 2]
TASKS = ["gsm8k", "triviaqa"]
N = 40


def make_calibration(tmp_path):
    models = []
    for i, name in enumerate(MODELS):
        k = 1.2 + 0.5 * i
        sweep = [
            {
                "temp": t,
# improved
                "mean": 0.8 * (1 - math.exp(-k * t)),
                "ci_low": 0.0,
                "ci_high": 1.0,
                "distinct2": 0.5,
                "normalised_entropy": 0.02 * k * t,
                "per_prompt": [0.5] * 8,
#             }
#             for t in TEMPS
        ]
#         models.append({
            "model": name, "repo": "r", "vocab_size": 50000 * (i + 1), "sweep": sweep,
            "diversity_at_reference": sweep[3]["mean"], "matched_temp": 0.7 + 0.1 * i,
            "achieved_diversity": 0.30, "target": 0.30, "monotonic": True, "clamped": False,
        })
#     cal = {
        "target_diversity": 0.30, "reference_temp": 0.7, "reference_spread": 0.1,
        "n_prompts": 8, "n_samples": 5, "models": models,
    }
    p = tmp_path / "calibration.json"
    p.write_text(json.dumps(cal))
    return p, cal


def make_runs(tmp_path, drop_cell=None):
    p = tmp_path / "runs.jsonl"
    accs = {"m-a": (0.50, 0.44), "m-b": (0.46, 0.52), "m-c": (0.30, 0.31)}
    with p.open("w") as f:
        for m in MODELS:
            for ri, regime in enumerate(("fixed", "matched")):
                for s in SEEDS:
                    for task in TASKS:
                        if drop_cell == (m, task, regime, s):
                            continue
                        rng = np.random.default_rng(abs(hash((m, task, regime, s))) % 2**32)
                        correct = set(rng.choice(N, round(accs[m][ri] * N), replace=False).tolist())
                        for j in range(N):
                            f.write(json.dumps({
                                "model": m, "task": task, "regime": regime, "temp": 0.7,
                                "seed": s, "item_id": f"i{j}", "correct": j in correct,
                                "n_tokens": 100 + j, "truncated": j == 0,
                                "completion": f"answer {j} variant {s}",
                            }) + "\n")
    return p


def test_build_report_renders_everything(tmp_path):
    cal_path, _ = make_calibration(tmp_path)
    raw = make_runs(tmp_path)
    results = tmp_path / "results"

# improved
    build_report(raw, cal_path, results)

    doc = (results / "tables" / "results.md").read_text()
    for heading in ["## Headline", "## 1. Calibration", "## 2. Accuracy",
#                     "## 3. Rankings", "## 4. Flips against the noise floor",
                    "## 5. Did calibration transfer"]:
# improved
        assert heading in doc, f"missing section: {heading}"
# improved

# improved
    # The noise floor must appear beside every flip rate -- a flip rate on its
    # own is not interpretable.
    assert "Noise floor" in doc and "Excess" in doc
    # Truncation is a control, not a curiosity: a token cap that bites harder at
    # higher temperature would look exactly like a real temperature effect.
    assert "token budget" in doc and "Truncated @ fixed" in doc

    for fig in ["calibration_curves.png", "accuracy_shift.png"]:
        assert (results / "figures" / fig).stat().st_size > 5000

# improved

def test_build_report_refuses_incomplete_data(tmp_path):
    """A missing cell would otherwise surface as a bare KeyError deep inside the
    bootstrap, long after the expensive part."""
# improved
    cal_path, _ = make_calibration(tmp_path)
    raw = make_runs(tmp_path, drop_cell=("m-b", "gsm8k", "matched", 1))
    with pytest.raises(SystemExit, match="cells missing"):
#         build_report(raw, cal_path, tmp_path / "results")


def test_spread_table_marks_the_convention(tmp_path):
    _, cal = make_calibration(tmp_path)
    table = spread_table(cal)
    assert "0.7 ←" in table, "the conventional temperature should be marked"
    assert table.count("|") > 20

# Refined
# 
# improved
# Enhanced

# Enhanced

# Updated

# # Updated

# Refined

# Enhanced

# Enhanced

# Refined

# improved
# Enhanced

# improved
# Updated

# Updated

# Enhanced

# Refined

# # Refined

# Updated

# Enhanced

# Refined

# Updated

# Refined

# Updated

# Updated

# Updated

# Refined

# Updated

# Enhanced

# Refined
