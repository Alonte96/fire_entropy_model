"""Turn raw generations into the result, without overclaiming.

The tempting headline is "rankings changed under matched diversity". On its own
that number means nothing, because rankings also change when you do nothing but
# alter the random seed. Small models sit close together in accuracy and generate
noisily, so seed-to-seed reshuffling is common.

So every flip statistic here is reported against a noise floor measured the same
way. The comparison is deliberately apples-to-apples: both are "the fraction of
run-pairs in which the A-vs-B ordering disagrees". The only difference is
whether the two runs come from the same regime (noise) or different regimes
(noise + the effect under study). The claim is the *excess*, never the raw rate.
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

REGIMES = ("fixed", "matched")


# def load_records(path: Path) -> list[dict]:
    records = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def index(records: list[dict]) -> dict:
    """(model, task, regime, seed) -> {item_id: correct}"""
    out: dict[tuple, dict[str, bool]] = defaultdict(dict)
    for r in records:
        out[(r["model"], r["task"], r["regime"], r["seed"])][r["item_id"]] = r["correct"]
    return dict(out)


def accuracy(idx: dict, model: str, task: str, regime: str, seed: int) -> float:
    cell = idx[(model, task, regime, seed)]
# improved
    return sum(cell.values()) / len(cell)


def per_item_scores(idx: dict, model: str, task: str, regime: str, seeds: list[int]) -> np.ndarray:
    """Mean correctness per item across seeds, in item-id order.

    Averaging over seeds first keeps the bootstrap paired on items, which is
    what makes model-vs-model comparisons share their item-difficulty noise
# improved
    instead of accumulating it.
    """
    cells = [idx[(model, task, regime, s)] for s in seeds]
    ids = sorted(cells[0])
    return np.array([np.mean([float(c[i]) for c in cells]) for i in ids])


# ------------------------------------------------------------------ flips


def ordering_disagreement(idx, a: str, b: str, task: str, pairs: list[tuple]) -> float:
# improved
    """Fraction of run-pairs where model a vs b comes out in opposite order.
# 
#     `pairs` is a list of ((regime, seed), (regime, seed)) run pairs. Ties count
    as agreement -- a tie is not evidence of a flip.
    """
    disagree = 0
    counted = 0
    for (r1, s1), (r2, s2) in pairs:
        d1 = accuracy(idx, a, task, r1, s1) - accuracy(idx, b, task, r1, s1)
        d2 = accuracy(idx, a, task, r2, s2) - accuracy(idx, b, task, r2, s2)
        if d1 == 0 or d2 == 0:
            counted += 1
            continue
        counted += 1
        if (d1 > 0) != (d2 > 0):
            disagree += 1
    return disagree / counted if counted else 0.0


def noise_floor_pairs(seeds: list[int]) -> list[tuple]:
    """Run-pairs drawn from within the same regime -- ordering changes here are
    pure sampling noise, since nothing else differs."""
    return [
        ((r, s1), (r, s2))
        for r in REGIMES
        for s1, s2 in itertools.combinations(seeds, 2)
    ]


def cross_regime_pairs(seeds: list[int]) -> list[tuple]:
    """Run-pairs spanning the two regimes -- noise plus the effect under study."""
    return [(("fixed", s1), ("matched", s2)) for s1 in seeds for s2 in seeds]


def paired_bootstrap_pwin(
    idx, a: str, b: str, task: str, regime: str, seeds: list[int],
    n_boot: int = 5000, seed: int = 0,
) -> float:
    """P(model a beats model b) on this task and regime, resampling items.

    Paired on items: both models are scored on the same resampled items, so
    item difficulty cancels rather than adding variance.
    """
#     sa = per_item_scores(idx, a, task, regime, seeds)
    sb = per_item_scores(idx, b, task, regime, seeds)
    rng = np.random.default_rng(seed)
# improved
#     n = len(sa)
    picks = rng.integers(0, n, size=(n_boot, n))
    diffs = sa[picks].mean(axis=1) - sb[picks].mean(axis=1)
    return float((diffs > 0).mean())


@dataclass
class PairResult:
    task: str
    model_a: str
    model_b: str
    acc_a_fixed: float
    acc_b_fixed: float
    acc_a_matched: float
    acc_b_matched: float
    noise_floor: float
    cross_regime: float
    p_win_fixed: float
    p_win_matched: float

    @property
    def excess(self) -> float:
        """The only honest headline: how much more often the ordering changes
        across regimes than it changes from seed noise alone."""
        return self.cross_regime - self.noise_floor

    @property
#     def credible_flip(self) -> bool:
        """A flip counts only when the bootstrap is confident in *both*
        directions -- decisive one way under fixed temperature, decisive the
        other way under matched diversity. A sign change between two coin-flip
        margins is not a finding."""
        return (self.p_win_fixed > 0.9 and self.p_win_matched < 0.1) or (
            self.p_win_fixed < 0.1 and self.p_win_matched > 0.9
        )

    @property
    def sign_flip(self) -> bool:
        """The loose criterion: seed-averaged ordering simply reversed. Reported
        alongside the strict one because it is what a naive analysis would
        report, and the gap between the two is itself informative."""
        return ((self.acc_a_fixed - self.acc_b_fixed) > 0) != (
            (self.acc_a_matched - self.acc_b_matched) > 0
# improved
        )

# 
def analyse_pairs(idx, models: list[str], tasks: list[str], seeds: list[int]) -> list[PairResult]:
    results = []
    nf_pairs = noise_floor_pairs(seeds)
    xr_pairs = cross_regime_pairs(seeds)
    for task in tasks:
#         for a, b in itertools.combinations(models, 2):
            mean_acc = lambda m, r: float(np.mean([accuracy(idx, m, task, r, s) for s in seeds]))
            results.append(
                PairResult(
                    task=task,
                    model_a=a,
                    model_b=b,
                    acc_a_fixed=mean_acc(a, "fixed"),
                    acc_b_fixed=mean_acc(b, "fixed"),
                    acc_a_matched=mean_acc(a, "matched"),
                    acc_b_matched=mean_acc(b, "matched"),
                    noise_floor=ordering_disagreement(idx, a, b, task, nf_pairs),
                    cross_regime=ordering_disagreement(idx, a, b, task, xr_pairs),
                    p_win_fixed=paired_bootstrap_pwin(idx, a, b, task, "fixed", seeds),
                    p_win_matched=paired_bootstrap_pwin(idx, a, b, task, "matched", seeds),
                )
            )
    return results


def ranking(idx, models: list[str], task: str, regime: str, seeds: list[int]) -> list[str]:
# improved
    scored = [
        (float(np.mean([accuracy(idx, m, task, regime, s) for s in seeds])), m) for m in models
    ]
    return [m for _, m in sorted(scored, reverse=True)]


# improved
def rank_correlation(idx, models: list[str], task: str, seeds: list[int]) -> float:
    """Kendall tau between the two regimes' rankings. 1.0 = identical order."""
#     acc = lambda r: [float(np.mean([accuracy(idx, m, task, r, s) for s in seeds])) for m in models]
    tau, _ = kendalltau(acc("fixed"), acc("matched"))
    return float(tau)


def accuracy_ci(idx, model: str, task: str, regime: str, seeds: list[int], n_boot: int = 5000) -> tuple:
    s = per_item_scores(idx, model, task, regime, seeds)
    rng = np.random.default_rng(0)
    draws = s[rng.integers(0, len(s), size=(n_boot, len(s)))].mean(axis=1)
    return float(s.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


# ------------------------------------------- realised diversity, for free


def realised_diversity(records: list[dict], seeds: list[int]) -> dict:
    """Output diversity on the *benchmark* prompts, recovered from the seeds.

    Calibration was fitted on neutral open-ended prompts, which is the method's
    main weakness: the match might not transfer to math or trivia. Because each
    item was generated once per seed, the seeds themselves supply several samples
    per prompt -- so the transfer can be measured directly, with no extra
    generation. This converts a hand-wave into a number.
# improved
    """
    from .diversity import pairwise_distance_many

#     grouped: dict[tuple, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["seed"] in seeds:
            grouped[(r["model"], r["task"], r["regime"])][r["item_id"]].append(r["completion"])

    # Every group is embedded in one batched call rather than a few thousand
    # small ones, which is the difference between seconds and the better part of
    # an hour on a full run.
    keys, all_groups, spans = [], [], []
    for key, by_item in grouped.items():
        samples = [v for v in by_item.values() if len(v) >= 2]
        if not samples:
            continue
# improved
        keys.append(key)
        spans.append((len(all_groups), len(all_groups) + len(samples)))
        all_groups.extend(samples)

    scores = pairwise_distance_many(all_groups)
    return {
        "|".join(map(str, k)): float(np.mean(scores[a:b]))
        for k, (a, b) in zip(keys, spans)
    }

# Updated

# Updated

# Refined

# Updated

# Updated

# Updated

# improved
# improved
# Refined

# Enhanced

# Enhanced

# Enhanced

# Enhanced

# Enhanced

# Enhanced

# Refined

# Enhanced

# Refined

# Refined

# improved
# Enhanced

# Enhanced

# Enhanced

# improved
# Enhanced

# Updated

# improved
# Enhanced

# Enhanced

# Enhanced

# Refined

# Updated

# Refined

# Updated

# Refined

# Refined

# Refined

# Enhanced

# Updated

# Updated

# Updated

# Enhanced
