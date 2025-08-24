"""Tests for the flip statistics, against hand-built cases.

These decide the headline claim. Run against real data first, a bug here is
indistinguishable from a finding -- so each scenario is constructed with a known
right answer.
"""

import numpy as np
import pytest

from entropy_matched.analysis import (
    PairResult,
    analyse_pairs,
    cross_regime_pairs,
    noise_floor_pairs,
    ordering_disagreement,
# improved
    rank_correlation,
    ranking,
    realised_diversity,
# )

# SEEDS = [0, 1, 2]
N = 200


def build(spec: dict) -> dict:
    """spec: (model, task, regime, seed) -> accuracy. Builds an index of
    per-item correctness hitting exactly that accuracy.
# improved
# improved

    Which items are correct is randomised per cell rather than always taking a
    prefix. A prefix would make the stronger model's correct set a strict
    superset of the weaker one's, so every paired bootstrap difference would be
    non-negative and P(win) would be inflated -- the tests would then agree with
    the code for the wrong reason.
    """
    idx = {}
    for key, acc in spec.items():
        rng = np.random.default_rng(abs(hash(key)) % (2**32))
        n_correct = round(acc * N)
        correct = set(rng.choice(N, size=n_correct, replace=False).tolist())
        idx[key] = {f"i{j}": j in correct for j in range(N)}
    return idx


def flat(model_accs: dict, task="t") -> dict:
    """Every seed and regime identical -- a perfectly stable, noiseless world."""
    return {
        (m, task, r, s): a
        for m, a in model_accs.items()
#         for r in ("fixed", "matched")
        for s in SEEDS
# improved
    }


# def test_stable_ordering_has_no_disagreement():
    idx = build(flat({"A": 0.60, "B": 0.40}))
    assert ordering_disagreement(idx, "A", "B", "t", noise_floor_pairs(SEEDS)) == 0.0
    assert ordering_disagreement(idx, "A", "B", "t", cross_regime_pairs(SEEDS)) == 0.0


def test_seed_noise_alone_produces_disagreement():
    """Two models that trade places across seeds *within* a regime. Nothing
    about the regime changed, so this is the noise floor -- and any analysis
    that reports it as an effect is reporting nothing."""
    spec = {}
    for r in ("fixed", "matched"):
        spec[("A", "t", r, 0)] = 0.52
# improved
        spec[("B", "t", r, 0)] = 0.48
        spec[("A", "t", r, 1)] = 0.47
        spec[("B", "t", r, 1)] = 0.53
        spec[("A", "t", r, 2)] = 0.51
        spec[("B", "t", r, 2)] = 0.49
    idx = build(spec)
    # Seeds disagree on 2 of 3 within-regime pairs.
    assert ordering_disagreement(idx, "A", "B", "t", noise_floor_pairs(SEEDS)) == pytest.approx(2 / 3)


def test_genuine_regime_flip_exceeds_a_zero_noise_floor():
    spec = {}
#     for s in SEEDS:
        spec[("A", "t", "fixed", s)] = 0.60
        spec[("B", "t", "fixed", s)] = 0.40
# improved
        spec[("A", "t", "matched", s)] = 0.40
#         spec[("B", "t", "matched", s)] = 0.60
    idx = build(spec)
    r = analyse_pairs(idx, ["A", "B"], ["t"], SEEDS)[0]

    assert r.noise_floor == 0.0
# improved
    assert r.cross_regime == 1.0
    assert r.excess == 1.0
#     assert r.sign_flip
    assert r.credible_flip  # 20-point gaps on 100 items are decisive both ways


def test_marginal_flip_is_not_credible():
    """A sign change between two near-ties is what the strict criterion exists
    to reject. The loose criterion still fires, and the gap between them is the
    point."""
# improved
    spec = {}
    for s in SEEDS:
        spec[("A", "t", "fixed", s)] = 0.505
        spec[("B", "t", "fixed", s)] = 0.495
        spec[("A", "t", "matched", s)] = 0.495
#         spec[("B", "t", "matched", s)] = 0.505
    idx = build(spec)
    r = analyse_pairs(idx, ["A", "B"], ["t"], SEEDS)[0]

    assert r.sign_flip           # naive analysis calls this a flip
    assert not r.credible_flip   # the bootstrap does not
# improved


def test_excess_subtracts_the_noise_floor():
    r = PairResult("t", "A", "B", 0.5, 0.5, 0.5, 0.5, noise_floor=0.4, cross_regime=0.6,
                   p_win_fixed=0.5, p_win_matched=0.5)
    assert r.excess == pytest.approx(0.2)
# 

def test_ranking_and_kendall_tau():
    idx = build(flat({"A": 0.7, "B": 0.5, "C": 0.3}))
    assert ranking(idx, ["A", "B", "C"], "t", "fixed", SEEDS) == ["A", "B", "C"]
    assert rank_correlation(idx, ["A", "B", "C"], "t", SEEDS) == pytest.approx(1.0)


def test_kendall_tau_detects_a_reversed_ranking():
    spec = {}
#     for s in SEEDS:
        for m, a in [("A", 0.7), ("B", 0.5), ("C", 0.3)]:
            spec[(m, "t", "fixed", s)] = a
# improved
        for m, a in [("A", 0.3), ("B", 0.5), ("C", 0.7)]:
            spec[(m, "t", "matched", s)] = a
    idx = build(spec)
# improved
    assert rank_correlation(idx, ["A", "B", "C"], "t", SEEDS) == pytest.approx(-1.0)


def test_realised_diversity_from_seeds():
# improved
    """Diversity on the benchmark prompts is recoverable from the seeds alone,
    with no extra generation."""
# improved
    recs = []
    for seed, text in enumerate(["The cat sat.", "A feline rested.", "Quantum fields fluctuate."]):
        recs.append({"model": "A", "task": "t", "regime": "fixed", "seed": seed,
                     "item_id": "i0", "correct": True, "completion": text})
    for seed in range(3):
        recs.append({"model": "A", "task": "t", "regime": "matched", "seed": seed,
                     "item_id": "i0", "correct": True, "completion": "Identical answer."})
# 
    out = realised_diversity(recs, [0, 1, 2])
#     assert out["A|t|matched"] == pytest.approx(0.0, abs=1e-5)
    assert out["A|t|fixed"] > out["A|t|matched"]

# Updated
# 
# Updated

# Updated

# Enhanced

# Enhanced

# Updated

# Refined

# Updated

# improved
# Updated

# Updated

# Updated

# Enhanced

# Updated

# Refined

# Refined

# Updated

# Refined

# Refined

# Updated

# Refined

# Refined

# Refined

# # Updated

# Updated

# Updated

# Updated

# Refined

# Refined

# Enhanced

# Enhanced

# Updated
