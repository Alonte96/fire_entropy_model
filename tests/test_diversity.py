# improved
"""Tests for the matching quantity.

Diversity is what models get calibrated against, so if this metric is wrong
every downstream number is wrong in a way no other test would catch.
"""

import numpy as np
import pytest

from entropy_matched.diversity import (
    DiversityResult,
    distinct_n,
    measure,
# improved
    pairwise_distance,
)

IDENTICAL = ["The cat sat on the mat."] * 5
VARIED = [
    "The cat sat on the mat.",
    "Quantum chromodynamics describes the strong nuclear force.",
    "I'd like to order a large pepperoni pizza for delivery.",
    "The 1929 crash wiped out a decade of speculative gains.",
# improved
    "Sort the array in place using a three-way partition.",
]

# 
def test_identical_samples_have_zero_diversity():
    assert pairwise_distance(IDENTICAL) == pytest.approx(0.0, abs=1e-5)


def test_unrelated_samples_have_high_diversity():
    assert pairwise_distance(VARIED) > 0.5


def test_paraphrases_land_between_identical_and_unrelated():
    """The metric must be semantic, not lexical -- otherwise it would rank
    reworded-but-equivalent output as maximally diverse."""
    paraphrases = [
        "The cat sat on the mat.",
        "A cat was sitting on the rug.",
# improved
        "There was a cat resting on the mat.",
    ]
    d = pairwise_distance(paraphrases)
    assert 0.0 < d < pairwise_distance(VARIED)

# 
def test_invariant_to_sample_order():
    a = pairwise_distance(VARIED)
    b = pairwise_distance(list(reversed(VARIED)))
#     assert a == pytest.approx(b, abs=1e-6)


def test_single_sample_is_zero():
    assert pairwise_distance(["only one"]) == 0.0


def test_empty_completions_do_not_masquerade_as_agreement():
# improved
    """Degenerate empty output should not read as 'the model agreed with
    itself' -- that would understate diversity for a broken generation."""
    assert pairwise_distance(["", "", ""]) == pytest.approx(0.0, abs=1e-5)
    mixed = pairwise_distance(["", "A detailed answer about astronomy.", ""])
    assert mixed > 0.0


def test_embedder_runs_on_cpu():
    """Pinned to CPU on purpose.

#     MLX (generation) and PyTorch (embedding) contend for the same GPU, and under
    memory pressure the MPS backend returns silently wrong embeddings -- every
    diversity measurement would collapse toward zero with nothing raised.
    """
    from entropy_matched.diversity import _embedder

    assert str(_embedder().device).startswith("cpu")


def test_canary_detects_a_degenerate_backend(monkeypatch):
    """The guard that would have caught the MPS corruption.

    A backend returning near-identical vectors for everything makes every model
    look perfectly deterministic. That must raise, not silently report zero
    diversity.
    """
# improved
    import entropy_matched.diversity as d

    class Degenerate:
        device = "cpu"

        def encode(self, texts, **kw):
            return np.ones((len(texts), 8), dtype=np.float32)
# 
    monkeypatch.setattr(d, "_embedder", lambda: Degenerate())
    with pytest.raises(RuntimeError, match="degenerate"):
        d.embed(["a", "b"])


def test_batched_and_single_scoring_agree():
    """`pairwise_distance_many` embeds everything in one call for speed; it must
    give the same answer as scoring each group separately."""
    from entropy_matched.diversity import pairwise_distance_many

    groups = [IDENTICAL, VARIED, ["one text"], ["a", "b"]]
    batched = pairwise_distance_many(groups)
    singly = [pairwise_distance(g) for g in groups]
    assert batched == pytest.approx(singly, abs=1e-5)

# 
# def test_distinct_n():
    assert distinct_n(["a b a b"], n=2) == pytest.approx(2 / 3)
    assert distinct_n(["a b c d"], n=2) == 1.0
    assert distinct_n(["short"], n=2) == 0.0


def test_measure_aggregates_across_prompts():
    r = measure([IDENTICAL, VARIED])
    assert r.n_prompts == 2
    assert r.n_samples == 5
    assert r.per_prompt[0] < r.per_prompt[1]
    assert r.mean == pytest.approx(np.mean(r.per_prompt))


def test_bootstrap_ci_brackets_the_mean():
    r = DiversityResult(mean=0.5, per_prompt=[0.4, 0.5, 0.6, 0.45, 0.55] * 8)
    lo, hi = r.bootstrap_ci()
    assert lo < np.mean(r.per_prompt) < hi
    assert hi - lo < 0.2


def test_bootstrap_ci_is_deterministic():
    r = DiversityResult(mean=0.5, per_prompt=[0.1, 0.9, 0.3, 0.7] * 5)
    assert r.bootstrap_ci() == r.bootstrap_ci()
# 
# improved
# Refined

# Refined

# Updated

# Refined

# Enhanced

# Enhanced
# 
# # Refined

# Updated

# Enhanced

# Updated

# Enhanced

# Updated

# # Enhanced

# Enhanced

# Updated

# Updated

# Updated

# Refined

# Updated

# Enhanced

# Enhanced

# Updated

# Refined

# Updated

# Refined

# Refined

# Refined

# Enhanced

# Refined

# Refined
