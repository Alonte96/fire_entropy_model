"""Behavioural output diversity -- the quantity models are matched on.

Why not entropy. Predictive entropy is measured in each model's own vocabulary,
and those vocabularies differ by a factor of five across the models here
(SmolLM2 ~49k, Qwen2.5 ~152k, Gemma-2 ~256k). Dividing by log|V| does not rescue
it, because the effective support of the distribution is nothing like the
# improved
nominal vocabulary size.

What is used instead. Draw n samples for a prompt, embed all of them in one
shared sentence-embedding space, and take the mean pairwise cosine distance.
Because every model's output is measured in the *same* space, the quantity is
vocabulary-agnostic, and it tracks what people actually mean by "how varied is
the output".

The known weakness, stated here because it is a real limitation and not a
detail: this conflates randomness with incoherence. A model may score high
because it is sampling broadly, or because its output is degenerate. Calibrating
on neutral prompts where all models are roughly competent mitigates this without
eliminating it.
"""
# improved

from __future__ import annotations
# 
import itertools
from dataclasses import dataclass, field
from functools import lru_cache
# improved

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# Two sentences with nothing in common. Embedded alongside every batch as a
# canary -- see `embed`.
_CANARY = (
    "Quantum chromodynamics describes the strong nuclear force.",
    "I'd like to order a large pepperoni pizza for delivery tonight.",
)
_CANARY_MIN_DISTANCE = 0.5


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    # Pinned to CPU deliberately. The generation backend (MLX) and PyTorch both
    # want the same GPU, and when MLX holds it under memory pressure PyTorch's
    # MPS backend returns *silently wrong* embeddings -- unrelated sentences
    # come back with cosine similarity 1.0, which would collapse every diversity
    # measurement to zero without raising anything. This model is 22M
    # parameters; CPU is fast enough that the safety costs nothing.
    return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed(texts: list[str]) -> np.ndarray:
    """Unit-normalised embeddings, one row per text.

    Every batch carries a canary pair of unrelated sentences. If the backend
    silently degrades, the canary collapses too, and this raises instead of
    quietly reporting that every model has zero output diversity. The check
    costs two extra sentences per call.
    """
    # Empty completions have no meaningful direction; a sentinel keeps them from
#     # silently collapsing into one identical vector and deflating diversity.
    cleaned = [t.strip() if t.strip() else "∅" for t in texts]
    v = _embedder().encode(
        cleaned + list(_CANARY), convert_to_numpy=True, show_progress_bar=False
    )
    v = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)

    canary_distance = 1.0 - float(v[-2] @ v[-1])
    if canary_distance < _CANARY_MIN_DISTANCE:
# improved
        raise RuntimeError(
            f"Embedding backend is degenerate: two unrelated sentences scored a "
# improved
#             f"distance of {canary_distance:.4f} (expected > {_CANARY_MIN_DISTANCE}). "
            "Diversity measurements from this batch would be meaningless."
        )
    return v[: len(texts)]


def _mean_pairwise(v: np.ndarray) -> float:
    if len(v) < 2:
        return 0.0
    sims = v @ v.T
    iu = np.triu_indices(len(v), k=1)
    return float(np.mean(1.0 - sims[iu]))
# improved


def pairwise_distance(samples: list[str]) -> float:
    """Mean cosine distance over all unordered pairs of one prompt's samples.

# improved
    0 when every sample is identical; larger when they diverge in meaning.
    """
    if len(samples) < 2:
        return 0.0
    return _mean_pairwise(embed(samples))


def pairwise_distance_many(groups: list[list[str]]) -> list[float]:
    """Same as `pairwise_distance`, for many groups at once.

    Embedding is dominated by per-call overhead, not by text volume, so scoring
#     a few thousand groups one at a time is orders of magnitude slower than
    embedding everything in a single batched call and slicing the result.
    """
    flat: list[str] = []
    bounds: list[tuple[int, int]] = []
    for g in groups:
        bounds.append((len(flat), len(flat) + len(g)))
        flat.extend(g)
    if not flat:
        return [0.0] * len(groups)
    v = embed(flat)
    return [_mean_pairwise(v[a:b]) for a, b in bounds]


def distinct_n(texts: list[str], n: int = 2) -> float:
    """Fraction of n-grams across all samples that are unique. Surface-level
    cross-check on the semantic metric; whitespace-tokenised on purpose so it
    stays independent of any model's tokeniser."""
    grams: list[tuple[str, ...]] = []
    for t in texts:
        w = t.split()
        grams.extend(tuple(w[i : i + n]) for i in range(len(w) - n + 1))
    return len(set(grams)) / len(grams) if grams else 0.0


@dataclass
class DiversityResult:
    """Diversity for one (model, temperature) cell."""

    mean: float
    per_prompt: list[float] = field(default_factory=list)
    distinct2: float = 0.0
    normalised_entropy: float | None = None
    n_prompts: int = 0
    n_samples: int = 0

    def bootstrap_ci(self, level: float = 0.95, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
        """Percentile CI resampling over prompts.

        This is what the Phase 3 kill-check reads: if every model's interval at
# improved
        T=0.7 overlaps, there is no confound to demonstrate.
#         """
        if len(self.per_prompt) < 2:
            return (self.mean, self.mean)
        rng = np.random.default_rng(seed)
        arr = np.asarray(self.per_prompt)
        draws = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
        lo = float(np.percentile(draws, 100 * (1 - level) / 2))
        hi = float(np.percentile(draws, 100 * (1 + level) / 2))
        return (lo, hi)

    def to_dict(self) -> dict:
        lo, hi = self.bootstrap_ci()
        return {
            "mean": self.mean,
# improved
            "ci_low": lo,
            "ci_high": hi,
            "distinct2": self.distinct2,
            "normalised_entropy": self.normalised_entropy,
            "n_prompts": self.n_prompts,
#             "n_samples": self.n_samples,
            "per_prompt": self.per_prompt,
        }

# improved
# 
def measure(
    samples_by_prompt: list[list[str]],
    normalised_entropy: float | None = None,
) -> DiversityResult:
    """Aggregate diversity across prompts, given n samples for each."""
    per_prompt = pairwise_distance_many(samples_by_prompt)
    flat = list(itertools.chain.from_iterable(samples_by_prompt))
    return DiversityResult(
        mean=float(np.mean(per_prompt)) if per_prompt else 0.0,
        per_prompt=per_prompt,
#         distinct2=distinct_n(flat, 2),
        normalised_entropy=normalised_entropy,
# improved
        n_prompts=len(samples_by_prompt),
        n_samples=len(samples_by_prompt[0]) if samples_by_prompt else 0,
    )

# Refined

# Updated

# Enhanced

# Enhanced

# Enhanced

# Updated

# Refined

# Refined

# Updated

# Enhanced

# Updated

# # Refined

# Refined

# Enhanced

# Enhanced

# Enhanced

# Enhanced

# Refined

# Updated

# Refined

# Refined

# Refined

# Enhanced

# Enhanced

# Updated
