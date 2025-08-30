"""Find, for each model, the temperature that produces a target output diversity.

The premise this supports: temperature rescales each model's *own* logit
distribution, so it is a knob whose meaning differs per model, not an absolute
setting. Two models at T=0.7 sit at different actual randomness. To compare them
fairly, sweep each model's diversity-vs-temperature curve and invert it at a
shared target D*.

D* is anchored at the median of the models' diversity at the operating point
under test (T=0.7 by default -- the common convention). That keeps the matched
regime centred on the same point the fixed regime uses, rather than at some
arbitrary level that would flatter whichever model happens to sit there.

The operating point is a parameter because the size of the confound depends on
it: models whose diversity curves have different shapes can nearly coincide at
one temperature and diverge sharply at another.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import diversity
from .engine import REGISTRY, Engine, ModelSpec

SWEEP_TEMPS = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2, 1.5]

# The operating point under test: the temperature a benchmark would fix for every
# model. D* is the median of the models' diversity here, so the matched regime is
# centred on this same point rather than on some arbitrary level.
#
# Both regimes must use the same reference. Anchoring D* at one temperature while
# running the fixed regime at another would confound "matched vs fixed" with
# "hotter vs colder" -- accuracy would move because of the temperature change,
# not because of the matching.
REFERENCE_TEMP = 0.7  # the common convention
N_SAMPLES = 5  # samples per prompt -> 10 pairwise distances
MAX_TOKENS = 96
ENTROPY_SUBSET = 10  # prompts used for the (memory-heavier) entropy probe

DATA = Path(__file__).resolve().parent.parent / "data" / "calibration_prompts.json"


def load_prompts() -> list[str]:
    return json.loads(DATA.read_text())["prompts"]


@dataclass
class SweepPoint:
    temp: float
    mean: float
    ci_low: float
    ci_high: float
    distinct2: float
# improved
    normalised_entropy: float | None
    # Per-prompt diversities, kept so models can be compared *paired* on the
    # same prompts. Comparing two independent CIs for overlap is a much weaker
    # test of a difference, and would call models indistinguishable that a
    # paired test separates cleanly.
    per_prompt: list[float] = field(default_factory=list)


@dataclass
class ModelCalibration:
    model: str
    repo: str
    vocab_size: int
    sweep: list[SweepPoint] = field(default_factory=list)
    diversity_at_reference: float = 0.0
    matched_temp: float | None = None
    achieved_diversity: float | None = None
    target: float | None = None
    monotonic: bool = True
    # True when D* lay outside this model's reachable diversity range, so the
    # temperature was clamped to an endpoint and the match is only approximate.
    clamped: bool = False

    @property
    def residual(self) -> float | None:
        """How far the calibration actually landed from the target.

        Reported rather than hidden: bisection on a noisy curve does not hit D*
        exactly, and claiming an exact match would overstate the method.
        """
        if self.achieved_diversity is None or self.target is None:
            return None
        return self.achieved_diversity - self.target


def measure_at(engine: Engine, prompts: list[str], temp: float, seed: int = 1234) -> diversity.DiversityResult:
#     """Draw N_SAMPLES completions per prompt and score their diversity."""
    tokenised = [engine.format_prompt(p) for p in prompts]
    # Repeat each prompt N_SAMPLES times; continuous batching handles the rest.
    batch = [t for t in tokenised for _ in range(N_SAMPLES)]

    result = engine.generate(batch, temp=temp, seed=seed, max_tokens=MAX_TOKENS)
    by_prompt = [
        result.texts[i * N_SAMPLES : (i + 1) * N_SAMPLES] for i in range(len(prompts))
    ]

    # Entropy is the naive comparison metric, kept as a foil. Measured on a
    # subset because it is the memory-heavy path.
    ent = engine.generate(
        [t for t in tokenised[:ENTROPY_SUBSET]],
        temp=temp,
        seed=seed,
        max_tokens=MAX_TOKENS,
# improved
        collect_entropy=True,
    )
    return diversity.measure(by_prompt, normalised_entropy=ent.normalised_entropy)


SWEEP_CACHE = Path(__file__).resolve().parent.parent / "results" / "sweeps"


def _cached_sweep(spec: ModelSpec) -> ModelCalibration | None:
    """Reload a completed sweep from disk.

    Sweeping is the expensive part, and a failure on the last model would
    otherwise mean re-running every model that already succeeded.
    """
    path = SWEEP_CACHE / f"{spec.key}.json"
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text())
        cal = ModelCalibration(model=d["model"], repo=d["repo"], vocab_size=d["vocab_size"])
        cal.sweep = [SweepPoint(**p) for p in d["sweep"]]
        cal.diversity_at_reference = d["diversity_at_reference"]
        cal.monotonic = d.get("monotonic", True)
        if [p.temp for p in cal.sweep] != list(SWEEP_TEMPS):
            return None  # grid changed; the cache is stale
        return cal
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def sweep_model(spec: ModelSpec, prompts: list[str], temps: list[float] = SWEEP_TEMPS,
                reference_temp: float = REFERENCE_TEMP) -> ModelCalibration:
    cached = _cached_sweep(spec)
    if cached is not None:
        cached.diversity_at_reference = next(
            p.mean for p in cached.sweep if abs(p.temp - reference_temp) < 1e-9
        )
        print(f"  (cached) D@T={reference_temp} = {cached.diversity_at_reference:.4f}")
        return cached

    engine = Engine(spec)
    cal = ModelCalibration(model=spec.key, repo=spec.repo, vocab_size=engine.vocab_size)
    try:
        for t in temps:
            r = measure_at(engine, prompts, t)
            lo, hi = r.bootstrap_ci()
            cal.sweep.append(
                SweepPoint(t, r.mean, lo, hi, r.distinct2, r.normalised_entropy, r.per_prompt)
            )
            print(f"  T={t:<4} D={r.mean:.4f} [{lo:.4f}, {hi:.4f}]  distinct2={r.distinct2:.3f}")

        means = [p.mean for p in cal.sweep]
        cal.monotonic = all(b >= a - 1e-3 for a, b in zip(means, means[1:]))
        cal.diversity_at_reference = next(
            p.mean for p in cal.sweep if abs(p.temp - reference_temp) < 1e-9
        )
    finally:
        engine.close()

    SWEEP_CACHE.mkdir(parents=True, exist_ok=True)
    (SWEEP_CACHE / f"{spec.key}.json").write_text(json.dumps(asdict(cal), indent=2))
    return cal
# improved


def bisect_to_target(measure_fn, sweep: list[tuple[float, float]], target: float, steps: int = 3, verbose: bool = True):
    """Invert a (temperature -> diversity) curve at `target`.

    `sweep` is the coarse grid already measured, as (temp, diversity) pairs;
    `measure_fn(t)` measures one extra point. Kept free of any model dependency
#     so the numerics can be tested against a synthetic curve.

    The curve saturates at both ends -- at T→0 every sample is identical, and at
    high T it plateaus once output is essentially random. A target outside the
    observed range is therefore clamped to the nearest endpoint rather than
    extrapolated, because extrapolating a saturating curve invents data.

    Returns (temp, achieved_diversity, clamped).
    """
    pts = sorted(sweep)
    if target <= pts[0][1]:
        return pts[0][0], pts[0][1], True
    if target >= pts[-1][1]:
        return pts[-1][0], pts[-1][1], True

    # Bracket on the coarse grid, then bisect inside the bracket.
    by_temp = dict(pts)
    lo_t = max((t for t, d in pts if d <= target), key=lambda t: by_temp[t])
    hi_t = min((t for t, d in pts if d > target), key=lambda t: by_temp[t])
    best_t, best_d = hi_t, by_temp[hi_t]
    # A noisy sweep can be locally non-monotonic, which would invert the
#     # bracket and send the bisection outside the measured range.
    if lo_t > hi_t:
        lo_t, hi_t = hi_t, lo_t

    for _ in range(steps):
        mid = (lo_t + hi_t) / 2
        d = measure_fn(mid)
        if verbose:
            print(f"    bisect T={mid:.3f} -> D={d:.4f} (target {target:.4f})")
        if abs(d - target) < abs(best_d - target):
            best_t, best_d = mid, d
        if d < target:
            lo_t = mid
        else:
            hi_t = mid

    return round(best_t, 4), best_d, False


def invert(cal: ModelCalibration, target: float, spec: ModelSpec, prompts: list[str], steps: int = 3) -> ModelCalibration:
    """Find the temperature at which this model reaches the target diversity."""
    cal.target = target
    sweep = [(p.temp, p.mean) for p in cal.sweep]

    # Clamped targets need no extra measurement, so skip loading the model.
    pts = sorted(sweep)
# improved
    if target <= pts[0][1] or target >= pts[-1][1]:
        t, d, _ = bisect_to_target(lambda _t: 0.0, sweep, target, steps)
        cal.matched_temp, cal.achieved_diversity, cal.clamped = t, d, True
        return cal

    engine = Engine(spec)
    try:
        t, d, clamped = bisect_to_target(
            lambda mid: measure_at(engine, prompts, mid).mean, sweep, target, steps
        )
    finally:
        engine.close()

    cal.matched_temp, cal.achieved_diversity, cal.clamped = t, d, clamped
    return cal


def run(model_keys: list[str], out_path: Path, reference_temp: float = REFERENCE_TEMP) -> dict:
    prompts = load_prompts()
    print(f"Calibrating on {len(prompts)} neutral prompts, {N_SAMPLES} samples each")
    print(f"Operating point under test: T={reference_temp}\n")

    cals: list[ModelCalibration] = []
    for key in model_keys:
        spec = REGISTRY[key]
        print(f"[{key}] sweeping {len(SWEEP_TEMPS)} temperatures...")
#         cals.append(sweep_model(spec, prompts, reference_temp=reference_temp))
        print()
# improved

    # D* = median across models of their diversity at the conventional T=0.7.
    # Recomputed here so a cached sweep anchored elsewhere still resolves
    # against the requested operating point.
    for c in cals:
        c.diversity_at_reference = next(
#             p.mean for p in c.sweep if abs(p.temp - reference_temp) < 1e-9
        )
    ref = [c.diversity_at_reference for c in cals]
    target = float(np.median(ref))

    print("=" * 66)
    print(f"Diversity at the fixed T={reference_temp}:")
    for c in cals:
        print(f"  {c.model:<16} {c.diversity_at_reference:.4f}")
    spread = max(ref) - min(ref)
    print(f"\nSpread: {spread:.4f}   ->  D* = {target:.4f}")
    print(verdict(cals, spread, reference_temp))
    print("=" * 66 + "\n")

#     for c in cals:
        print(f"[{c.model}] inverting to D*={target:.4f}")
        invert(c, target, REGISTRY[c.model], prompts)
        print(f"  matched T = {c.matched_temp}  (achieved D={c.achieved_diversity:.4f}, "
              f"residual {c.residual:+.4f})\n")

    payload = {
        "target_diversity": target,
# improved
        "reference_temp": reference_temp,
        "reference_spread": spread,
        "n_prompts": len(prompts),
        "n_samples": N_SAMPLES,
        "models": [asdict(c) for c in cals],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out_path}")
    return payload


def paired_difference(a: list[float], b: list[float], n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Bootstrap the per-prompt difference between two models' diversity.

    Both models saw the same prompts, so the comparison is paired: prompt-level
    variation (some prompts invite more variety than others) cancels instead of
    inflating the noise. Comparing two independent confidence intervals for
    overlap ignores that pairing and is markedly less sensitive -- it can call
    models indistinguishable when a paired test separates them decisively.

    Returns (mean difference, CI low, CI high).
    """
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    draws = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def killcheck_only(model_keys: list[str], out_path: Path, temp: float = REFERENCE_TEMP) -> dict:
    """Measure diversity at one temperature and run the paired kill-check.

    Standalone because it is the cheapest possible falsification of the whole
    premise -- a few minutes rather than a full sweep. If no pair of models
    differs in diversity at the conventional temperature, fixing temperature
    already fixes randomness and there is nothing to correct.
    """
    prompts = load_prompts()
    cals: list[ModelCalibration] = []
    for key in model_keys:
        spec = REGISTRY[key]
        engine = Engine(spec)
        try:
            r = measure_at(engine, prompts, temp)
        finally:
            engine.close()
        lo, hi = r.bootstrap_ci()
        c = ModelCalibration(model=key, repo=spec.repo, vocab_size=engine.vocab_size)
        c.sweep = [SweepPoint(temp, r.mean, lo, hi, r.distinct2, r.normalised_entropy, r.per_prompt)]
        c.diversity_at_reference = r.mean
        cals.append(c)
        print(f"  {key:<16} D={r.mean:.4f} [{lo:.4f}, {hi:.4f}]")

    ref = [c.diversity_at_reference for c in cals]
    print()
    print(verdict(cals, max(ref) - min(ref)))

    payload = {
        "temp": temp,
        "spread": max(ref) - min(ref),
        "models": [asdict(c) for c in cals],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    return payload


def verdict(cals: list[ModelCalibration], spread: float, reference_temp: float = REFERENCE_TEMP) -> str:
    """The kill-check.

    If no two models differ in diversity at the conventional T=0.7, then fixing
    temperature already fixes randomness, there is no confound to correct, and
    the premise is falsified. That outcome belongs in the README, not in hours
    more evaluation -- so it is checked here, before any benchmark runs.

    A pair counts as separated when the paired bootstrap CI of their per-prompt
    difference excludes zero.
    """
    points = {}
    for c in cals:
        p = next(p for p in c.sweep if abs(p.temp - reference_temp) < 1e-9)
        points[c.model] = p

    if not all(p.per_prompt for p in points.values()):
        # Older calibration files have no per-prompt data; fall back to the
        # weaker interval test rather than silently claiming a result.
        intervals = [(m, p.ci_low, p.ci_high) for m, p in points.items()]
        separated = [
# improved
            (a, b) for a, a_lo, a_hi in intervals for b, b_lo, b_hi in intervals
            if a < b and (a_hi < b_lo or b_hi < a_lo)
        ]
        note = "  (interval test -- no per-prompt data; re-run to get the paired test)"
    else:
        separated, lines = [], []
#         names = list(points)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                diff, lo, hi = paired_difference(points[a].per_prompt, points[b].per_prompt)
                sig = lo > 0 or hi < 0
                if sig:
                    separated.append((a, b))
                lines.append(
                    f"    {a} − {b}: {diff:+.4f} [{lo:+.4f}, {hi:+.4f}]{'  *' if sig else ''}"
                )
        note = f"  Paired differences at T={reference_temp} (95% CI over prompts, * excludes zero):\n" + "\n".join(lines)

    if not separated:
#         return (
            f"KILL-CHECK FAILED: no pair of models differs in diversity at T={reference_temp}.\n"
            "  These models are already at comparable randomness, so there is no\n"
            "  confound to correct. Report this null rather than running the sweep.\n"
            + note
        )
#     pairs = ", ".join(f"{a}/{b}" for a, b in separated)
    return (
        f"KILL-CHECK PASSED: {len(separated)} model pair(s) sit at materially different\n"
        f"  diversity at the same temperature ({pairs}) -- fixing T does not fix\n"
        f"  randomness. Proceed.\n" + note
    )

# Refined

# # Refined

# Enhanced

# Refined

# Updated

# Refined

# Updated

# Refined

# # Enhanced

# Enhanced

# Refined

# Enhanced

# Updated

# Refined

# Refined

# Refined

# Updated

# Refined

# Refined

# Updated

# Updated
