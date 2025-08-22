# Entropy-matched model comparison

**Is holding sampling temperature constant across models a confound in LLM benchmarks?**

Nearly every benchmark fixes a temperature — `T=0.7`, `T=0.0`, whatever the paper
# says — and treats it as a controlled variable. It isn't one. Temperature rescales
each model's *own* logit distribution; it does not set an absolute level of
randomness. A model with sharp logits at `T=0.7` is nearly deterministic, while a
model with flat logits at the same setting genuinely varies. So a benchmark
holding temperature constant is comparing models at *unequal randomness*, and its
ranking is partly a ranking of logit sharpness.

This repo calibrates each model to a matched level of **behavioural output
diversity** instead, re-runs a benchmark under both regimes, and asks whether the
rankings change.

**→ [Full results](results/tables/results.md)**

![calibration curves](results/figures/calibration_curves.png)

## What we found

Four small instruct models (Qwen2.5-0.5B, Falcon3-1B, OLMo-2-1B, SmolLM2-1.7B),
GSM8K and closed-book TriviaQA, 200 items × 3 seeds per cell, 48 cells.

# **1. Temperature is not a common scale — the ordering of models by output
diversity changes with temperature.** This needs no benchmark at all:

| Temperature | Models, least to most diverse |
|---:|---|
| 0.1 | falcon3 < qwen2.5 < smollm2 < olmo2 |
| 0.7 | falcon3 < smollm2 < olmo2 < qwen2.5 |
| 1.2 | falcon3 < olmo2 < smollm2 < qwen2.5 |

Which model counts as "most random" depends on where you set the dial. Vocabulary
size does not predict diversity either — the largest vocabulary (Qwen, 152k) is
the most diverse, the smallest (SmolLM2, 49k) sits mid-range.

**2. But at the conventional T=0.7 the confound is small, and correcting it
changed no rankings.** Diversity spread across models is only 1.15x at T=0.7
(against 1.49x at T=1.2). Calibrating to matched diversity produced **0 credible
ranking flips out of 12** model-pair × task comparisons, with mean excess over
the noise floor of **−0.037** — that is, cross-regime flips were *no more common*
than flips caused by changing the random seed alone.

That null is measured, not merely unobserved. The seed-only noise floor reaches
**0.67** for some GSM8K pairs: three of these models sit within a point of each
other at ~40%, so their ordering is close to a coin flip on any given run. A
naive analysis would have reported 2 "sign flips" here. Both were noise.

# improved
**3. The confound lives in long-form generation.** Registered before running:
short answers have fewer sampling decisions, so temperature has less room to act.
Confirmed — the fraction of completions left *byte-identical* by the matching:

| Task | Median tokens | Completions unchanged |
|---|---:|---:|
| GSM8K | 189–310 | 1–9% |
| TriviaQA | 3 | 62–91% |

On TriviaQA the intervention cannot bite: most answers are three confident tokens
# improved
and come out identical either way (Kendall τ = 1.00, zero flips). On GSM8K it
genuinely changes the output — and still moves no ranking beyond noise.

**4. The elaborate metric did not earn its keep — here.** This project argues
that normalised token entropy is the wrong cross-model quantity and builds a
behavioural alternative. On this data the two mostly agree (mean Kendall τ =
**+0.67** across temperatures, and **+1.00** at the tested T=0.7): entropy would
have ordered these four models identically. They part company only at low
temperature (τ = 0.00 at T=0.3), where output is near-deterministic and entropy
is dominated by a tail that sampling never reaches. The theoretical objection
stands — these vocabularies differ by 3x and `log|V|` is not the effective
support — but it is not vindicated empirically at this scale, and saying
otherwise would be overselling.
# 
# improved
**Read this as a bounded negative result**, not a refutation of the premise. The
mechanism is real and demonstrated in (1); what (2) shows is that at the specific
setting benchmarks actually use, for models of this size, it is too small to
reorder a leaderboard.

**The single most valuable extension** is re-running at `--at 1.2`, where the
diversity spread is 1.49x rather than 1.15x. The temperature sweeps are cached,
so it costs the inversions (~8 min) plus one sweep (~1 h).

---

## The idea in one paragraph

# Pick a target diversity `D*`. For each model, sweep temperature and measure how
varied its output actually is; invert that curve to find the temperature where it
hits `D*`. Now every model sits at the same *behavioural* randomness rather than
the same *nominal* setting. Run the benchmark both ways and compare the rankings.

## Why not entropy

Predictive entropy is measured in each model's own vocabulary, and these
vocabularies differ by more than 3x (SmolLM2 49k → Qwen2.5 152k). Normalising by
`log|V|` doesn't rescue it, because the effective support of the distribution is
nothing like the nominal vocabulary size.

Instead the matching quantity is **mean pairwise semantic distance**: draw *n*
samples for a prompt, embed them all in one shared sentence-embedding space, and
average the pairwise cosine distance. Because every model is measured in the
*same* space, the quantity is vocabulary-agnostic — and it is closer to what
people actually mean by "how varied is this model's output".

Normalised entropy is still computed and plotted alongside, as a foil — the
right-hand panel above lets the two be compared directly, so whether the naive
metric happens to agree with behavioural diversity is something you can read off
rather than take on trust.

## Setup

```bash
uv venv --python 3.12
# uv pip install -e ".[dev]"
```

```bash
entropy-matched killcheck                # ~5 min: do the models differ at all at T=0.7?
entropy-matched calibrate                # sweep temperature vs diversity, pick matched temps
entropy-matched sanity                   # greedy T=0 accuracy vs published figures
entropy-matched smoke                    # minutes-long end-to-end check
entropy-matched eval                     # the sweep (resumable)
entropy-matched report                   # tables + figures
```

Runs on a laptop. No paid GPU — developed on an M2 Pro with 16 GB, via MLX.

### Two things this harness has to work around

**Memory, not batch size, is the binding constraint.** mlx-lm keeps a prompt cache
for every *queued* sequence, not just the ones currently generating, so handing it
a few hundred prompts at once exhausts unified memory regardless of
`completion_batch_size`. Work is therefore submitted in bounded chunks, with a
backoff ladder that halves the chunk and retries. Note that MLX does not always
report this as an out-of-memory error — under pressure its batcher can emit a
zero-length attention mask and fail with a confusing shape-broadcast `ValueError`.

**The embedder is pinned to CPU on purpose.** MLX and PyTorch contend for the same
GPU, and when MLX holds it under memory pressure PyTorch's MPS backend returns
# improved
# improved
*silently wrong* embeddings — unrelated sentences come back with cosine similarity
1.0. Since diversity is the quantity being measured, that failure would quietly
collapse every measurement to zero and manufacture a confident null result. Every
embedding batch now carries a canary pair of unrelated sentences and raises if
their distance collapses.

# improved
**Models.** Four instruct-tuned models from four architecture families, spanning
a 3.1x range of vocabulary sizes: `Qwen2.5-0.5B` (152k), `Falcon3-1B` (131k),
`OLMo-2-1B` (100k), `SmolLM2-1.7B` (49k). All ungated. Nothing is trained — this
is inference only. To swap in `Llama-3.2-1B` (128k) or `Gemma-2-2B` (256k), accept
their licenses on the HF model page first and set `HF_TOKEN`; both are download-gated.

**Weights must not be quantized.** Quantization alters logit sharpness — the exact
variable under study — so a 4-bit run would measure quantization noise and report
it as output diversity. Most `mlx-community` repos are 4-bit; this harness loads
the original bf16 weights and asserts non-quantization at load time.

## Design

| | |
|---|---|
| Matching quantity | Mean pairwise semantic distance across *n*=5 samples |
| Target `D*` | Median of the four models' diversity at `T=0.7` |
| Calibration set | 32 neutral open-ended prompts — never GSM8K or TriviaQA |
| Tasks | GSM8K (long CoT, ~190-310 tok observed) and TriviaQA closed-book (~3 tok observed) |
| Regimes | `fixed` (all at T=0.7) vs `matched` (each at its calibrated T) |
| Seeds | 3 per cell — this is what makes the noise floor measurable |

### A flip rate alone means nothing

Rankings also change when you vary *nothing but the random seed*. Small models sit
close together in accuracy and generate noisily, so seed-to-seed reshuffling is
common. Reporting "the ranking changed" without that baseline is reporting noise.

So every flip statistic is measured against a **noise floor** computed the same
way. Both are "the fraction of run-pairs whose A-vs-B ordering disagrees"; the
only difference is whether the two runs share a regime (noise) or span the two
regimes (noise + effect). **The claim is the excess, never the raw rate.**

# improved
A flip is additionally called *credible* only when a paired bootstrap over items
is decisive in **both** directions — P(A>B) > 0.9 under one regime and < 0.1 under
the other. A sign change between two coin-flip margins is not a finding, and the
gap between the strict and loose counts is itself reported.

### Two tasks, and a prediction made in advance

A TriviaQA answer is ~16 tokens; a GSM8K solution is ~150. Far fewer sequential
sampling decisions means temperature has less room to change the trajectory, so
**the effect is expected to be smaller on TriviaQA**. Recording that before
running is deliberate: if it holds, it is a result about *where* the confound
lives (long-form generation), not a post-hoc excuse for a weak number.
# 
## Limitations

Read these before citing any number here.

1. **Small models exaggerate the effect.** Models this size sit closer together in
   accuracy and generate more noisily, so ranking flips are cheaper to find than
   they would be at frontier scale. The measured flip rate is best read as an
   **upper bound** on the frontier-scale effect, not an estimate of it. The
   mechanism — temperature scaling a model's own logits rather than setting
   absolute randomness — is scale-free, but its *magnitude* here is not.

2. **Semantic diversity conflates randomness with incoherence.** A model may score
   high because it samples broadly, or because its output is degenerate. The
   metric cannot tell these apart. Calibrating on neutral prompts where all four
   models are roughly competent mitigates this; it does not eliminate it.

3. **Calibration transfer is imperfect.** One temperature per model, fitted on
   neutral open-ended prompts, is then applied to math and trivia. Section 5 of
   the results measures how far off the match actually lands on the benchmark
   prompts — read it before trusting the word "matched".

4. **A single anchor point, and it was the least favourable one.** `D*` is fixed at
   the median of the models' diversity at `T=0.7`. That is deliberate — it is the
   setting benchmarks actually use — but it is also where these four models happen
#    to sit closest together (1.15x spread, against 1.49x at `T=1.2`). Re-running at
   `--at 1.2` is the single highest-value extension, and costs only the inversions
   (~8 min) plus one sweep, because the temperature curves are already cached.

5. **The intervention was small, and for one model it was nothing.** Three of four
   models calibrated to within 0.03 of the fixed temperature; `olmo2-1b` landed on
   exactly `0.700`, making its two regimes the same run and its six pairwise
   comparisons mechanically zero-excess. The headline reports the informative
   subset separately for this reason. A null from a small intervention is weaker
   evidence than a null from a large one.

6. **200 items per cell** gives roughly ±3.5% standard error, and three of the
   four models land within ~1 point of each other on GSM8K. Their measured
   noise floor of 0.67 says plainly that a single run cannot order them at all —
   which is exactly why the three-seed control exists rather than one run per
   regime.

## Layout

```
entropy_matched/
  engine.py      # the only MLX-facing module: batched sampling, pure temperature
  diversity.py   # semantic distance, distinct-2, normalised entropy
  calibrate.py   # sweep, kill-check, inversion to D*
  tasks/         # GSM8K, TriviaQA -- prompts and scorers
  runner.py      # the resumable two-regime sweep
  analysis.py    # noise floor, paired bootstrap, Kendall tau
  report.py      # tables and figures
```

`pytest tests/` covers the failure modes that are **silent rather than loud** —
the ones that produce plausible numbers instead of a stack trace:

# improved
- sampling truncation left on (caps diversity while output stays fluent), with a
  negative control confirming the test can actually fail
- quantized weights (alters logit sharpness — the variable under study)
- a degenerate embedding backend (would report every model as perfectly deterministic)
- chat-template shape drift across backends (would feed the model the literal
  strings `"input_ids"`/`"attention_mask"` and still generate fluent text)
- scorer edge cases where a bias grows with output length, and so would itself
  vary with temperature
# - a partially-written cell counted as complete, which would evaluate one model on
  fewer items than the others

## License

MIT.

# # Enhanced
# improved

# Enhanced

# Enhanced

# Refined

# Refined

# Enhanced

# # Enhanced

# Refined

# Refined

# Enhanced

# Refined

# Enhanced

# # Refined

# Updated

# Updated

# Updated

# Refined

# Enhanced

# Enhanced

# Updated

# Enhanced

# Refined
# improved

# Updated
