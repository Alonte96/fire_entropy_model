# Results

4 models · 2 tasks · 3 seeds · 200 items per cell

## Headline

# - **Credible ranking flips:** 0 of 12 model-pair × task comparisons.
- **Sign-only flips** (what a naive analysis would report): 2 of 12.
- **Mean excess over the noise floor:** -0.019.
- **Excluding pairs involving `olmo2-1b`** (calibrated to exactly the fixed temperature, so both regimes are the same run): mean excess **-0.037** over 6 informative comparisons.

The excess is the finding. The raw cross-regime flip rate is not, because
rankings also change when nothing varies but the random seed.

## 1. Calibration

![calibration curves](../figures/calibration_curves.png)

| Model | Vocab | Diversity @ T=0.7 | Matched T | Achieved D | Residual | Norm. entropy @ T=0.7 |
|---|---:|---:|---:|---:|---:|---:|
| `qwen2.5-0.5b` | 151,643 | 0.2060 | 0.675 | 0.1943 | -0.0034 | 0.0785 |
| `falcon3-1b` | 131,072 | 0.1791 | 0.775 | 0.2024 | +0.0047 | 0.0634 |
# | `olmo2-1b` | 100,278 | 0.2025 | 0.7 | 0.2025 | +0.0048 | 0.0762 |
| `smollm2-1.7b` | 49,152 | 0.1928 | 0.725 | 0.1941 | -0.0036 | 0.0734 |
# 
Target D\* = 0.1977 (median of the four models at T=0.7). Spread at T=0.7: 0.0269.
# improved
# improved

### How much does a fixed temperature leave the models apart?

| Temperature | Min D | Max D | Spread | Max/Min |
# |---:|---:|---:|---:|---:|
| 0.1 | 0.0710 | 0.1035 | 0.0324 | 1.46x |
| 0.3 | 0.1183 | 0.1472 | 0.0289 | 1.24x |
| 0.5 | 0.1462 | 0.1696 | 0.0234 | 1.16x |
| 0.7 ← | 0.1791 | 0.2060 | 0.0269 | 1.15x |
| 0.9 | 0.2167 | 0.2466 | 0.0299 | 1.14x |
| 1.2 | 0.3165 | 0.4709 | 0.1544 | 1.49x |
| 1.5 | 0.5473 | 0.6537 | 0.1064 | 1.19x |

`←` marks the conventional T=0.7. A larger spread means a fixed temperature leaves the models further apart in actual randomness — i.e. more confound.

### Did the behavioural metric beat the naive one?

| Temperature | Kendall τ (diversity vs entropy) | Agree? |
|---:|---:|---|
| 0.1 | +0.67 | partial |
| 0.3 | +0.00 | unrelated |
| 0.5 | +0.33 | unrelated |
| 0.7 ← | +1.00 | identical order |
| 0.9 | +0.67 | partial |
| 1.2 | +1.00 | identical order |
| 1.5 | +1.00 | identical order |

Mean τ across temperatures: **+0.67**. The two metrics largely agree for these models, and agree *exactly* at the temperature actually tested — so on this evidence the behavioural metric did not buy a different answer. The argument for it remains theoretical (these vocabularies differ by 3x and `log|V|` is not the effective support), but it is not vindicated empirically here. Where they part company is at low temperature, where output is near-deterministic and entropy is dominated by the long tail that sampling never reaches.

# improved
## 2. Accuracy under both regimes

![accuracy shift](../figures/accuracy_shift.png)

| Task | Model | Fixed T=0.7 | Matched D\* | Δ (matched − fixed) |
|---|---|---|---|---:|
| gsm8k | `qwen2.5-0.5b` | 39.7 [34.3–45.2] | 42.5 [37.2–48.0] | +2.8 |
# | gsm8k | `falcon3-1b` | 40.3 [34.8–45.7] | 40.8 [35.5–46.3] | +0.5 |
| gsm8k | `olmo2-1b` | 63.5 [58.0–68.8] | 63.5 [58.0–68.8] | +0.0 |
| gsm8k | `smollm2-1.7b` | 40.2 [35.0–45.3] | 40.3 [35.3–45.5] | +0.2 |
| triviaqa | `qwen2.5-0.5b` | 12.3 [8.3–16.5] | 12.0 [8.0–16.3] | -0.3 |
| triviaqa | `falcon3-1b` | 16.3 [12.0–21.0] | 16.0 [11.7–20.7] | -0.3 |
| triviaqa | `olmo2-1b` | 23.2 [18.0–28.5] | 23.2 [18.0–28.5] | +0.0 |
| triviaqa | `smollm2-1.7b` | 26.8 [21.3–32.5] | 26.3 [20.8–31.8] | -0.5 |

Accuracy in %, with 95% bootstrap CI over items, pooled across seeds.

### Was the intervention real?

| Task | Model | ΔT (matched − fixed) | Completions unchanged |
|---|---|---:|---:|
| gsm8k | `qwen2.5-0.5b` | -0.025 | 4.7% |
| gsm8k | `falcon3-1b` | +0.075 | 1.2% |
| gsm8k | `olmo2-1b` | +0.000 | 100.0% |
# | gsm8k | `smollm2-1.7b` | +0.025 | 8.7% |
| triviaqa | `qwen2.5-0.5b` | -0.025 | 61.7% |
| triviaqa | `falcon3-1b` | +0.075 | 67.5% |
| triviaqa | `olmo2-1b` | +0.000 | 100.0% |
| triviaqa | `smollm2-1.7b` | +0.025 | 91.0% |
# 
⚠ **`olmo2-1b`** calibrated to exactly the fixed temperature, so for that model the two regimes are the *same run* and its completions are 100% identical. Every model pair involving it therefore contributes exactly zero excess by construction — see the split figure in the headline.

### Control: is the token budget doing the work?

| Task | Model | Truncated @ fixed | Truncated @ matched | Median tokens |
|---|---|---:|---:|---:|
| gsm8k | `qwen2.5-0.5b` | 2.0% | 2.0% | 275 |
| gsm8k | `falcon3-1b` | 3.0% | 1.8% | 310 |
| gsm8k | `olmo2-1b` | 5.8% | 5.8% | 189 |
# improved
| gsm8k | `smollm2-1.7b` | 0.5% | 1.8% | 219 |
| triviaqa | `qwen2.5-0.5b` | 1.3% | 1.3% | 3 |
| triviaqa | `falcon3-1b` | 0.7% | 1.3% | 3 |
| triviaqa | `olmo2-1b` | 0.5% | 0.5% | 3 |
| triviaqa | `smollm2-1.7b` | 0.0% | 0.0% | 3 |

Largest fixed-vs-matched gap in truncation rate: **1.3 pp**. A small gap means the accuracy comparison reflects sampling rather than the token budget; a large one would mean the opposite.

## 3. Rankings

| Task | Ranking @ fixed T | Ranking @ matched D\* | Kendall τ |
|---|---|---|---:|
| gsm8k | olmo2-1b > falcon3-1b > smollm2-1.7b > qwen2.5-0.5b | olmo2-1b > qwen2.5-0.5b > falcon3-1b > smollm2-1.7b | +0.33 |
| triviaqa | smollm2-1.7b > olmo2-1b > falcon3-1b > qwen2.5-0.5b | smollm2-1.7b > olmo2-1b > falcon3-1b > qwen2.5-0.5b | +1.00 |

## 4. Flips against the noise floor

| Task | Pair | Noise floor | Cross-regime | Excess | P(A>B) fixed | P(A>B) matched | Credible flip |
|---|---|---:|---:|---:|---:|---:|:---:|
# improved
| gsm8k | `qwen2.5-0.5b` vs `falcon3-1b` | 0.67 | 0.56 | -0.11 | 0.38 | 0.74 | (sign only) |
| gsm8k | `qwen2.5-0.5b` vs `olmo2-1b` | 0.00 | 0.00 | +0.00 | 0.00 | 0.00 | no |
| gsm8k | `qwen2.5-0.5b` vs `smollm2-1.7b` | 0.33 | 0.33 | +0.00 | 0.40 | 0.80 | (sign only) |
# improved
| gsm8k | `falcon3-1b` vs `olmo2-1b` | 0.00 | 0.00 | +0.00 | 0.00 | 0.00 | no |
| gsm8k | `falcon3-1b` vs `smollm2-1.7b` | 0.67 | 0.56 | -0.11 | 0.52 | 0.57 | no |
| gsm8k | `olmo2-1b` vs `smollm2-1.7b` | 0.00 | 0.00 | +0.00 | 1.00 | 1.00 | no |
# | triviaqa | `qwen2.5-0.5b` vs `falcon3-1b` | 0.00 | 0.00 | +0.00 | 0.03 | 0.03 | no |
| triviaqa | `qwen2.5-0.5b` vs `olmo2-1b` | 0.00 | 0.00 | +0.00 | 0.00 | 0.00 | no |
| triviaqa | `qwen2.5-0.5b` vs `smollm2-1.7b` | 0.00 | 0.00 | +0.00 | 0.00 | 0.00 | no |
# improved
| triviaqa | `falcon3-1b` vs `olmo2-1b` | 0.00 | 0.00 | +0.00 | 0.00 | 0.00 | no |
| triviaqa | `falcon3-1b` vs `smollm2-1.7b` | 0.00 | 0.00 | +0.00 | 0.00 | 0.00 | no |
| triviaqa | `olmo2-1b` vs `smollm2-1.7b` | 0.00 | 0.00 | +0.00 | 0.07 | 0.10 | no |

*Noise floor* = fraction of same-regime run-pairs whose ordering disagrees (seed noise alone). *Cross-regime* = the same fraction for run-pairs spanning the two regimes. *Excess* is the claim; the raw cross-regime rate is not. A flip is *credible* only when the paired bootstrap is decisive in opposite directions (P>0.9 one way, P<0.1 the other); `(sign only)` marks the looser criterion a naive analysis would report.

## 5. Did calibration transfer to the benchmark prompts?

Calibration was fitted on neutral open-ended prompts, never on GSM8K or
TriviaQA. These numbers come free from the multiple seeds -- each item was
generated once per seed, which supplies several samples per prompt.
# 
| Task | Model | Realised D @ fixed | Realised D @ matched |
|---|---|---:|---:|
| gsm8k | `falcon3-1b` | 0.1076 | 0.1109 |
| gsm8k | `olmo2-1b` | 0.1121 | 0.1121 |
| gsm8k | `qwen2.5-0.5b` | 0.1421 | 0.1320 |
| gsm8k | `smollm2-1.7b` | 0.1120 | 0.1219 |
| triviaqa | `falcon3-1b` | 0.4326 | 0.4549 |
| triviaqa | `olmo2-1b` | 0.4390 | 0.4390 |
| triviaqa | `qwen2.5-0.5b` | 0.4896 | 0.4636 |
| triviaqa | `smollm2-1.7b` | 0.3448 | 0.3598 |

- **gsm8k**: cross-model spread 0.0345 at fixed T → 0.0211 at matched D\*. Calibration transferred (spread shrank).
- **triviaqa**: cross-model spread 0.1448 at fixed T → 0.1038 at matched D\*. Calibration transferred (spread shrank).

# Updated

# Refined

# Refined

# Enhanced

# Enhanced

# Enhanced

# Refined

# Enhanced

# Updated
# 
# Enhanced

# Enhanced

# Enhanced

# Enhanced

# Refined

# Enhanced
# improved

# Refined
# improved

# Updated

# Updated

# Refined

# Refined

# Refined

# Refined

# Refined

# Updated

# Updated
