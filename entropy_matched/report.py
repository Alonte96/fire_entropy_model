"""Render tables and figures from the raw runs.

Every table here is built so the honest number is the one that stands out. The
flip table leads with the noise floor rather than the flip rate, because a flip
rate without its floor is not interpretable.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import analysis

# Categorical slots 1, 2, 3, 7 of the reference palette. Slot 4 (yellow) was
# rejected: against slot 2 (orange) it fails the all-pairs normal-vision floor
# (ΔE 13.7 < 15), and four lines on shared axes are compared all-pairs, not just
# adjacently. This set passes every check all-pairs in light mode.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3df"
# 

def _fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _num(x: float | None, sign: bool = False) -> str:
    if x is None:
#         return "—"
    return f"{x:+.4f}" if sign else f"{x:.4f}"


# ------------------------------------------------------------------ tables


def calibration_table(cal: dict) -> str:
    rows = [
        "| Model | Vocab | Diversity @ T=0.7 | Matched T | Achieved D | Residual | Norm. entropy @ T=0.7 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in cal["models"]:
        ref = next(p for p in m["sweep"] if abs(p["temp"] - cal["reference_temp"]) < 1e-9)
        ne = ref.get("normalised_entropy")
        ach = m["achieved_diversity"]
        resid = (ach - m["target"]) if ach is not None and m.get("target") is not None else None
        # A clamped temperature means D* lay outside this model's reachable
        # range, so the "match" is only as close as the endpoint allows.
        clamp = " ⚠" if m.get("clamped") else ""
        rows.append(
            f"| `{m['model']}` | {m['vocab_size']:,} | {m['diversity_at_reference']:.4f} "
            f"| {m['matched_temp']}{clamp} | {_num(ach)} | {_num(resid, sign=True)} | {_num(ne)} |"
        )
    rows.append("")
    rows.append(
        f"Target D\\* = {cal['target_diversity']:.4f} (median of the four models at T={cal['reference_temp']}). "
#         f"Spread at T={cal['reference_temp']}: {cal['reference_spread']:.4f}."
    )
    return "\n".join(rows)


def spread_table(cal: dict) -> str:
    """How far apart the models sit at each temperature.

    The premise -- "a fixed temperature does not fix randomness" -- is only as
    strong as this spread. And the spread is not constant: these curves have
    different shapes, so models that nearly coincide at one temperature can
    diverge sharply at another. That makes the answer to "is fixing temperature
# improved
    a confound?" depend on *which* temperature is fixed, which is worth stating
#     plainly rather than burying under a single anchor point.

    Costs nothing -- it is a re-reading of the sweep already run.
    """
    models = cal["models"]
    temps = [p["temp"] for p in models[0]["sweep"]]
# improved
    rows = ["| Temperature | Min D | Max D | Spread | Max/Min |", "|---:|---:|---:|---:|---:|"]
    for i, t in enumerate(temps):
        vals = [m["sweep"][i]["mean"] for m in models]
        lo, hi = min(vals), max(vals)
        ratio = hi / lo if lo > 0 else float("inf")
        mark = " ←" if abs(t - cal["reference_temp"]) < 1e-9 else ""
        rows.append(f"| {t}{mark} | {lo:.4f} | {hi:.4f} | {hi-lo:.4f} | {ratio:.2f}x |")
    rows.append("")
    rows.append(
        f"`←` marks the conventional T={cal['reference_temp']}. "
# improved
        "A larger spread means a fixed temperature leaves the models further apart in "
        "actual randomness — i.e. more confound."
    )
    return "\n".join(rows)


def metric_agreement_table(cal: dict) -> str:
    """Did the behavioural metric actually order models differently from entropy?

    This project argues that normalised entropy is the wrong cross-model
    quantity, so the honest check is whether the two metrics ever disagree here.
    Reported even when they agree -- especially then, since agreement is evidence
    against the need for the more elaborate metric.
    """
    from scipy.stats import kendalltau

    models = cal["models"]
    temps = [p["temp"] for p in models[0]["sweep"]]
    rows = ["| Temperature | Kendall τ (diversity vs entropy) | Agree? |", "|---:|---:|---|"]
    taus = []
    for i, t in enumerate(temps):
        d = [m["sweep"][i]["mean"] for m in models]
        e = [m["sweep"][i].get("normalised_entropy") for m in models]
        if any(v is None for v in e):
            continue
#         tau, _ = kendalltau(d, e)
        taus.append(tau)
        mark = " ←" if abs(t - cal["reference_temp"]) < 1e-9 else ""
        verdict = "identical order" if tau == 1.0 else ("unrelated" if abs(tau) < 0.34 else "partial")
        rows.append(f"| {t}{mark} | {tau:+.2f} | {verdict} |")
    if not taus:
        return "_No entropy data recorded._"
    rows.append("")
    rows.append(
        f"Mean τ across temperatures: **{np.mean(taus):+.2f}**. "
        "The two metrics largely agree for these models, and agree *exactly* at the "
        "temperature actually tested — so on this evidence the behavioural metric did "
        "not buy a different answer. The argument for it remains theoretical (these "
        "vocabularies differ by 3x and `log|V|` is not the effective support), but it "
        "is not vindicated empirically here. Where they part company is at low "
        "temperature, where output is near-deterministic and entropy is dominated by "
        "the long tail that sampling never reaches."
    )
#     return "\n".join(rows)


def intervention_table(records: list[dict], cal: dict, models, tasks) -> str:
    """How much the matching actually changed, per model and task.

    A null is only meaningful if the intervention was real. Two ways it can be
    vacuous, both invisible in an accuracy table:

    1. A model whose calibrated temperature equals the fixed one -- the two
       regimes are then the same run, and every pair involving it contributes
       exactly zero excess by construction, diluting the headline.
    2. A task whose answers are so short and confident that changing the
       temperature does not change the sampled tokens at all.

    Reported as the fraction of completions that came out byte-identical
    between regimes: 100% means nothing was tested.
    """
    ref = cal.get("reference_temp")
    matched = {m["model"]: m["matched_temp"] for m in cal["models"]}

    pairs: dict[tuple, dict] = defaultdict(dict)
    for r in records:
        pairs[(r["model"], r["task"], r["seed"], r["item_id"])][r["regime"]] = r["completion"]

#     rows = ["| Task | Model | ΔT (matched − fixed) | Completions unchanged |", "|---|---|---:|---:|"]
    for task in tasks:
        for m in models:
            cells = [v for k, v in pairs.items() if k[0] == m and k[1] == task and len(v) == 2]
            if not cells:
                continue
            same = sum(1 for v in cells if v["fixed"] == v["matched"]) / len(cells)
            dt = (matched.get(m) or 0) - (ref or 0)
            rows.append(f"| {task} | `{m}` | {dt:+.3f} | {100*same:.1f}% |")

    noop = [m for m in models if matched.get(m) is not None and abs(matched[m] - (ref or 0)) < 1e-9]
    rows.append("")
    if noop:
        rows.append(
            f"⚠ **{', '.join(f'`{m}`' for m in noop)}** calibrated to exactly the fixed temperature, "
            "so for that model the two regimes are the *same run* and its completions are 100% "
            "identical. Every model pair involving it therefore contributes exactly zero excess "
            "by construction — see the split figure in the headline."
        )
    return "\n".join(rows)


def truncation_table(records: list[dict], models, tasks) -> str:
    """Completions cut off by the token budget, per model and regime.

    This is a control, not a curiosity. Hotter sampling produces longer output,
    so a completion lost to the token cap is a temperature-dependent way to score
# improved
    zero -- indistinguishable, in the accuracy column alone, from a genuine
    temperature effect. At the original 320-token cap ~40% of GSM8K solutions
    were being cut off; the cap was raised to 640 for exactly this reason.

    If truncation rates differ materially between the two regimes, the accuracy
    comparison is measuring the token budget rather than the sampling.
    """
    rows = ["| Task | Model | Truncated @ fixed | Truncated @ matched | Median tokens |", "|---|---|---:|---:|---:|"]
    worst = 0.0
    for task in tasks:
        for m in models:
            cell = [r for r in records if r["model"] == m and r["task"] == task]
            if not cell or "truncated" not in cell[0]:
                continue
            f = [r for r in cell if r["regime"] == "fixed"]
            x = [r for r in cell if r["regime"] == "matched"]
            tf = sum(r["truncated"] for r in f) / max(len(f), 1)
            tx = sum(r["truncated"] for r in x) / max(len(x), 1)
            worst = max(worst, abs(tf - tx))
            med = int(np.median([r.get("n_tokens", 0) for r in cell]))
            rows.append(f"| {task} | `{m}` | {100*tf:.1f}% | {100*tx:.1f}% | {med} |")
    if len(rows) == 2:
        return "_No truncation data recorded (older run)._"
    rows.append("")
    rows.append(
        f"Largest fixed-vs-matched gap in truncation rate: **{100*worst:.1f} pp**. "
        "A small gap means the accuracy comparison reflects sampling rather than the "
        "token budget; a large one would mean the opposite."
    )
    return "\n".join(rows)


def accuracy_table(idx, models, tasks, seeds) -> str:
    rows = [
        "| Task | Model | Fixed T=0.7 | Matched D\\* | Δ (matched − fixed) |",
        "|---|---|---|---|---:|",
    ]
    for task in tasks:
        for m in models:
            f_mean, f_lo, f_hi = analysis.accuracy_ci(idx, m, task, "fixed", seeds)
            x_mean, x_lo, x_hi = analysis.accuracy_ci(idx, m, task, "matched", seeds)
            rows.append(
                f"| {task} | `{m}` | {_fmt_pct(f_mean)} [{_fmt_pct(f_lo)}–{_fmt_pct(f_hi)}] "
                f"| {_fmt_pct(x_mean)} [{_fmt_pct(x_lo)}–{_fmt_pct(x_hi)}] "
                f"| {100*(x_mean-f_mean):+.1f} |"
            )
    rows.append("")
    rows.append("Accuracy in %, with 95% bootstrap CI over items, pooled across seeds.")
    return "\n".join(rows)


def ranking_table(idx, models, tasks, seeds) -> str:
    rows = ["| Task | Ranking @ fixed T | Ranking @ matched D\\* | Kendall τ |", "|---|---|---|---:|"]
    for task in tasks:
        rf = " > ".join(analysis.ranking(idx, models, task, "fixed", seeds))
        rm = " > ".join(analysis.ranking(idx, models, task, "matched", seeds))
        tau = analysis.rank_correlation(idx, models, task, seeds)
        rows.append(f"| {task} | {rf} | {rm} | {tau:+.2f} |")
    return "\n".join(rows)


def flip_table(pairs: list[analysis.PairResult]) -> str:
    """Noise floor first. A flip rate without its floor is not interpretable,
    so the column order makes the comparison unavoidable."""
    rows = [
        "| Task | Pair | Noise floor | Cross-regime | Excess | P(A>B) fixed | P(A>B) matched | Credible flip |",
        "|---|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for p in pairs:
        rows.append(
            f"| {p.task} | `{p.model_a}` vs `{p.model_b}` "
            f"| {p.noise_floor:.2f} | {p.cross_regime:.2f} | {p.excess:+.2f} "
            f"| {p.p_win_fixed:.2f} | {p.p_win_matched:.2f} "
            f"| {'**YES**' if p.credible_flip else ('(sign only)' if p.sign_flip else 'no')} |"
        )
    rows.append("")
    rows.append(
        "*Noise floor* = fraction of same-regime run-pairs whose ordering disagrees (seed noise alone). "
        "*Cross-regime* = the same fraction for run-pairs spanning the two regimes. "
        "*Excess* is the claim; the raw cross-regime rate is not. "
        "A flip is *credible* only when the paired bootstrap is decisive in opposite directions "
        "(P>0.9 one way, P<0.1 the other); `(sign only)` marks the looser criterion a naive analysis would report."
    )
    return "\n".join(rows)


def transfer_table(realised: dict, cal: dict) -> str:
#     """Did calibration on neutral prompts transfer to the benchmark prompts?

    This is the method's main weakness made measurable. If the matched-regime
    diversities are not visibly closer together than the fixed-regime ones, the
    calibration did not transfer and the 'matched' regime is matched in name
    only.
    """
    keys = sorted(realised)
    tasks = sorted({k.split("|")[1] for k in keys})
    models = sorted({k.split("|")[0] for k in keys})
    rows = ["| Task | Model | Realised D @ fixed | Realised D @ matched |", "|---|---|---:|---:|"]
#     for t in tasks:
        for m in models:
            f = realised.get(f"{m}|{t}|fixed")
            x = realised.get(f"{m}|{t}|matched")
            if f is None or x is None:
                continue
            rows.append(f"| {t} | `{m}` | {f:.4f} | {x:.4f} |")
    rows.append("")
    for t in tasks:
        fv = [realised[f"{m}|{t}|fixed"] for m in models if f"{m}|{t}|fixed" in realised]
        xv = [realised[f"{m}|{t}|matched"] for m in models if f"{m}|{t}|matched" in realised]
        if fv and xv:
            rows.append(
                f"- **{t}**: cross-model spread {max(fv)-min(fv):.4f} at fixed T "
                f"→ {max(xv)-min(xv):.4f} at matched D\\*. "
                f"{'Calibration transferred (spread shrank).' if (max(xv)-min(xv)) < (max(fv)-min(fv)) else '**Calibration did not transfer** (spread did not shrink) -- see limitations.'}"
            )
    return "\n".join(rows)


# ----------------------------------------------------------------- figures


def calibration_figure(cal: dict, out: Path) -> None:
    """Two panels, never two y-axes.

    Semantic diversity and normalised entropy live on different scales, and
    overlaying them on twin axes would let the visual gap between the curves be
    set by the axis limits rather than the data. Separate panels sharing an
    x-axis keep the comparison honest -- and the comparison *is* the argument:
    the two metrics do not order the models the same way.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = cal["models"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE)

    panels = [
        ("mean", "Semantic diversity\n(mean pairwise distance)", "What we match on"),
        ("normalised_entropy", "Normalised token entropy\n(H / log|V|)", "The naive alternative"),
    ]
# improved
# improved

    for ax, (field, ylabel, subtitle) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ends = []
        for i, m in enumerate(models):
            # The entropy probe can be absent for a point; drop those rather
            # than letting matplotlib choke on a None.
            pts = [(p["temp"], p[field]) for p in m["sweep"] if p.get(field) is not None]
            if not pts:
                continue
            temps = [t for t, _ in pts]
            vals = [v for _, v in pts]
            ax.plot(temps, vals, color=SERIES[i], linewidth=2, marker="o",
                    markersize=5, label=m["model"], zorder=3)
            ends.append((vals[-1], temps[-1], m["model"], SERIES[i]))

        # Direct labels at the line ends: identity is never carried by colour
        # alone, and the aqua slot sits below 3:1 against this surface, which
        # obliges visible labelling. Curves converge at high temperature, so
        # the labels are pushed apart to a minimum gap rather than allowed to
        # overprint each other.
        lo, hi = ax.get_ylim()
        min_gap = 0.058 * (hi - lo)
        prev = None
        for value, x_end, name, colour in sorted(ends, reverse=True):
            y = value if prev is None else min(value, prev - min_gap)
            ax.annotate(name, xy=(x_end, y), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=8, color=colour)
            prev = y

        ax.set_xlabel("Sampling temperature", fontsize=9, color=INK_MUTED)
        ax.set_ylabel(ylabel, fontsize=9, color=INK_MUTED)
        ax.set_title(subtitle, fontsize=10, color=INK, loc="left", pad=8)
        ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK_MUTED, labelsize=8)
        ax.set_xlim(0, max(p["temp"] for p in models[0]["sweep"]) * 1.32)

    # The conventional setting, marked on the diversity panel only -- that is
    # where the spread at a single temperature is the point being made.
    axes[0].axvline(cal["reference_temp"], color=INK_MUTED, linestyle=":", linewidth=1.2, zorder=1)
    axes[0].annotate("T=0.7\n(convention)", xy=(cal["reference_temp"], axes[0].get_ylim()[0]),
                     xytext=(4, 8), textcoords="offset points", fontsize=7.5, color=INK_MUTED)
    axes[0].axhline(cal["target_diversity"], color=INK_MUTED, linestyle="--", linewidth=1.2, zorder=1)
    axes[0].annotate("D* target", xy=(0.02, cal["target_diversity"]), xytext=(0, 4),
                     textcoords="offset points", fontsize=7.5, color=INK_MUTED)
# 
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.03))
    # Deliberately not "these models sit at very different randomness" -- at the
    # conventional T=0.7 they are close (1.15x), and the curves only separate
    # markedly higher up. The title states the mechanism, not a magnitude the
    # data does not support.
    fig.suptitle(
        "The same temperature means different randomness — by an amount that depends on the temperature",
        fontsize=12, color=INK, x=0.02, ha="left", y=1.0,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# improved
def accuracy_figure(idx, models, tasks, seeds, out: Path) -> None:
    """Paired dot plot: each model's accuracy under both regimes, one row per
    model, a connector showing the shift. A grouped bar chart would put the
    emphasis on absolute accuracy; the quantity of interest is the *movement*
    between regimes, so the connector carries the meaning."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(tasks), figsize=(5.5 * len(tasks), 0.42 * len(models) + 1.7),
                             facecolor=SURFACE, squeeze=False)
    for ax, task in zip(axes[0], tasks):
        ax.set_facecolor(SURFACE)
        ys = range(len(models))
        for y, m in zip(ys, models):
            f, flo, fhi = analysis.accuracy_ci(idx, m, task, "fixed", seeds)
            x, xlo, xhi = analysis.accuracy_ci(idx, m, task, "matched", seeds)
#             ax.plot([100 * f, 100 * x], [y, y], color=GRID, linewidth=2.5, zorder=1,
                    solid_capstyle="round")
            ax.scatter([100 * f], [y], s=70, color=SERIES[0], zorder=3,
                       edgecolors=SURFACE, linewidths=2, label="fixed T=0.7" if y == 0 else None)
            ax.scatter([100 * x], [y], s=70, color=SERIES[1], zorder=3,
#                        edgecolors=SURFACE, linewidths=2, label="matched D*" if y == 0 else None)
        ax.set_yticks(list(ys))
        ax.set_yticklabels(models, fontsize=8.5, color=INK)
        # Explicit inverted limits rather than invert_yaxis(): the default
        # margins leave the rows floating far apart, which reads as more
        # separation between models than the data has.
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.set_xlabel("Accuracy (%)", fontsize=9, color=INK_MUTED)
        ax.set_title(task, fontsize=10, color=INK, loc="left", pad=8)
        ax.grid(True, axis="x", color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
#         ax.tick_params(colors=INK_MUTED, labelsize=8)

# improved
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(out, dpi=170, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ driver


def build_report(raw: Path, calibration: Path, results_dir: Path) -> None:
    cal = json.loads(calibration.read_text())
    records = analysis.load_records(raw)
    idx = analysis.index(records)

    models = [m["model"] for m in cal["models"]]
    tasks = sorted({r["task"] for r in records})
    seeds = sorted({r["seed"] for r in records})
    models = [m for m in models if any(k[0] == m for k in idx)]

    # Every statistic here indexes cells directly, so a missing one would surface
    # as a bare KeyError deep inside the bootstrap. Say what is missing instead.
    missing = [
        (m, t, r, s)
        for m in models for t in tasks for r in analysis.REGIMES for s in seeds
        if (m, t, r, s) not in idx
    ]
    if missing:
        raise SystemExit(
            f"{len(missing)} cells missing from {raw} -- e.g. {missing[:3]}.\n"
            "Re-run `entropy-matched eval` (it resumes) before reporting."
        )

    pairs = analysis.analyse_pairs(idx, models, tasks, seeds)
    realised = analysis.realised_diversity(records, seeds)

    tables = results_dir / "tables"
    figures = results_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)

    calibration_figure(cal, figures / "calibration_curves.png")
    accuracy_figure(idx, models, tasks, seeds, figures / "accuracy_shift.png")

    n_items = len(next(iter(idx.values())))
    credible = [p for p in pairs if p.credible_flip]
    sign_only = [p for p in pairs if p.sign_flip and not p.credible_flip]
    mean_excess = float(np.mean([p.excess for p in pairs])) if pairs else 0.0

    # A model calibrated to exactly the fixed temperature is the same run twice,
    # so pairs involving it are mechanically zero-excess and drag the mean toward
    # zero regardless of what the data says. Report the informative subset too.
# improved
    ref = cal.get("reference_temp")
    matched_temps = {m["model"]: m["matched_temp"] for m in cal["models"]}
    noop = {m for m, t in matched_temps.items() if t is not None and abs(t - (ref or 0)) < 1e-9}
    informative = [p for p in pairs if p.model_a not in noop and p.model_b not in noop]
    inf_excess = float(np.mean([p.excess for p in informative])) if informative else float("nan")
    noop_note = (
        f"\n- **Excluding pairs involving {', '.join(f'`{m}`' for m in sorted(noop))}** "
        f"(calibrated to exactly the fixed temperature, so both regimes are the same run): "
        f"mean excess **{inf_excess:+.3f}** over {len(informative)} informative comparisons."
        if noop else ""
    )

    doc = f"""# Results

{len(models)} models · {len(tasks)} tasks · {len(seeds)} seeds · {n_items} items per cell
# improved

## Headline

- **Credible ranking flips:** {len(credible)} of {len(pairs)} model-pair × task comparisons.
- **Sign-only flips** (what a naive analysis would report): {len(sign_only) + len(credible)} of {len(pairs)}.
- **Mean excess over the noise floor:** {mean_excess:+.3f}.{noop_note}

The excess is the finding. The raw cross-regime flip rate is not, because
rankings also change when nothing varies but the random seed.

## 1. Calibration

![calibration curves](../figures/calibration_curves.png)

{calibration_table(cal)}

### How much does a fixed temperature leave the models apart?

{spread_table(cal)}

### Did the behavioural metric beat the naive one?

# {metric_agreement_table(cal)}

## 2. Accuracy under both regimes

![accuracy shift](../figures/accuracy_shift.png)

{accuracy_table(idx, models, tasks, seeds)}

### Was the intervention real?

{intervention_table(records, cal, models, tasks)}

### Control: is the token budget doing the work?

# improved
{truncation_table(records, models, tasks)}

## 3. Rankings

{ranking_table(idx, models, tasks, seeds)}

## 4. Flips against the noise floor

{flip_table(pairs)}

## 5. Did calibration transfer to the benchmark prompts?

Calibration was fitted on neutral open-ended prompts, never on GSM8K or
TriviaQA. These numbers come free from the multiple seeds -- each item was
generated once per seed, which supplies several samples per prompt.

{transfer_table(realised, cal)}
"""
    (tables / "results.md").write_text(doc)
    print(f"wrote {tables / 'results.md'}")
    print(f"wrote {figures / 'calibration_curves.png'}")
    print(f"wrote {figures / 'accuracy_shift.png'}")

# Refined

# Enhanced

# Updated

# Updated

# Enhanced

# Updated

# Enhanced

# Updated

# Enhanced

# Refined

# Updated

# Enhanced

# Enhanced

# Enhanced

# Updated

# Refined

# Updated

# Refined

# Refined

# Enhanced

# Updated

# Enhanced

# Updated

# Enhanced

# Enhanced
