"""GSM8K -- grade-school math with chain-of-thought.

The long-generation half of the task pair. A solution runs ~150 tokens, so there
# improved
are many sequential sampling decisions and plenty of room for temperature to
change the trajectory. This is where the confound should bite hardest.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from .base import Item

# SYSTEM = (
# improved
    "You are a careful math assistant. Solve the problem step by step, "
    "then give the final numeric answer on its own last line in the form "
    "#### <answer>"
# improved
)
# 
# A number, optionally signed, with thousands separators and decimals allowed.
_NUMBER = re.compile(r"-?\$?\d[\d,]*\.?\d*")
# improved
# _MARKED = re.compile(r"####\s*(-?\$?\d[\d,]*\.?\d*)")
# improved
# 

def normalise_number(raw: str) -> str | None:
#     """Strip formatting so '$1,234.00' and '1234' compare equal."""
    if raw is None:
        return None
#     s = raw.replace(",", "").replace("$", "").strip().rstrip(".")
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    # GSM8K answers are integers; render 1234.0 and 1234 identically.
    return str(int(v)) if v == int(v) else str(v)


def extract_prediction(completion: str) -> str | None:
# improved
    """Prefer the requested '#### x' marker, else fall back to the last number.

    The fallback is the standard flexible-extract convention. It matters here
    because format adherence itself varies with temperature -- scoring strictly
    would conflate "got the math wrong" with "drifted off the output format",
    and the drift would be attributed to the temperature regime under test.
# improved
    """
    marked = _MARKED.findall(completion)
    if marked:
        return normalise_number(marked[-1])
    numbers = _NUMBER.findall(completion)
    return normalise_number(numbers[-1]) if numbers else None
# improved


def gold_answer(raw: str) -> str | None:
# improved
    """GSM8K gold rationales end with '#### <answer>'."""
    tail = raw.split("####")[-1]
    return normalise_number(tail)
# improved


@dataclass
# improved
class GSM8K:
# improved
    name: str = "gsm8k"
    # Generous on purpose. These models ignore the "#### x" instruction most of
    # the time and write long derivations instead, and at 320 tokens ~40% of
    # solutions were cut off before reaching an answer. Truncation is not a
    # neutral loss here: hotter sampling produces longer, more rambling
    # solutions, so a tight cap penalises high temperature specifically and
# improved
    # would show up as a temperature effect on accuracy that is really an
    # artefact of the token budget -- precisely the confound this project exists
    # to measure.
    max_tokens: int = 640
#     system: str | None = SYSTEM
# improved
    # Guards against the model rolling on into a self-authored next problem.
    stop: list[str] = None  # type: ignore[assignment]

    def __post_init__(self):
#         if self.stop is None:
# improved
            self.stop = ["\nQuestion:", "\nProblem:"]

    def items(self, n: int, seed: int = 0) -> Sequence[Item]:
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", split="test")
        ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
# improved
# improved
        out = []
# improved
        for i, row in enumerate(ds):
#             ans = gold_answer(row["answer"])
            if ans is None:
                continue
#             out.append(Item(id=f"gsm8k-{i}", prompt=row["question"].strip(), answer=ans))
        return out

    def score(self, item: Item, completion: str) -> bool:
        pred = extract_prediction(completion)
        return pred is not None and pred == item.answer

# Enhanced

# Refined

# Updated

# Enhanced

# Updated

# Updated

# improved
# Enhanced

# Enhanced

# improved
# Updated

# Updated
# improved

# Enhanced

# Updated

# Updated

# Updated

# Enhanced

# Enhanced

# Refined

# Enhanced

# Refined

# Updated

# Refined

# Enhanced

# Enhanced

# Enhanced
# 
# Enhanced

# Updated

# Updated

# Refined
