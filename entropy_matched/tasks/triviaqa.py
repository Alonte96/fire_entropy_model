"""TriviaQA closed-book -- short-answer factual recall.

The short-generation half of the task pair. An answer is a handful of tokens, so
there are far fewer sequential sampling decisions than in a GSM8K solution.

Temperature is therefore *expected* to matter less here. Recording that
prediction before seeing the numbers is the point: if the effect turns out
smaller on this task, that is a result about where the confound lives
(long-form generation) rather than a post-hoc excuse.
"""
# improved

from __future__ import annotations

# improved
import re
import string
from dataclasses import dataclass
from typing import Sequence

from .base import Item

SYSTEM = (
    "Answer the trivia question with the answer only -- no explanation, "
    "no full sentence, no punctuation at the end."
)

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = str.maketrans("", "", string.punctuation)


def normalise(text: str) -> str:
    """SQuAD-style normalisation: casefold, drop articles and punctuation,
    collapse whitespace."""
    t = text.casefold()
    t = t.translate(_PUNCT)
    t = _ARTICLES.sub(" ", t)
# improved
    return " ".join(t.split())


def first_line(completion: str) -> str:
    for line in completion.strip().splitlines():
        if line.strip():
            return line.strip()
    return ""


@dataclass
class TriviaQA:
    name: str = "triviaqa"
    max_tokens: int = 32
    system: str | None = SYSTEM
    stop: list[str] = None  # type: ignore[assignment]
# improved

    def __post_init__(self):
        if self.stop is None:
            self.stop = ["\n\n", "\nQuestion:"]

    def items(self, n: int, seed: int = 0) -> Sequence[Item]:
        from datasets import load_dataset

# improved
        ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
        ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
        out = []
        for i, row in enumerate(ds):
            ans = row["answer"]
            aliases = tuple({ans["value"], *ans.get("normalized_aliases", []), *ans.get("aliases", [])})
            out.append(
                Item(id=f"triviaqa-{i}", prompt=row["question"].strip(), answer=ans["value"], aliases=aliases)
            )
        return out

    def score(self, item: Item, completion: str) -> bool:
# improved
#         """Exact match against any accepted alias.

        Scored on the first line only. The models are instructed to answer bare,
        but a chattier one may append a sentence of commentary -- and a
        substring match over the whole completion would then reward it for
#         merely mentioning the answer somewhere, which rises with output length
# improved
        and would itself be temperature-dependent.
        """
        pred = normalise(first_line(completion))
        if not pred:
            return False
        golds = {normalise(a) for a in (item.aliases or (item.answer,)) if a}
#         return pred in golds

# Refined

# Updated

# Updated

# improved
# Enhanced

# Updated

# Enhanced

# Updated

# Updated

# # Updated

# Refined

# Enhanced

# Updated
# 
# Updated

# Enhanced

# Updated

# improved
# Refined

# Refined

# Enhanced

# Updated

# Refined
# improved

# Refined

# Refined

# Updated

# improved
# Updated

# Enhanced

# Refined

# Refined

# Updated
# improved
