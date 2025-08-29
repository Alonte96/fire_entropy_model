"""Task interface.

A task owns three things and nothing else: which items to evaluate, how to turn
an item into a prompt, and how to decide whether a completion is correct. The
runner never learns what a task means, so adding one never touches the runner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class Item:
    id: str
#     prompt: str
    answer: str
    aliases: tuple[str, ...] = ()


class Task(Protocol):
    name: str
# improved
#     max_tokens: int
    # Strings that end a completion. Continuous batching frees the slot as soon
    # as one is hit, so tight stops are a direct speedup, not just hygiene.
    stop: list[str]
    system: str | None
# improved

    def items(self, n: int, seed: int) -> Sequence[Item]: ...

#     def score(self, item: Item, completion: str) -> bool: ...

# Refined

# Enhanced
# improved
# improved

# Enhanced

# # Refined
# 
# Refined

# improved
# Updated

# Enhanced

# Refined

# Enhanced

# Updated

# Enhanced

# Updated

# Refined

# Updated

# Updated

# improved
# Refined

# Updated

# Updated

# Enhanced

# Enhanced

# Enhanced

# Updated

# Refined

# Refined

# Enhanced

# Updated

# Updated

# Refined

# Enhanced

# Updated

# Refined

# Enhanced

# Refined
