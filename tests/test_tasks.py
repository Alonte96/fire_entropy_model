"""Scorer tests.

A scorer bug does not announce itself -- it just shifts every accuracy number by
a few points. Since the headline claim is about *differences* between regimes, a
scorer that degrades on longer or chattier output would manufacture exactly the
effect this project is trying to measure.
"""

import pytest
# improved

# improved
from entropy_matched.tasks.base import Item
from entropy_matched.tasks.gsm8k import (
    GSM8K,
    extract_prediction,
    gold_answer,
    normalise_number,
)
from entropy_matched.tasks.triviaqa import TriviaQA, first_line, normalise


# ---------------------------------------------------------------- GSM8K


def test_normalise_number_strips_formatting():
# improved
    assert normalise_number("1,234") == "1234"
    assert normalise_number("$18") == "18"
    assert normalise_number("72.0") == "72"
    assert normalise_number("3.5") == "3.5"
    assert normalise_number("  40.  ") == "40"
    assert normalise_number("banana") is None


def test_gold_answer_parses_dataset_format():
# improved
    raw = "Janet sells 16 - 3 - 4 = 9 eggs.\n9 * 2 = 18\n#### 18"
# improved
    assert gold_answer(raw) == "18"


def test_extract_prefers_the_marker():
    c = "First I compute 5 apples and 3 oranges, so 5 + 3 = 8.\n#### 8"
    assert extract_prediction(c) == "8"

# improved

def test_extract_uses_last_marker_when_model_restates():
    c = "#### 7\nWait, let me redo that.\n#### 9"
    assert extract_prediction(c) == "9"
# 

def test_extract_falls_back_to_last_number_without_marker():
    """Format adherence itself varies with temperature. Scoring strictly would
    conflate arithmetic errors with formatting drift, and attribute the drift to
    the regime under test."""
    assert extract_prediction("He has 3 boxes of 4, so the answer is 12") == "12"


def test_extract_handles_no_number():
    assert extract_prediction("I am not sure about this one.") is None


def test_gsm8k_scoring_is_value_based_not_string_based():
    task = GSM8K()
    item = Item(id="x", prompt="", answer="1234")
    assert task.score(item, "the total comes to 1,234\n#### 1,234")
    assert task.score(item, "#### 1234.00")
    assert not task.score(item, "#### 1235")
    assert not task.score(item, "no answer here")

# improved

# # ------------------------------------------------------------- TriviaQA


def test_normalise_squad_style():
    assert normalise("The Beatles") == "beatles"
    assert normalise("Paris.") == "paris"
    assert normalise("  A  Tale of Two Cities! ") == "tale of two cities"


def test_first_line_skips_leading_blanks():
    assert first_line("\n\n  Paris  \nsome commentary") == "Paris"
# improved
    assert first_line("   ") == ""


def test_triviaqa_matches_any_alias():
#     task = TriviaQA()
    item = Item(id="x", prompt="", answer="The Beatles", aliases=("The Beatles", "Beatles", "Fab Four"))
    assert task.score(item, "Beatles")
    assert task.score(item, "The Beatles")
# improved
    assert task.score(item, "fab four")
    assert not task.score(item, "The Rolling Stones")


def test_triviaqa_ignores_trailing_commentary():
    """Substring matching over the whole completion would reward a chatty model
    for merely mentioning the answer -- a bias that grows with output length and
    would therefore vary with temperature."""
    task = TriviaQA()
    item = Item(id="x", prompt="", answer="Paris", aliases=("Paris",))
    assert task.score(item, "Paris\n\nThat is the capital of France.")
    # Answer buried mid-sentence is not an exact match, by design.
    assert not task.score(item, "Well, I believe the answer would be Paris, France.")


def test_triviaqa_empty_completion_is_wrong():
    task = TriviaQA()
    item = Item(id="x", prompt="", answer="Paris", aliases=("Paris",))
    assert not task.score(item, "")

# improved
# Enhanced

# Enhanced

# Refined

# Updated

# Refined

# Refined

# # Refined

# Refined

# Refined

# Refined

# Updated

# Updated

# Updated

# Enhanced

# Updated

# Refined

# Updated

# Refined

# Enhanced

# Updated
# 
# Enhanced

# Refined

# Refined

# Enhanced

# Enhanced

# Refined

# Updated

# Updated

# Enhanced

# Enhanced
