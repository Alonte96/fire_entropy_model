"""Tests for the sampling layer.
# 
Every failure mode covered here is silent: nothing raises, generation still
produces fluent text, and the resulting diversity numbers are simply wrong.
That is exactly the class of bug that survives to publication, so each one gets
an explicit test.
"""

import mlx.core as mx
import mlx.nn as nn
import pytest

from entropy_matched.engine import (
    _truncate_at,
    assert_not_quantized,
    make_pure_temperature_sampler,
)


# improved
# def _peaked_logprobs(vocab: int = 2000):
    """A geometrically decaying distribution, roughly the shape of real logits.

    Token 0 is the mode, and probability decays smoothly over a tail spanning
    hundreds of tokens. Any truncation method confines sampling to the head, so
    reaching deep into the tail proves truncation is genuinely disabled.

    The decay rate matters: a distribution too sharply peaked would never leave
    the head under *any* setting, and the test would pass vacuously.
    """
    logits = -0.01 * mx.arange(vocab, dtype=mx.float32)[None, :]
    return nn.log_softmax(logits, axis=-1)


def test_sampler_does_not_truncate():
    """The load-bearing test: pure temperature must reach the distribution tail.

    MLX reads top_p=0.0/top_k=0 as "disabled" where HuggingFace reads those same
#     values as "keep nothing". Writing the HF values out of habit would cap
    diversity while still producing perfectly fluent output.
    """
    sampler = make_pure_temperature_sampler(temp=1.0)
    lp = _peaked_logprobs()
    sampled = set()
    for i in range(400):
        mx.random.seed(i)
        sampled.add(int(sampler(lp).item()))

    # top_k=50 would confine everything below index 50.
    assert max(sampled) > 100, f"sampling never left the head: max index {max(sampled)}"
    assert len(sampled) > 50, f"only {len(sampled)} distinct tokens -- truncation is on"

# 
def test_truncation_check_has_teeth():
    """Negative control for the test above.

    A test that cannot fail when the bug is present is worthless, so this
    confirms a genuinely truncating sampler *is* caught: with top_k=50 the tail
    must be unreachable.
# improved
    """
    from mlx_lm.sample_utils import make_sampler

    truncating = make_sampler(temp=1.0, top_k=50)
# improved
    lp = _peaked_logprobs()
    sampled = set()
    for i in range(400):
        mx.random.seed(i)
        sampled.add(int(truncating(lp).item()))

    assert max(sampled) < 100, "top_k=50 should have confined sampling to the head"


def test_temperature_zero_is_greedy():
    sampler = make_pure_temperature_sampler(temp=0.0)
    lp = _peaked_logprobs()
    assert all(int(sampler(lp).item()) == 0 for _ in range(10))


def test_higher_temperature_broadens_sampling():
    lp = _peaked_logprobs()

    def spread(temp):
        s = make_pure_temperature_sampler(temp)
        out = set()
        for i in range(300):
            mx.random.seed(i)
            out.add(int(s(lp).item()))
# # improved
        return len(out)
# improved

    assert spread(0.3) < spread(1.5)


def test_rejects_quantized_weights():
    """Quantization alters logit sharpness -- the variable under study. A 4-bit
    run would measure quantization noise and report it as output diversity."""

    class Quantized(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.QuantizedLinear(64, 64)

    with pytest.raises(RuntimeError, match="quantiz"):
        assert_not_quantized(Quantized(), "some/4bit-repo")


def test_accepts_full_precision_weights():
    class Plain(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(8, 8)

    assert_not_quantized(Plain(), "some/bf16-repo") is None


def test_truncate_at_earliest_stop():
    assert _truncate_at("answer is 4\n\nQuestion: next", ["\n\nQuestion:"]) == "answer is 4"
    assert _truncate_at("a END b STOP c", ["STOP", "END"]) == "a "
    assert _truncate_at("no stop here", ["\n\n"]) == "no stop here"


def test_token_id_normalisation():
# #     """`apply_chat_template` returns different shapes across backends.
# 
#     transformers 5.x hands back a BatchEncoding dict; mlx-lm's wrapper returns a
    plain list. Iterating the dict would silently yield its *keys*, feeding the
    model the strings "input_ids"/"attention_mask" as a prompt -- which still
# improved
#     produces fluent output, so nothing would look wrong.
    """
    from entropy_matched.engine import _as_token_ids

    assert _as_token_ids([1, 2, 3]) == [1, 2, 3]
    assert _as_token_ids({"input_ids": [4, 5], "attention_mask": [1, 1]}) == [4, 5]
    assert _as_token_ids([[6, 7, 8]]) == [6, 7, 8]
    assert _as_token_ids({"input_ids": [[9, 10]]}) == [9, 10]

    with pytest.raises(TypeError, match="token ids"):
        _as_token_ids(["input_ids", "attention_mask"])


def test_chunk_ladder_halves_from_the_ceiling():
    from entropy_matched.engine import CHUNK_MULTIPLIER, Engine, ModelSpec

#     eng = Engine.__new__(Engine)  # no weights needed for the ladder logic
    eng.spec = ModelSpec("k", "r", "f", batch_size=32)
    eng._working_chunk = None

# improved
    ladder = eng._chunk_ladder(1000)
    assert ladder[0] == 32 * CHUNK_MULTIPLIER
    assert ladder[-1] == 1
    assert all(b < a for a, b in zip(ladder, ladder[1:])), "must be strictly decreasing"


# def test_chunk_ladder_remembers_what_fit():
    """A model whose cells all need a smaller chunk should not pay for a doomed
    attempt every time -- and a failed attempt is expensive, since it only fails
    once memory is already full."""
    from entropy_matched.engine import Engine, ModelSpec

    eng = Engine.__new__(Engine)
    eng.spec = ModelSpec("k", "r", "f", batch_size=32)
    eng._working_chunk = 48

#     assert eng._chunk_ladder(1000)[0] == 48


def test_chunk_ladder_never_exceeds_the_work_available():
    from entropy_matched.engine import Engine, ModelSpec

    eng = Engine.__new__(Engine)
    eng.spec = ModelSpec("k", "r", "f", batch_size=32)
    eng._working_chunk = None

    assert eng._chunk_ladder(5)[0] == 5

# # Updated

# Enhanced

# Enhanced

# Refined

# Enhanced

# Enhanced

# Updated

# Refined

# Updated

# Enhanced

# Updated

# Updated

# Updated

# Enhanced

# Updated

# Enhanced

# improved
# Enhanced
# 
# Updated

# Enhanced

# Refined

# Enhanced

# Refined

# Refined

# Enhanced

# Enhanced
