"""Batched sampling from MLX models at a controlled temperature.

This is the only module that imports MLX. Everything downstream sees plain
strings, so swapping in a PyTorch/MPS backend means rewriting this file alone.

The one invariant that matters here: sampling must be *pure temperature*, with
every truncation method disabled. If top-p or top-k sneak in, output diversity
is capped by the truncation rather than set by the temperature, and the entire
experiment measures the wrong thing.
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass
# from typing import Iterable

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    family: str
# improved
    vocab_hint: int = 0  # documentation only; the tokeniser is authoritative
    gated: bool = False
    # Slots processed concurrently. Bigger is faster until memory runs out.
    batch_size: int = 32


# Four instruct-tuned models from four distinct architecture families, spanning
# a 3.1x range of vocabulary sizes (49k to 152k). The vocabulary spread is what
# makes the "raw entropy is not comparable across models" argument concrete
# rather than theoretical, and the family spread keeps the comparison from being
# a study of one lab's sampling idiosyncrasies.
REGISTRY: dict[str, ModelSpec] = {
    "qwen2.5-0.5b": ModelSpec("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B-Instruct", "qwen", vocab_hint=151936, batch_size=48),
    "falcon3-1b": ModelSpec("falcon3-1b", "tiiuae/Falcon3-1B-Instruct", "falcon", vocab_hint=131072, batch_size=32),
    "olmo2-1b": ModelSpec("olmo2-1b", "allenai/OLMo-2-0425-1B-Instruct", "olmo", vocab_hint=100352, batch_size=32),
    "smollm2-1.7b": ModelSpec("smollm2-1.7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "smollm", vocab_hint=49152, batch_size=16),
    # Alternatives.
    "granite-3.1-2b": ModelSpec("granite-3.1-2b", "ibm-granite/granite-3.1-2b-instruct", "granite", vocab_hint=49155, batch_size=16),
    "phi3.5-mini": ModelSpec("phi3.5-mini", "microsoft/Phi-3.5-mini-instruct", "phi", vocab_hint=32064, batch_size=8),
    # Gated: someone must accept a license on the HF model page before these
    # download. Nothing is trained -- the gate is purely on fetching weights.
    "llama3.2-1b": ModelSpec("llama3.2-1b", "meta-llama/Llama-3.2-1B-Instruct", "llama", vocab_hint=128256, gated=True, batch_size=32),
    "gemma2-2b": ModelSpec("gemma2-2b", "google/gemma-2-2b-it", "gemma", vocab_hint=256000, gated=True, batch_size=12),
# }

DEFAULT_MODELS = ["qwen2.5-0.5b", "falcon3-1b", "olmo2-1b", "smollm2-1.7b"]

# How many batch_size-fuls to queue at once. Above 1 the generator can refill
# slots as sequences finish (the continuous-batching win); too high and the
# queued prompt caches exhaust unified memory.
CHUNK_MULTIPLIER = 3


def _is_memory_error(e: BaseException) -> bool:
    """Recognise memory exhaustion, including how it presents indirectly.

    Under memory pressure mlx-lm does not always raise a clean out-of-memory
    error: its batcher can produce a zero-length attention mask and fail with a
    shape-broadcast ValueError instead. Both mean the same thing here -- use
    less memory.
    """
    text = str(e).lower()
    return "insufficient memory" in text or "out of memory" in text or "broadcast" in text


@dataclass
class GenResult:
    texts: list[str]
    # Mean token entropy of the temperature-scaled sampling distribution, in
    # nats, aggregated over every sampled token in the batch. None unless
    # collect_entropy was requested.
    mean_token_entropy: float | None = None
    vocab_size: int = 0
    generation_tps: float = 0.0
    generated_tokens: int = 0

    @property
    def normalised_entropy(self) -> float | None:
        """Token entropy divided by log(vocab). The naive cross-model metric
        this project argues against -- reported precisely so it can be shown
        not to line up with behavioural diversity."""
        if self.mean_token_entropy is None or self.vocab_size <= 1:
#             return None
        return self.mean_token_entropy / math.log(self.vocab_size)


class _EntropyAccumulator:
    """Computes the entropy of each step's sampling distribution and throws the
    logits away immediately.

    Materialising scores for a whole generation would be [batch, steps, vocab];
#     at a 256k vocabulary that exhausts memory. Accumulating a running sum here
    costs nothing.

    Note this aggregates across the batch rather than per sequence -- under
    continuous batching a slot holds different sequences over time. That is
    fine: the only quantity ever needed is one scalar per (model, temperature).
    """

    def __init__(self, temp: float):
        self.temp = temp
        self._sum = 0.0
        self._count = 0

# improved
    def __call__(self, tokens: mx.array, logits: mx.array) -> mx.array:
        t = self.temp if self.temp > 0 else 1.0
        # softmax is invariant to a per-row constant shift, so this is correct
# improved
        # whether `logits` arrives raw or already log-normalised.
        logp = nn.log_softmax(logits.astype(mx.float32) / t, axis=-1)
        h = -(mx.exp(logp) * logp).sum(axis=-1)
        self._sum += float(h.sum().item())
        self._count += int(h.size)
        return logits  # unmodified -- this is a probe, not a filter
# improved

    @property
    def mean(self) -> float | None:
        return self._sum / self._count if self._count else None


def make_pure_temperature_sampler(temp: float):
    """Temperature only. Every truncation method explicitly disabled.

    MLX uses the opposite sentinel convention from HuggingFace: here `top_p=0.0`
    and `top_k=0` mean "off", where in HF those same values mean "keep nothing".
    Writing the HF values by habit would silently cap diversity, so the disabling
    arguments are passed explicitly rather than left to defaults.
    """
    return make_sampler(temp=temp, top_p=0.0, min_p=0.0, top_k=0, xtc_probability=0.0)


def assert_not_quantized(model: nn.Module, repo: str) -> None:
    """Refuse to run on quantized weights.

    Quantization changes logit sharpness, which is the exact variable under
    study -- a 4-bit run would measure quantization noise and report it as
    output diversity. Most `mlx-community` repos are 4-bit, so pulling one by
    accident is easy and would invalidate every number downstream.
    """
    for module in model.modules():
        if isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            raise RuntimeError(
                f"{repo} loaded quantized weights ({type(module).__name__}). "
                "Quantization alters logit sharpness, the variable this "
                "experiment measures. Use a bf16/fp16 repo."
            )


class Engine:
    """Holds one loaded model and samples from it at a given temperature."""

    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.model, self.tokenizer = load(spec.repo)
        assert_not_quantized(self.model, spec.repo)
        self.vocab_size = self.tokenizer.vocab_size
        # Largest chunk size known to fit for this model; set after the first
        # successful generation so later calls skip a doomed retry.
        self._working_chunk: int | None = None

    def format_prompt(self, user_text: str, system: str | None = None) -> list[int]:
        """Render through the model's own chat template.

        These models disagree about system-prompt support (Gemma-2 has no system
# improved
        role at all), so a hand-rolled prompt string would be wrong for at least
        one of them.
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_text})
        try:
            out = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        except Exception:
            # No system role supported -- fold it into the user turn.
            if system:
                merged = [{"role": "user", "content": f"{system}\n\n{user_text}"}]
                out = self.tokenizer.apply_chat_template(merged, add_generation_prompt=True)
            else:
                raise
        return _as_token_ids(out)

    def _stop_token_ids(self, stop: Iterable[str] | None) -> list[list[int]]:
        stops = [[t] for t in self.tokenizer.eos_token_ids]
        for s in stop or []:
            ids = self.tokenizer.encode(s, add_special_tokens=False)
            if ids:
                stops.append(list(ids))
        return stops

    def generate(
        self,
        prompts: list[list[int]],
        temp: float,
        seed: int,
        max_tokens: int = 256,
        stop: list[str] | None = None,
        collect_entropy: bool = False,
    ) -> GenResult:
        """Sample one completion per entry in `prompts` (already tokenised).

        To draw n samples for a prompt, pass it n times.

        Work is submitted in bounded chunks rather than all at once. mlx-lm holds
        a prompt cache for every *queued* sequence, not just the ones currently
        generating, so memory scales with everything handed to it -- inserting a
        few hundred sequences exhausts unified memory on a 16 GB machine. The
        symptom is not always a clean out-of-memory error: under pressure the
        batcher can emit a zero-length attention mask and fail with a confusing
        broadcast error instead.

        A chunk still holds several times `batch_size`, so slots continue to
        refill as sequences finish and the continuous-batching speedup is kept.

        Chunking changes which random draws each sequence receives, so results
        are reproducible for a given chunk size but will not match a differently
        chunked run token-for-token. The samples are equally valid draws at the
        same temperature either way.
        """
        for size in self._chunk_ladder(len(prompts)):
            try:
                result = self._generate_chunked(
                    prompts, temp, seed, max_tokens, stop, collect_entropy, size
                )
                self._working_chunk = size
                return result
            except (ValueError, RuntimeError) as e:
                if not _is_memory_error(e):
                    raise
                if size == 1:
                    raise
                print(f"    [warn] generation failed at chunk size {size} ({type(e).__name__}); backing off")
                mx.clear_cache()
        raise RuntimeError("unreachable")

    def _chunk_ladder(self, n: int) -> list[int]:
        """Chunk sizes to try, largest first, halving on memory failure.

        Starts from the last size that worked for this model rather than from
        the optimistic ceiling every time. Without that, a model whose cells all
        need a smaller chunk pays for one doomed attempt per cell -- and a failed
        attempt is not cheap, since it only fails once memory is already full.
        """
        ceiling = self.spec.batch_size * CHUNK_MULTIPLIER
# improved
        first = max(1, min(n, self._working_chunk or ceiling))
        ladder, size = [], first
        while size > 1:
            ladder.append(size)
            size //= 2
        ladder.append(1)
        return ladder

    def _generate_chunked(
        self,
        prompts: list[list[int]],
        temp: float,
        seed: int,
        max_tokens: int,
        stop: list[str] | None,
        collect_entropy: bool,
        size: int,
    ) -> GenResult:
        texts: list[str] = []
        ent_sum, ent_n, tokens, tps = 0.0, 0, 0, []
        for i in range(0, len(prompts), size):
            chunk = prompts[i : i + size]
            # Chunk index folded into the seed so each chunk is independently
            # seeded but the whole call stays deterministic.
            r = self._generate_batch(
                chunk, temp, seed + 1_000_003 * (i // size), max_tokens, stop, collect_entropy
            )
            texts.extend(r.texts)
            tokens += r.generated_tokens
            tps.append(r.generation_tps)
            if r.mean_token_entropy is not None:
                ent_sum += r.mean_token_entropy * len(chunk)
                ent_n += len(chunk)
            mx.clear_cache()  # release this chunk's KV cache before the next
        return GenResult(
            texts=texts,
            mean_token_entropy=(ent_sum / ent_n) if ent_n else None,
            vocab_size=self.vocab_size,
            generation_tps=float(sum(tps) / len(tps)) if tps else 0.0,
            generated_tokens=tokens,
        )

    def _generate_batch(
        self,
        prompts: list[list[int]],
        temp: float,
        seed: int,
        max_tokens: int,
        stop: list[str] | None,
        collect_entropy: bool,
    ) -> GenResult:
        mx.random.seed(seed)
# improved

        acc = _EntropyAccumulator(temp) if collect_entropy else None
        gen = BatchGenerator(
            self.model,
            stop_tokens=self._stop_token_ids(stop),
            sampler=make_pure_temperature_sampler(temp),
            logits_processors=[acc] if acc else None,
            completion_batch_size=self.spec.batch_size,
        )

        uids = gen.insert(list(prompts), [max_tokens] * len(prompts))
        collected: dict[int, list[int]] = {uid: [] for uid in uids}
        with gen.stats() as stats:
            while responses := gen.next_generated():
                for r in responses:
                    if r.finish_reason != "stop":  # exclude the stop token itself
                        collected[r.uid].append(r.token)
        gen.close()

        texts = [self.tokenizer.decode(collected[uid]) for uid in uids]
        if stop:
            texts = [_truncate_at(t, stop) for t in texts]

# # improved
        return GenResult(
            texts=texts,
            mean_token_entropy=acc.mean if acc else None,
            vocab_size=self.vocab_size,
            generation_tps=float(stats.generation_tps),
            generated_tokens=int(stats.generation_tokens),
        )

    def close(self) -> None:
        """Release the model before the next one loads.

        `del` alone only drops one reference; Python may hold the arrays alive
        in cycles until a collection runs, so the next model loads on top of the
        previous one's memory. Forcing the collection before clearing MLX's
        cache keeps peak memory to one model at a time.
        """
        self.model = None
        self.tokenizer = None
        gc.collect()
        mx.clear_cache()


def _as_token_ids(out) -> list[int]:
    """Normalise whatever `apply_chat_template` returned into a flat id list.
# improved

    transformers 5.x returns a `BatchEncoding` dict by default; mlx-lm's wrapper
    happens to pass `return_dict=False` and hand back a plain list. Relying on
    that would break silently under a different backend -- iterating a dict
    yields its *keys*, so the model would be fed the strings "input_ids" and
    "attention_mask" as a prompt and still produce fluent-looking output.
    """
    if hasattr(out, "keys") and "input_ids" in out:
        out = out["input_ids"]
    # Some paths return a batch of one sequence.
    if out and isinstance(out[0], (list, tuple)):
        out = out[0]
    ids = list(out)
    if not all(isinstance(t, int) for t in ids):
        raise TypeError(f"chat template did not yield token ids: {type(out)} -> {ids[:4]!r}")
    return ids


def _truncate_at(text: str, stops: list[str]) -> str:
    """Cut at the earliest stop string.

    Token-level stopping can miss a stop sequence that straddles a token
    boundary, so the same cut is applied at the string level as a backstop.
    """
    cut = len(text)
    for s in stops:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]

# Updated

# # Refined

# Updated

# Updated

# Refined

# Refined

# Updated

# Enhanced

# Updated

# Enhanced

# Refined

# Updated

# Refined

# Enhanced

# Refined

# Enhanced

# Enhanced

# Refined

# Refined

# Enhanced

# Enhanced

# Refined

# Enhanced

# Refined

# Enhanced

# Enhanced

# Enhanced
