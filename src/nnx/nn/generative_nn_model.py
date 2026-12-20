"""GenerativeNNModel — NNModel subclass with autoregressive ``generate()``.

Wires a TransformerNN + NNTokenizerParams together so the standard
NNModel.train() machinery still works for next-token-prediction
training, while exposing the LM-specific ``generate(prompt, ...)`` API
on top.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, Union, cast

import torch

from .. import _atomic_io
from .._causal import sees_future_tokens
from .._validation import require_count
from ..generation.logits_chain import LogitsChain
from ..generation.logits_processors import (
    LogitsProcessor,
    RepetitionPenalty,
    TemperatureScaling,
    TopKFilter,
    TopPFilter,
    apply_chain,
)
from ..generation.pipeline import OrderedLogitsPipeline
from ..generation.sample_batch import SampleBatch
from ..generation.sampling import sample_next_token, sample_next_tokens
from ..models import ModelSpec
from ..utils import _capture_training_modes, _restore_training_modes
from .net.transformer_layers import StaticKVCache
from .net.transformer_nn import TransformerNN, _uses_stock_attention
from .nn_model import _HUB_TOKENIZER_FILENAME, NNModel
from .params.nn_model_params import NNModelParams
from .params.nn_params import NNParams
from .params.nn_tokenizer_params import NNTokenizerParams

_NEEDS_CAUSAL_NET = (
    "GenerativeNNModel decodes left to right and needs a causal TransformerNN; "
    "NNTransformerParams(causal=False) builds a bidirectional one. Wrap it in NNModel instead."
)


class GenerativeNNModel(NNModel):
    """Language model with an autoregressive ``generate()`` method.

    It hosts a built-in ``Nets.TRANSFORMER`` or a registered net (``NNModelParams(net=ModelSpec(...))``)
    whose module has ``forward_with_cache(tokens, past_kvs=None)`` and an integer ``max_seq_len``.

    ``tokenizer`` is held as a regular instance attribute (not a
    constructor-arg of NNModel) so existing NNModel callers don't
    have to know about it. It's required for ``generate()`` but
    optional at construction — train-time you can build the model
    first and attach the tokenizer later.
    """

    def __init__(
        self,
        net_params: Optional[NNParams] = None,
        params: Optional[NNModelParams] = None,
        tokenizer: Optional[NNTokenizerParams] = None,
    ):
        if params is not None and not params.builtin and not isinstance(params.net, ModelSpec):
            # A runtime module (NNModel(module=...)) cannot be rebuilt from a
            # descriptor, and this constructor takes no module=.
            raise TypeError(
                f"GenerativeNNModel hosts a built-in Nets.TRANSFORMER or a registered ModelSpec net, got {params.net}"
            )
        if getattr(net_params, "causal", True) is False:  # before the net is built: nothing is drawn or allocated
            raise ValueError(_NEEDS_CAUSAL_NET)
        super().__init__(net_params=net_params, params=params)
        if not self.params.builtin:
            # A registered net has net_params=None: read the built net's own params (FIX-200).
            if sees_future_tokens(self):
                raise ValueError(_NEEDS_CAUSAL_NET)
            _require_generative_net(self.net, owner=f"GenerativeNNModel({self.params.net})")
        self.tokenizer = tokenizer

    def _hub_reconstruction_config(self, save_directory) -> dict[str, Any]:
        if self.tokenizer is None:
            return {}
        filename = _HUB_TOKENIZER_FILENAME
        # Written by the atomic writer, not tokenizers' save(): save() writes through a symlink at
        # tokenizer.json, which could land outside the artifact directory. to_str(pretty=True) is the
        # exact text save() writes.
        _atomic_io.atomic_write_text(
            str(Path(save_directory) / filename),
            self.tokenizer.tokenizer.to_str(pretty=True),  # type: ignore[union-attr]
            plain_mode=True,  # the mode a plain write gives
            full_flush=True,
        )
        return {"tokenizer": {"filename": filename}}

    @classmethod
    def _hub_reconstruction_kwargs(cls, config: Mapping[str, Any], config_directory) -> dict[str, Any]:
        tokenizer_config = config.get("tokenizer")
        if not isinstance(tokenizer_config, Mapping) or not isinstance(tokenizer_config.get("filename"), str):
            return {}
        filename = cast(str, tokenizer_config["filename"])
        # The config comes with a downloaded artifact: a plain file name only,
        # so it cannot point outside the artifact's directory.
        if not filename or filename in (".", "..") or Path(filename).name != filename or "\\" in filename:
            raise ValueError(f"the artifact's tokenizer filename must be a plain file name, got {filename!r}")
        return {"tokenizer": NNTokenizerParams.from_state({"path": str(Path(config_directory) / filename)})}

    def to_hf_llama(self, directory: str | os.PathLike, *, dtype: str = "float32") -> str:
        """Write this model as a Hugging Face ``LlamaForCausalLM`` directory (see :func:`nnx.interop.write_hf_llama`)."""
        if self.tokenizer is None:
            raise ValueError(
                "GenerativeNNModel.to_hf_llama requires a tokenizer. "
                "Construct with `GenerativeNNModel(..., tokenizer=NNTokenizerParams.of(tk, path))`."
            )
        from ..interop.hf_llama import write_hf_llama

        return write_hf_llama(cast(Any, self.net), self.tokenizer, directory, dtype=dtype)

    # ---------- generate ----------

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        stop: Optional[list[str]] = None,
        seed: Optional[int] = None,
        use_cache: bool = True,
        logits_chain: Optional[LogitsChain] = None,
        on_token: Optional[Callable[[int], None]] = None,
        logits_pipeline: Optional[OrderedLogitsPipeline] = None,
    ) -> str:
        """Autoregressive decode from ``prompt``.

        Args:
            prompt: input text. Encoded via ``self.tokenizer``.
            max_new_tokens: hard cap on new tokens emitted. Generation
                also stops when a ``stop`` string is decoded. It does not
                stop on an end-of-sequence token, and a prompt longer than
                the context window (max_seq_len) slides the window rather
                than stopping.
            temperature: 0 means greedy (argmax). Higher values produce
                more diverse output. Routes through TemperatureScaling.
            top_k: keep only the top-k logits. None disables.
            top_p: nucleus (top-p) cutoff. None disables.
            repetition_penalty: divide previously-seen tokens' positive
                logits by this. 1.0 is no-op (default).
            stop: list of stop strings (a tuple or a one-shot iterable,
                a generator say, is read once; a bare string is
                refused) — generation halts once any of them appears
                in the decoded CONTINUATION (the prompt
                itself is not searched, so a prompt containing a stop
                string doesn't halt generation immediately; a stop
                string straddling the prompt/continuation boundary is
                likewise not detected — matching the generated-text-only
                convention HF uses). The continuation is decoded without
                special tokens, so a special token such as ``"<eos>"``
                never matches a stop string.
            seed: when set, sampling is reproducible — two calls with
                the same seed + prompt + model produce identical output.
            use_cache: when True (default), uses an incremental KV
                cache — each new token only re-runs attention on the
                last position, not the whole prefix. When False, falls
                back to the full-recompute path (kept for regression
                testing). Both paths produce the same tokens for greedy
                decoding (sampling paths agree given the same seed).
            logits_chain: optional pre-built ``LogitsChain`` (see
                ``nnx.LogitsChain.builder()``). When provided, the
                inline chain construction from ``temperature`` /
                ``top_k`` / ``top_p`` / ``repetition_penalty`` kwargs
                is skipped — the supplied chain is used as-is.
                Power-user path for custom logit processors (e.g.,
                logit-bias for forbidden tokens). When ``None`` (the
                default), behavior is unchanged.
            logits_pipeline: optional :class:`~nnx.generation.OrderedLogitsPipeline`:
                its stages run exactly in declared order,
                compiled once per call into fresh processors; like
                ``logits_chain`` it replaces the inline kwargs. Passing
                both ``logits_chain`` and ``logits_pipeline`` raises
                ``ValueError`` before the model is touched.
            on_token: optional callback invoked with each newly
                generated token id immediately after it is appended.
                Lets callers stream partial output or drive progress
                reporting without re-running decode over the public forward /
                apply_chain / sample_next_token primitives. ``None``
                (default) is a no-op so existing callers are
                unaffected. Fires only for newly generated tokens
                (not prompt tokens) and on both the cached and
                no-cache decode paths. Fires before any ``stop``
                string check so the callback observes every emitted
                token including the one that triggers a stop.

        Returns:
            The full decoded string (prompt + generated continuation).

        Non-destructive: ``self.net.training`` is snapshotted before
        switching to ``eval()`` and restored on exit (including the
        exception path via ``try/finally``). Matches the convention
        used by ``NNModel.predict`` / ``NNModel.evaluate``,
        ``nnx.diffusion.sample``, ``nnx.embeddings.embed_texts``,
        ``nnx.viz.activation_map``, and ``nnx.lr_finder``.
        """
        # A count: a negative value returned the prompt silently, a float failed late in range().
        max_new_tokens = require_count(max_new_tokens, "max_new_tokens", owner="GenerativeNNModel.generate", minimum=0)
        if seed is not None:  # a float or bool seed was truncated / accepted silently
            seed = require_count(seed, "seed", owner="GenerativeNNModel.generate", minimum=0, maximum=2**64 - 1)
        stops: tuple[str, ...] = ()
        if stop is not None:
            # A bare string would be read character by character; an empty
            # stop string matches at once. Any other iterable is read once
            # (#559): the check consumed a generator, map() or iter(), so the
            # decode loops never matched it. Only the copy is used below.
            one_name = isinstance(stop, (str, bytes))
            stops = () if one_name else tuple(stop)
            if one_name or not all(isinstance(s, str) and s for s in stops):
                # An iterator by the items it read; anything else as given.
                shown = list(stops) if isinstance(stop, Iterator) else stop
                raise ValueError(f"GenerativeNNModel.generate stop must be a list of non-empty strings, got {shown!r}")
        _check_decoding_config(logits_chain, logits_pipeline)
        if self.tokenizer is None:
            raise ValueError(
                "GenerativeNNModel.generate requires a tokenizer. "
                "Construct with `GenerativeNNModel(..., tokenizer=NNTokenizerParams.of(tk, path))`."
            )
        prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            # Use a single space as a non-empty seed when the prompt
            # encodes to nothing (e.g., an empty string with no BOS).
            prompt_ids = self.tokenizer.encode(" ") or [0]

        should_stop: Optional[Callable[[list[int]], bool]] = None
        if stops:
            tokenizer = self.tokenizer
            n_prompt = len(prompt_ids)

            def stop_string_seen(generated: list[int]) -> bool:
                # Continuation-scoped: a stop string already in the prompt must
                # not halt generation after one token. Only decodes when stops
                # are configured, keeping the hot loop cheap otherwise.
                continuation = tokenizer.decode(generated[n_prompt:])
                return any(s in continuation for s in stops)

            should_stop = stop_string_seen

        generated = self._decode(
            list(prompt_ids),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            use_cache=use_cache,
            logits_chain=logits_chain,
            logits_pipeline=logits_pipeline,
            on_token=on_token,
            should_stop=should_stop,
        )
        return self.tokenizer.decode(generated)

    def generate_ids(
        self,
        prompt_ids: Union[Sequence[int], torch.Tensor],
        *,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        stop_token_ids: Optional[Sequence[int]] = None,
        seed: Optional[int] = None,
        use_cache: bool = True,
        logits_chain: Optional[LogitsChain] = None,
        logits_pipeline: Optional[OrderedLogitsPipeline] = None,
        on_token: Optional[Callable[[int], None]] = None,
    ) -> list[int]:
        """Autoregressive decode from token ids; returns the generated ids only.

        The decoding loop, the processor chain, seeding, the KV cache and the
        sliding window are those of :meth:`generate`, so the same seed and
        prompt ids give the same tokens ``generate`` emits (its ``on_token``
        ids). No tokenizer is needed.

        Args:
            prompt_ids: one prompt: a non-empty sequence of token ids or a 1-D
                integer tensor.
            stop_token_ids: generation stops right after any of these ids is
                emitted; the stop id is the last returned id. ``None`` (default)
                stops only at ``max_new_tokens``.
            max_new_tokens, temperature, top_k, top_p, repetition_penalty,
                seed, use_cache, logits_chain, logits_pipeline, on_token: as
                for :meth:`generate`.

        Returns:
            The generated token ids, without the prompt.
        """
        owner = "GenerativeNNModel.generate_ids"
        max_new_tokens = require_count(max_new_tokens, "max_new_tokens", owner=owner, minimum=0)
        if seed is not None:
            seed = require_count(seed, "seed", owner=owner, minimum=0, maximum=2**64 - 1)
        stops = _stop_token_ids(stop_token_ids, owner=owner)
        _check_decoding_config(logits_chain, logits_pipeline)
        ids = _prompt_token_ids(prompt_ids, owner=owner, vocab_size=getattr(self.net_params, "vocab_size", None))
        should_stop: Optional[Callable[[list[int]], bool]] = None
        if stops:

            def stop_id_emitted(generated: list[int]) -> bool:
                return generated[-1] in stops

            should_stop = stop_id_emitted

        generated = self._decode(
            ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            use_cache=use_cache,
            logits_chain=logits_chain,
            logits_pipeline=logits_pipeline,
            on_token=on_token,
            should_stop=should_stop,
        )
        return generated[len(ids) :]

    def sample(
        self,
        prompts_ids: Union[Sequence[Sequence[int]], torch.Tensor],
        *,
        num_generations: int = 1,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        seed: Optional[int] = None,
        pad_token_id: int = 0,
    ) -> SampleBatch:
        """Sample ``num_generations`` completions per prompt in one batch.

        Every row decodes in the same forward pass. Prompts of different
        lengths are left-padded; the net's ``forward_with_cache`` then
        receives ``attention_mask=`` (a ``(rows, cached + new)`` bool tensor,
        True at real tokens). Rows are ``repeat_interleave``-grouped (all
        completions of prompt 0, then of prompt 1, ...). A row stops after
        it emits a stop id; decoding ends when every row stopped or after
        ``max_new_tokens`` steps. The window never slides: the longest
        prompt plus ``max_new_tokens`` must fit the context window.

        The processors are those ``generate`` builds from the same
        arguments (top-k, top-p, then temperature; ``temperature=0`` is
        greedy), and one seeded ``torch.Generator`` on the model's device
        draws every row. With one prompt and ``num_generations=1`` the
        completion equals ``generate_ids(prompt, ..., seed=seed)``.

        Args:
            prompts_ids: the prompts' token ids: a sequence of prompts (each a
                sequence of ints or a 1-D integer tensor) or a 2-D integer
                tensor with one prompt per row.
            num_generations: completions per prompt (``>= 1``).
            max_new_tokens: decoding steps at most (``>= 1``).
            temperature, top_k, top_p: as for :meth:`generate`.
            stop_token_ids: ids that end a row (the stop id is kept).
            seed: seeds the generator; ``None`` uses torch's default RNG.
            pad_token_id: the id written at padded prompt positions and after
                a row's stop. The masks, not this value, mark real tokens.

        Returns:
            A :class:`~nnx.generation.SampleBatch` on the model's device.

        Runs under ``torch.no_grad()`` with the net in eval mode, restoring
        its training modes afterwards, as :meth:`generate` does.
        """
        owner = "GenerativeNNModel.sample"
        num_generations = require_count(num_generations, "num_generations", owner=owner, minimum=1)
        max_new_tokens = require_count(max_new_tokens, "max_new_tokens", owner=owner, minimum=1)
        if seed is not None:
            seed = require_count(seed, "seed", owner=owner, minimum=0, maximum=2**64 - 1)
        vocab_size = getattr(self.net_params, "vocab_size", None)
        pad_token_id = require_count(
            pad_token_id, "pad_token_id", owner=owner, minimum=0, maximum=None if vocab_size is None else vocab_size - 1
        )
        stops = _stop_token_ids(stop_token_ids, owner=owner)
        prompts = _prompt_batch(prompts_ids, owner=owner, vocab_size=vocab_size)
        window = self._context_window()
        longest = max(len(prompt) for prompt in prompts)
        if longest + max_new_tokens > window:
            raise ValueError(
                f"{owner} needs the longest prompt ({longest} tokens) plus max_new_tokens ({max_new_tokens}) "
                f"to fit the context window of {window} tokens; sample does not slide the window"
            )
        if not callable(getattr(self.net, "forward_with_cache", None)):
            raise ValueError(f"{owner} needs a net with forward_with_cache; {type(self.net).__name__} has none")
        forward_with_cache = cast(Any, self.net).forward_with_cache
        ragged = len({len(prompt) for prompt in prompts}) > 1
        if ragged and "attention_mask" not in inspect.signature(forward_with_cache).parameters:
            raise ValueError(
                f"{owner}: prompts of different lengths need padding, and {type(self.net).__name__}.forward_with_cache "
                "takes no attention_mask; pass prompts of one length"
            )
        processors: list[LogitsProcessor] = []
        if top_k is not None:
            processors.append(TopKFilter(top_k=top_k))
        if top_p is not None:
            processors.append(TopPFilter(top_p=top_p))
        temperature_stage = TemperatureScaling(temperature=temperature)
        processors.append(temperature_stage)
        scale = temperature_stage.temperature if temperature_stage.temperature > 0 else 1.0

        device = self.device
        prompt_ids = torch.full((len(prompts), longest), pad_token_id, dtype=torch.long)
        prompt_mask = torch.zeros((len(prompts), longest), dtype=torch.bool)
        for index, prompt in enumerate(prompts):
            prompt_ids[index, longest - len(prompt) :] = torch.tensor(prompt, dtype=torch.long)
            prompt_mask[index, longest - len(prompt) :] = True
        prompt_ids = prompt_ids.repeat_interleave(num_generations, dim=0).to(device)
        prompt_mask = prompt_mask.repeat_interleave(num_generations, dim=0).to(device)
        group_index = torch.arange(len(prompts), device=device).repeat_interleave(num_generations)
        rows = prompt_ids.size(0)
        stop_ids = torch.tensor(sorted(stops), dtype=torch.long, device=device)
        gen = None
        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed))

        finished = torch.zeros(rows, dtype=torch.bool, device=device)
        step_ids: list[torch.Tensor] = []
        step_masks: list[torch.Tensor] = []
        step_logprobs: list[torch.Tensor] = []
        attention = prompt_mask if ragged else None
        training_modes = _capture_training_modes(self.net)
        self.net.eval()
        try:
            with torch.no_grad():
                padding = {} if attention is None else {"attention_mask": attention}
                static = self._static_kv_cache(longest + max_new_tokens)
                logits, cache = forward_with_cache(prompt_ids, past_kvs=static, **padding)
                for step in range(max_new_tokens):
                    raw = logits[:, -1, :]
                    chosen = sample_next_tokens(
                        apply_chain(raw, token_history=[], processors=processors), generator=gen
                    )
                    live = ~finished
                    logprob = (
                        torch.log_softmax(raw.float() / scale, dim=-1).gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
                    )
                    step_ids.append(torch.where(live, chosen, torch.full_like(chosen, pad_token_id)))
                    step_masks.append(live)
                    step_logprobs.append(torch.where(live, logprob, torch.zeros_like(logprob)))
                    if stops:
                        finished = finished | (live & torch.isin(chosen, stop_ids))
                    if step == max_new_tokens - 1 or (stops and bool(finished.all())):
                        break
                    if attention is not None:
                        attention = torch.cat([attention, torch.ones(rows, 1, dtype=torch.bool, device=device)], dim=1)
                        padding = {"attention_mask": attention}
                    logits, cache = forward_with_cache(step_ids[-1].unsqueeze(-1), past_kvs=cache, **padding)
        finally:
            _restore_training_modes(training_modes)
        return SampleBatch(
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            completion_ids=torch.stack(step_ids, dim=1),
            completion_mask=torch.stack(step_masks, dim=1),
            logprobs=torch.stack(step_logprobs, dim=1),
            group_index=group_index,
            finished=finished,
        )

    # ---------- generate helpers ----------

    def _static_kv_cache(self, capacity: int) -> Optional[StaticKVCache]:
        """A :class:`StaticKVCache` of ``capacity`` positions when the net is
        a TransformerNN with its own ``forward_with_cache`` and attention
        forward; ``None`` (the tuple cache) for any other net."""
        if (
            isinstance(self.net, TransformerNN)
            and type(self.net).forward_with_cache is TransformerNN.forward_with_cache
            and _uses_stock_attention(self.net)
        ):
            return StaticKVCache(capacity)
        return None

    def _context_window(self) -> int:
        """The most tokens the net attends to: ``net_params.max_seq_len`` for a
        built-in net, the net's ``max_seq_len`` for a registered one, and the
        net's ``effective_max_seq_len`` instead when it has one (PromptTuner's
        soft prompt takes window slots)."""
        if self.params.builtin:
            window = getattr(self.net_params, "max_seq_len", None)
            if window is None:
                raise ValueError("net_params must expose `max_seq_len` (got a non-Transformer net?)")
        else:
            window = getattr(self.net, "max_seq_len", None)
            if window is None:
                raise ValueError(
                    f"GenerativeNNModel needs the net's context window: {type(self.net).__name__} has no max_seq_len"
                )
        return getattr(self.net, "effective_max_seq_len", window)

    def _decode(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: Optional[int],
        top_p: Optional[float],
        repetition_penalty: float,
        seed: Optional[int],
        use_cache: bool,
        logits_chain: Optional[LogitsChain],
        logits_pipeline: Optional[OrderedLogitsPipeline],
        on_token: Optional[Callable[[int], None]],
        should_stop: Optional[Callable[[list[int]], bool]],
    ) -> list[int]:
        """The decoding loop shared by :meth:`generate` and :meth:`generate_ids`: returns ``prompt_ids`` followed by the generated ids."""
        # The constructor checked the net it built; one assigned to self.net since then (a PromptTuner, say)
        # is checked here, because the uncached loop never reaches forward_with_cache's own refusal (FIX-218).
        if sees_future_tokens(self):
            raise ValueError(_NEEDS_CAUSAL_NET)
        max_seq_len = self._context_window()
        # Build the processor chain. Two paths:
        # (a) If the caller supplied a pre-built ``logits_chain``, use
        #     its processors as-is — they've already been ordered.
        # (b) Otherwise build the standard chain from kwargs in NNx's
        #     canonical order: repetition penalty first (raw logits),
        #     then top-k / top-p (filtering), then temperature
        #     (scaling — deliberately last: temperature=0's ±inf greedy
        #     markers must not be re-filtered). Temperature is always applied;
        #     temperature=0 is the greedy short-circuit (still routed
        #     through TemperatureScaling so the sampler path is
        #     uniform).
        processors: list[LogitsProcessor]
        if logits_pipeline is not None:
            # Declared order, compiled once for this call (FEAT-037).
            processors = logits_pipeline.processors()
        elif logits_chain is not None:
            processors = list(logits_chain.processors)
        else:
            processors = []
            if repetition_penalty != 1.0:
                processors.append(RepetitionPenalty(penalty=repetition_penalty))
            if top_k is not None:
                processors.append(TopKFilter(top_k=top_k))
            if top_p is not None:
                processors.append(TopPFilter(top_p=top_p))
            processors.append(TemperatureScaling(temperature=temperature))

        # Optional seeded torch.Generator for reproducible sampling.
        # We pin it to the model's device so multinomial doesn't fall
        # back to CPU silently on a CUDA model.
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))

        # The KV-cache path needs ``forward_with_cache`` on the net.
        # Plain LSTM/MLP nets (or older Transformer forks) don't have
        # it — fall back transparently rather than crashing.
        if use_cache and not hasattr(self.net, "forward_with_cache"):
            use_cache = False
        generated: list[int] = list(prompt_ids)
        training_modes = _capture_training_modes(self.net)
        self.net.eval()
        try:
            with torch.no_grad():
                loop = self._generate_with_cache if use_cache else self._generate_no_cache
                loop(
                    generated=generated,
                    max_new_tokens=max_new_tokens,
                    max_seq_len=max_seq_len,
                    processors=processors,
                    gen=gen,
                    should_stop=should_stop,
                    on_token=on_token,
                )
        finally:
            _restore_training_modes(training_modes)
        return generated

    def _generate_no_cache(
        self,
        *,
        generated: list[int],
        max_new_tokens: int,
        max_seq_len: int,
        processors: list[LogitsProcessor],
        gen: Optional[torch.Generator],
        should_stop: Optional[Callable[[list[int]], bool]],
        on_token: Optional[Callable[[int], None]],
    ) -> None:
        """Full-recompute path: every step re-runs the model on the
        last ``max_seq_len`` tokens. O(T^2) attention cost; kept for
        regression-testing parity against the cached path."""
        for _ in range(max_new_tokens):
            # Truncate context to max_seq_len from the right so the
            # most recent tokens stay in the window. Sliding window —
            # the simple production-ready approach.
            context_ids = generated[-max_seq_len:]
            ctx = torch.tensor([context_ids], dtype=torch.long, device=self.device)
            logits = self.net(ctx)  # (1, T, vocab)
            next_logits = logits[:, -1, :]  # (1, vocab) — last token's logits
            adjusted = apply_chain(next_logits, token_history=generated, processors=processors)
            next_id = sample_next_token(adjusted, generator=gen)
            generated.append(next_id)
            if on_token is not None:
                on_token(next_id)

            if should_stop is not None and should_stop(generated):
                break

    def _generate_with_cache(
        self,
        *,
        generated: list[int],
        max_new_tokens: int,
        max_seq_len: int,
        processors: list[LogitsProcessor],
        gen: Optional[torch.Generator],
        should_stop: Optional[Callable[[list[int]], bool]],
        on_token: Optional[Callable[[int], None]],
    ) -> None:
        """KV-cache path. Runs one prefill pass on the
        truncated prompt, then per new token re-runs only the last
        position's attention against the cached prefix. O(T) per
        step instead of O(T^2).

        Sliding-window safety: once appending another token would
        overflow ``max_seq_len``, the cache is rebuilt from the current
        window. Cached k/v are RoPE-stamped at the absolute position
        they were written at, so merely dropping the oldest entry would
        pin every later token's offset at ``max_seq_len - 1`` and
        corrupt the relative position geometry (logits drift vs the
        no-cache path). Rebuilding re-rotates the window to positions
        ``0..max_seq_len-1`` — exactly what the no-cache path computes,
        so greedy/seeded parity holds across overflow. Post-overflow
        steps therefore cost one full window forward, same as the
        no-cache path; the O(T) win applies within the window.

        The cache is opaque: the loop only passes back what ``forward_with_cache`` returned, and counts
        the cached tokens itself.
        """
        if max_new_tokens <= 0:
            # Hard cap honored on this path too: the prefill below
            # always samples one token, which would emit 1 instead of 0.
            return

        # ----- Prefill pass on the prompt (sliding window). -----
        context_ids = generated[-max_seq_len:]
        ctx = torch.tensor([context_ids], dtype=torch.long, device=self.device)
        cached_net = cast(Any, self.net)
        static = self._static_kv_cache(min(max_seq_len, len(context_ids) + max_new_tokens))
        logits, past_kvs = cached_net.forward_with_cache(ctx, past_kvs=static)
        cached_len = ctx.size(1)
        next_logits = logits[:, -1, :]
        adjusted = apply_chain(next_logits, token_history=generated, processors=processors)
        next_id = sample_next_token(adjusted, generator=gen)
        generated.append(next_id)
        if on_token is not None:
            on_token(next_id)
        if should_stop is not None and should_stop(generated):
            return

        # ----- Incremental decode loop. -----
        for _ in range(max_new_tokens - 1):
            if cached_len + 1 > max_seq_len:
                # Window full: rebuild the cache from the current
                # window (see the docstring — dropping the oldest k/v
                # would corrupt RoPE relative positions). The window
                # includes generated[-1], so this forward both refills
                # the cache and yields the next token's logits.
                ctx = torch.tensor([generated[-max_seq_len:]], dtype=torch.long, device=self.device)
                if static is not None:
                    static.reset()
                logits, past_kvs = cached_net.forward_with_cache(ctx, past_kvs=static)
                cached_len = ctx.size(1)
            else:
                ctx = torch.tensor([[generated[-1]]], dtype=torch.long, device=self.device)
                logits, past_kvs = cached_net.forward_with_cache(ctx, past_kvs=past_kvs)
                cached_len += 1
            next_logits = logits[:, -1, :]
            adjusted = apply_chain(next_logits, token_history=generated, processors=processors)
            next_id = sample_next_token(adjusted, generator=gen)
            generated.append(next_id)
            if on_token is not None:
                on_token(next_id)

            if should_stop is not None and should_stop(generated):
                break


def _check_decoding_config(
    logits_chain: Optional[LogitsChain], logits_pipeline: Optional[OrderedLogitsPipeline]
) -> None:
    """The ``logits_chain`` / ``logits_pipeline`` refusals shared by ``generate`` and ``generate_ids``."""
    if logits_chain is not None and logits_pipeline is not None:
        raise ValueError(
            "pass either logits_chain (a LogitsChain) or logits_pipeline (an OrderedLogitsPipeline), not both"
        )
    if isinstance(logits_chain, OrderedLogitsPipeline):
        raise TypeError("logits_chain got an OrderedLogitsPipeline: pass it as logits_pipeline=")
    if logits_pipeline is not None and not isinstance(logits_pipeline, OrderedLogitsPipeline):
        raise TypeError(f"logits_pipeline must be an OrderedLogitsPipeline, got {type(logits_pipeline).__name__}")


def _prompt_token_ids(value: object, *, owner: str, vocab_size: Optional[int], name: str = "prompt_ids") -> list[int]:
    """One prompt as a list of token ids: a non-empty sequence of ints or a
    1-D integer tensor, every id >= 0 (and < ``vocab_size`` when known)."""
    if isinstance(value, torch.Tensor):
        if value.dim() != 1 or value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
            raise ValueError(
                f"{owner} takes one prompt: a 1-D integer tensor, got a {value.dim()}-D {value.dtype} tensor"
            )
        ids = [int(v) for v in value.tolist()]
    elif isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise ValueError(f"{owner} takes one prompt as a sequence of token ids, got {value!r}")
    else:
        ids = [require_count(v, f"{name}[{i}]", owner=owner, minimum=0) for i, v in enumerate(value)]
    if not ids:
        raise ValueError(f"{owner} needs at least one prompt token id")
    for i, token in enumerate(ids):
        if token < 0 or (vocab_size is not None and token >= vocab_size):
            limit = f" and < vocab_size={vocab_size}" if vocab_size is not None else ""
            raise ValueError(f"{owner} requires {name}[{i}] >= 0{limit}, got {token}")
    return ids


def _prompt_batch(value: object, *, owner: str, vocab_size: Optional[int]) -> list[list[int]]:
    """Prompts as lists of token ids: a 2-D integer tensor (one row per
    prompt) or a non-empty sequence of prompts, each as
    :func:`_prompt_token_ids` reads it."""
    if isinstance(value, torch.Tensor):
        if value.dim() != 2:
            raise ValueError(
                f"{owner} prompts_ids must be a sequence of prompts or a 2-D integer tensor, "
                f"got a {value.dim()}-D tensor"
            )
        value = list(value)
    elif isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise ValueError(f"{owner} prompts_ids must be a sequence of prompts, got {value!r}")
    prompts = [
        _prompt_token_ids(row, owner=owner, vocab_size=vocab_size, name=f"prompts_ids[{i}]")
        for i, row in enumerate(cast(Iterable[Any], value))
    ]
    if not prompts:
        raise ValueError(f"{owner} needs at least one prompt")
    return prompts


def _stop_token_ids(value: object, *, owner: str) -> frozenset[int]:
    """``stop_token_ids`` as a set of ids >= 0; ``None`` is no stop id. The
    iterable is read once."""
    if value is None:
        return frozenset()
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise ValueError(f"{owner} stop_token_ids must be a list of token ids, got {value!r}")
    return frozenset(
        require_count(v, f"stop_token_ids[{i}]", owner=owner, minimum=0) for i, v in enumerate(tuple(value))
    )


def _require_generative_net(net: torch.nn.Module, *, owner: str) -> None:
    """Refuse a registered net that the decoding loop cannot drive: it needs
    ``forward_with_cache(tokens, past_kvs=None)`` and an integer
    ``max_seq_len`` (or ``effective_max_seq_len``) of at least 1."""
    name = type(net).__name__
    method = getattr(net, "forward_with_cache", None)
    if not callable(method):
        raise TypeError(f"{owner}: {name} has no forward_with_cache(tokens, past_kvs=None) method")
    parameters = inspect.signature(method).parameters.values()
    if not any(p.name == "past_kvs" or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
        raise TypeError(f"{owner}: {name}.forward_with_cache must accept a past_kvs= keyword argument")
    window = getattr(net, "effective_max_seq_len", getattr(net, "max_seq_len", None))
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise TypeError(f"{owner}: {name} needs an integer max_seq_len >= 1, got {window!r}")
