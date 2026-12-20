"""Transformer architecture params.

`NNTransformerParams` subclasses `NNParams` — the same lift-via-subclassing
pattern `GraphAttNN` uses for `n_heads`. The base-class fields
(`input_dim`, `output_dim`, `dropout_prob`, `n_heads`, `activation`,
`hidden_dims`) are accepted but the transformer-specific shape is
controlled by the subclass fields below. For an LM the convention is
``input_dim = output_dim = vocab_size``, which the example sets
explicitly so the NNParams contract still type-checks.

Every optional field omits itself from `state()` when at its default —
this is the **broken-three-times** invariant (param_groups,
mixed_precision, scheduler kind). Adding a TRANSFORMER variant without
preserving the invariant would force every existing run.id to shift
the next time someone instantiated the same config they had before.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional

from ..._validation import plain_real, plain_str, require_count, require_finite_real, shown
from ..enum.activations import Activations
from ._pickling import pickle_with_trailing_defaults
from .nn_params import NNParams, _is_probability, _per_layer_from_state

# The attention output gates `NNTransformerParams.attn_gate` accepts.
ATTN_GATES = ("none", "elementwise", "headwise")
# The normalizations `NNTransformerParams.norm` accepts.
NORMS = ("rms", "dyt")


if TYPE_CHECKING:
    from .nn_transformer_params_builder import NNTransformerParamsBuilder


@dataclass(frozen=True, kw_only=True, slots=True)
class NNTransformerParams(NNParams):
    """Architecture of the decoder-only `TransformerNN`: vocabulary size,
    depth, width, attention heads and the maximum sequence length."""

    # Required architectural knobs. There's no meaningful default for
    # "vocabulary size" or "depth", so these are required.
    vocab_size: int
    n_layers: int
    d_model: int
    max_seq_len: int

    # `n_heads` is lifted from NNParams (where it was an Optional[int]
    # used only by GraphAttNN). For TransformerNN it's required; we
    # validate at __post_init__.

    # Defaulted knobs — all of these omit themselves from state() when
    # equal to the default value.
    ffn_mult: int = 4
    rope_base: float = 10000.0
    tie_embeddings: bool = True
    # Separate attention dropout vs. residual dropout — both default to
    # 0.0 (matching modern LLM training where regularization comes from
    # data scale, not dropout). Omitted from state() at default.
    attn_dropout: float = 0.0
    resid_dropout: float = 0.0
    # Attention direction. True: each position attends to itself and earlier
    # positions (a decoder). False: every position attends to every position
    # (a bidirectional encoder, e.g. a masked-diffusion denoiser). New fields
    # are appended after this one: positional pickles restore a missing
    # trailing field with its default (pickle_with_trailing_defaults below).
    causal: bool = True
    # RMSNorm over each head's query and key before RoPE (QK-norm). Omitted
    # from state() when False.
    qk_norm: bool = False
    # Sigmoid gate on the attention output before the output projection:
    # "elementwise" (one gate per channel) or "headwise" (one per head).
    # Omitted from state() when "none".
    attn_gate: Literal["none", "elementwise", "headwise"] = "none"
    # Key/value heads for grouped-query attention: each key/value head serves
    # n_heads // n_kv_heads query heads, and the KV cache holds n_kv_heads
    # heads. None (and a value equal to n_heads, normalized to None) is
    # multi-head attention. Omitted from state() when None.
    n_kv_heads: Optional[int] = None
    # The block and output normalization: "rms" (RMSNorm) or "dyt" (Dynamic
    # Tanh, weight * tanh(alpha * x) + bias). Omitted from state() when "rms".
    norm: Literal["rms", "dyt"] = "rms"
    # Recompute each block's activations during backward instead of keeping
    # them (torch.utils.checkpoint), in training only. Same gradients, less
    # activation memory, about one more block forward per step. Omitted from
    # state() when False.
    activation_checkpointing: bool = False

    def __post_init__(self):
        # Initialize the base-class _dims slot first. We call the
        # parent's __post_init__ explicitly rather than via super()
        # because `slots=True` dataclass subclassing interacts oddly
        # with the cooperative super() chain (the explicit unbound call
        # is what the dataclasses docs recommend for slotted hierarchies).
        NNParams.__post_init__(self)
        # Transformer-specific validation. n_heads must be set and must
        # divide d_model evenly — checked here so an invalid config
        # fails loudly at params-construction time rather than during
        # the forward pass.
        # `n_heads > 0` (and integrality) is enforced by the base class
        # whenever the field is set; the transformer additionally requires it.
        if self.n_heads is None:
            raise ValueError(f"NNTransformerParams requires n_heads > 0, got {self.n_heads!r}")
        # Required positive architectural dimensions, validated as integer
        # counts and normalized to plain `int` (FIX-021). `d_model` must be
        # validated BEFORE the divisibility test below: `d_model=0` passes
        # `0 % n_heads == 0` but then yields `head_dim = d_model // n_heads = 0`
        # (a zero attention-scale divisor and zero-width FFN) downstream — a
        # silent-failure footgun, not a loud one. `n_layers<=0` likewise builds
        # a degenerate embed→norm→head model with no error at all.
        for name in ("vocab_size", "n_layers", "d_model", "max_seq_len", "ffn_mult"):
            object.__setattr__(
                self,
                name,
                require_count(getattr(self, name), name, owner="NNTransformerParams", minimum=0, exclusive_min=True),
            )
        # Probability fields validated alongside the base-class `dropout_prob`
        # (checked by NNParams.__post_init__ above) so all three dropout knobs
        # fail fast at construction rather than at the first training forward
        # (F.dropout / scaled_dot_product_attention reject p>1 only when
        # training=True, far from the config's origin).
        for name in ("attn_dropout", "resid_dropout"):
            value = getattr(self, name)
            if not _is_probability(value):  # a real number in [0, 1], as NNParams.dropout_prob
                raise ValueError(f"NNTransformerParams requires 0.0 <= {name} <= 1.0, got {shown(value, real=True)}")
            object.__setattr__(self, name, plain_real(value))
        if not isinstance(self.tie_embeddings, bool):  # a truthy string would tie while run.yaml recorded it
            raise ValueError(f"NNTransformerParams.tie_embeddings must be a bool, got {self.tie_embeddings!r}")
        if not isinstance(self.causal, bool):  # a truthy string would mask while run.yaml recorded it
            raise ValueError(f"NNTransformerParams.causal must be a bool, got {self.causal!r}")
        if not isinstance(self.qk_norm, bool):
            raise ValueError(f"NNTransformerParams.qk_norm must be a bool, got {self.qk_norm!r}")
        if not isinstance(self.attn_gate, str) or self.attn_gate not in ATTN_GATES:
            raise ValueError(f"NNTransformerParams.attn_gate must be one of {ATTN_GATES}, got {self.attn_gate!r}")
        object.__setattr__(self, "attn_gate", plain_str(self.attn_gate))
        if self.n_kv_heads is not None:
            n_kv_heads = require_count(
                self.n_kv_heads, "n_kv_heads", owner="NNTransformerParams", minimum=0, exclusive_min=True
            )
            if self.n_heads % n_kv_heads != 0:
                raise ValueError(
                    f"NNTransformerParams requires n_kv_heads to divide n_heads, "
                    f"got n_heads={self.n_heads}, n_kv_heads={n_kv_heads}"
                )
            # One spelling for multi-head attention keeps state() and the run id unique.
            object.__setattr__(self, "n_kv_heads", None if n_kv_heads == self.n_heads else n_kv_heads)
        if not isinstance(self.norm, str) or self.norm not in NORMS:
            raise ValueError(f"NNTransformerParams.norm must be one of {NORMS}, got {self.norm!r}")
        object.__setattr__(self, "norm", plain_str(self.norm))
        if not isinstance(self.activation_checkpointing, bool):
            raise ValueError(
                f"NNTransformerParams.activation_checkpointing must be a bool, got {self.activation_checkpointing!r}"
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        # RoPE rotates pairs of head channels, so the head width must be
        # even — `RoPE(dim=head_dim)` would otherwise reject it at net
        # construction, far from the config (FIX-021).
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(
                f"NNTransformerParams requires an even head width (d_model / n_heads) for RoPE, "
                f"got d_model={self.d_model}, n_heads={self.n_heads} (head_dim={head_dim})"
            )
        # RoPE base feeds `1 / base ** (2k/dim)`: zero, negative or non-finite
        # bases produce non-finite tables silently (FIX-020).
        require_finite_real(self.rope_base, "rope_base", owner="NNTransformerParams", minimum=0.0, exclusive_min=True)
        object.__setattr__(self, "rope_base", plain_real(self.rope_base))

    def state(self) -> dict:
        # Start with the base-class state (input_dim/output_dim/etc.)
        # so an LM run is still legible the same way every other run
        # is — pretty-printed yaml carries the dims for grep-friendliness.
        # Explicit unbound call: same reason as __post_init__ above —
        # slots=True dataclass subclassing doesn't play nicely with
        # cooperative super().
        d = NNParams.state(self)
        d.update(
            n_layers=self.n_layers,
            d_model=self.d_model,
            vocab_size=self.vocab_size,
            max_seq_len=self.max_seq_len,
        )
        # `n_heads` is always emitted by NNParams.state() — for the
        # transformer path it's required, so it's never None.

        # Omit-when-default invariants (see module docstring). These
        # exist so a "vanilla" TRANSFORMER config hashes to a stable
        # run.id even as we add more knobs over time.
        if self.ffn_mult != 4:
            d["ffn_mult"] = self.ffn_mult
        if self.rope_base != 10000.0:
            d["rope_base"] = self.rope_base
        if self.tie_embeddings is not True:
            d["tie_embeddings"] = self.tie_embeddings
        if self.attn_dropout != 0.0:
            d["attn_dropout"] = self.attn_dropout
        if self.resid_dropout != 0.0:
            d["resid_dropout"] = self.resid_dropout
        if self.causal is not True:
            d["causal"] = self.causal
        if self.qk_norm is not False:
            d["qk_norm"] = self.qk_norm
        if self.attn_gate != "none":
            d["attn_gate"] = self.attn_gate
        if self.n_kv_heads is not None:
            d["n_kv_heads"] = self.n_kv_heads
        if self.norm != "rms":  # omitted at the default, so existing run ids do not change
            d["norm"] = self.norm
        if self.activation_checkpointing is not False:
            d["activation_checkpointing"] = self.activation_checkpointing
        return d

    @staticmethod
    def from_state(state: dict) -> NNTransformerParams:
        # `hidden_dims` may be stringified (NNParams convention) or
        # absent for LM configs where it isn't meaningful.
        hidden = state.get("hidden_dims")
        if isinstance(hidden, str):
            hidden = ast.literal_eval(hidden)

        # Base-class fields — fall back to the LM convention where the
        # output dimension equals vocab_size so the NNParams.dims
        # invariant is satisfiable.
        vocab_size = state["vocab_size"]
        input_dim = state.get("input_dim", vocab_size)
        output_dim = state.get("output_dim", vocab_size)

        if "activation" in state and state["activation"] is not None:
            activation = Activations(state["activation"])
        elif "activation" in state:
            # Explicit null — the config was built with activation=None.
            activation = None
        else:
            # Key absent entirely — legacy LM configs omitted it.
            activation = Activations.LEAKY_RELU

        # Per-layer overrides (#85) — emitted by NNParams.state() only when
        # they differ from the scalar; absent in legacy LM configs (FEAT-041).
        activations, dropout_probs = _per_layer_from_state(state)

        return NNTransformerParams(
            input_dim=input_dim,
            output_dim=output_dim,
            dropout_prob=state.get("dropout_prob", 0.0),
            hidden_dims=hidden,
            activation=activation,
            activations=activations,
            dropout_probs=dropout_probs,
            n_heads=state.get("n_heads"),
            vocab_size=vocab_size,
            n_layers=state["n_layers"],
            d_model=state["d_model"],
            max_seq_len=state["max_seq_len"],
            ffn_mult=state.get("ffn_mult", 4),
            rope_base=state.get("rope_base", 10000.0),
            tie_embeddings=state.get("tie_embeddings", True),
            attn_dropout=state.get("attn_dropout", 0.0),
            resid_dropout=state.get("resid_dropout", 0.0),
            causal=state.get("causal", True),
            qk_norm=state.get("qk_norm", False),
            attn_gate=state.get("attn_gate", "none"),
            n_kv_heads=state.get("n_kv_heads"),
            norm=state.get("norm", "rms"),
            activation_checkpointing=state.get("activation_checkpointing", False),
        )

    @property
    def kv_heads(self) -> int:
        """Key/value heads per block: `n_kv_heads`, or `n_heads` when None."""
        assert self.n_heads is not None  # validated in __post_init__
        return self.n_heads if self.n_kv_heads is None else self.n_kv_heads

    def __str__(self) -> str:
        return (
            f"[transformer, vocab={self.vocab_size}, layers={self.n_layers}, "
            f"d_model={self.d_model}, heads={self.n_heads}, seq={self.max_seq_len}]"
        )

    @classmethod
    def builder(cls) -> NNTransformerParamsBuilder:
        """Return a fluent LM-path builder. See `NNTransformerParamsBuilder`."""
        from .nn_transformer_params_builder import NNTransformerParamsBuilder

        return NNTransformerParamsBuilder()


# A whole-module pickle written before a trailing field existed restores that
# field's default instead of leaving the slot unset (FEAT-168).
pickle_with_trailing_defaults(NNTransformerParams)


# The consumers that rebuild a TransformerNN from its weights in another form.
_Consumer = Literal["gguf", "hf_llama", "prefix_tuning"]
_EVERY_CONSUMER: frozenset[_Consumer] = frozenset({"gguf", "hf_llama", "prefix_tuning"})

# Which consumers support each NNTransformerParams field away from its default:
# write_gguf / map_tensors ("gguf"), write_hf_llama ("hf_llama") and PrefixTuner
# ("prefix_tuning"). A consumer refuses a net whose state() holds a field it is not
# listed for, and a state() key missing here is refused by every consumer, so a new
# field stays refused until its entry says otherwise. tests/test_transformer_option_support.py
# fails when a field has no entry (FIX-204).
_OPTION_SUPPORT: dict[str, frozenset[_Consumer]] = {
    # NNParams base fields: TransformerNN reads none of them.
    "dropout_prob": _EVERY_CONSUMER,
    "dropout_probs": _EVERY_CONSUMER,
    "activation": _EVERY_CONSUMER,
    "activations": _EVERY_CONSUMER,
    "input_dim": _EVERY_CONSUMER,
    "output_dim": _EVERY_CONSUMER,
    "hidden_dims": _EVERY_CONSUMER,
    # Shapes every consumer reads.
    "n_heads": _EVERY_CONSUMER,
    "vocab_size": _EVERY_CONSUMER,
    "n_layers": _EVERY_CONSUMER,
    "d_model": _EVERY_CONSUMER,
    "max_seq_len": _EVERY_CONSUMER,
    "ffn_mult": _EVERY_CONSUMER,
    "rope_base": _EVERY_CONSUMER,
    "tie_embeddings": _EVERY_CONSUMER,
    # Training only: the weights and the inference forward are unchanged.
    "attn_dropout": _EVERY_CONSUMER,
    "resid_dropout": _EVERY_CONSUMER,
    "activation_checkpointing": _EVERY_CONSUMER,
    # GGUF's head_count_kv and Hugging Face's num_key_value_heads carry it; the
    # prefix-injecting attention forward does not implement it.
    "n_kv_heads": frozenset({"gguf", "hf_llama"}),
    # GGUF and Hugging Face Llama apply RMSNorm; the prefix forward is attention only.
    "norm": frozenset({"prefix_tuning"}),
    # No GGUF key or tensor, no Llama config field, and not the prefix forward's attention.
    "causal": frozenset(),
    "qk_norm": frozenset(),
    "attn_gate": frozenset(),
}


class UnsupportedOptionError(ValueError, TypeError):
    """An ``NNTransformerParams`` option a consumer cannot express.

    GGUF export (``write_gguf`` / ``map_tensors``), Hugging Face Llama export
    (``write_hf_llama``) and ``PrefixTuner`` raise it for a network whose
    params hold an option ``_OPTION_SUPPORT`` does not list for them. The
    message names each such option with its value, as
    ``NNTransformerParams(qk_norm=True)``.

    It is a ``ValueError`` and a ``TypeError``, the two types these consumers
    raised for this condition before FIX-216, so code that catches one of
    them still catches it."""


def _unsupported_options(params: NNTransformerParams, consumer: _Consumer) -> dict[str, object]:
    """The ``params.state()`` entries ``consumer`` cannot express, in state order."""
    return {name: value for name, value in params.state().items() if consumer not in _OPTION_SUPPORT.get(name, ())}
