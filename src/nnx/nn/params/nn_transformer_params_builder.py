"""Builder for NNTransformerParams — LM-path config.

Fluent setters present the TransformerNN-shaped knobs without
exposing the dead parent-NNParams fields (`hidden_dims`, `activation`,
`dropout_prob`) the dataclass inherits but the transformer path
doesn't use. `.layers(n, heads, d_model)` enforces
`d_model % heads == 0` at call-time so the user finds out at the
chain step that introduced the mismatch, not at .build() much later.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal, Optional

from ..._builders import copy_containers, params_init_values
from ..._validation import require_count
from .nn_transformer_params import NNTransformerParams


class NNTransformerParamsBuilder:
    """Builder for `NNTransformerParams`.

    Reach via `NNTransformerParams.builder()`. The setters can be
    chained in any order; `.build()` collects them, fills in the
    LM-path defaults for the dead parent-NNParams fields, and
    constructs the dataclass.

    `copy()` branches a (possibly partial) builder and `from_params()`
    rebuilds one from an existing `NNTransformerParams` — including the
    inherited `NNParams` fields (`hidden_dims`, `activation(s)`,
    `dropout_prob(s)`, custom `input_dim` / `output_dim`) no setter
    exposes.
    """

    # Every `NNTransformerParams` init field `from_params` can carry
    # (the derived `_dims` is rebuilt by the dataclass, never carried).
    _PARAMS_FIELDS: ClassVar[tuple[str, ...]] = (
        "dropout_prob",
        "n_heads",
        "activation",
        "activations",
        "dropout_probs",
        "input_dim",
        "output_dim",
        "hidden_dims",
        "vocab_size",
        "n_layers",
        "d_model",
        "max_seq_len",
        "ffn_mult",
        "rope_base",
        "tie_embeddings",
        "attn_dropout",
        "resid_dropout",
        "causal",
        "qk_norm",
        "attn_gate",
        "norm",
        "activation_checkpointing",
        "n_kv_heads",
    )
    # Configuration containers a branch owns (carried by `from_params`).
    _CONTAINER_FIELDS: ClassVar[tuple[str, ...]] = ("hidden_dims", "activations", "dropout_probs")

    def __init__(self) -> None:
        self._fields: dict[str, Any] = {}

    def copy(self) -> NNTransformerParamsBuilder:
        """Return an independent branch of this builder, complete or partial.

        The branch starts with the same fields; afterwards setters on
        either builder never affect the other. List fields carried from
        `from_params` are copied. Nothing is built or validated here —
        `build()` validates each branch on its own.
        """
        branch = type(self)()
        branch._fields = copy_containers(self._fields, self._CONTAINER_FIELDS)
        return branch

    @classmethod
    def from_params(cls, params: NNTransformerParams) -> NNTransformerParamsBuilder:
        """Return a builder pre-loaded with every field of `params`.

        `from_params(params).build()` equals `params`, with the same
        `state()` (key order and omitted defaults included) — the
        inherited `hidden_dims`, `activation`, `activations`,
        `dropout_prob` and `dropout_probs` survive because `build()`
        applies its LM-path defaults *under* the carried fields. Setters
        keep their usual rules afterwards: `.vocab(size)` still resets
        `input_dim` / `output_dim` to `size`.

        Raises:
            TypeError: if `params` is not exactly an `NNTransformerParams`
                (base `NNParams` or a subclass).
            ValueError: if `params` carries a field this builder cannot
                reproduce.
        """
        builder = cls()
        builder._fields = params_init_values(
            "NNTransformerParamsBuilder",
            params,
            NNTransformerParams,
            cls._PARAMS_FIELDS,
            containers=cls._CONTAINER_FIELDS,
        )
        return builder

    def vocab(self, size: int) -> NNTransformerParamsBuilder:
        """Set the vocabulary size. Mirrors into both `input_dim` and
        `output_dim` on the parent NNParams (the LM convention)."""
        self._fields["vocab_size"] = size
        self._fields["input_dim"] = size
        self._fields["output_dim"] = size
        return self

    def layers(
        self,
        *,
        n: int,
        heads: int,
        d_model: int,
    ) -> NNTransformerParamsBuilder:
        """Set depth (`n_layers`), attention head count (`n_heads`),
        and hidden dimension (`d_model`). All three must be positive
        integers — Python or NumPy integers, normalized to plain `int`;
        floats (even `128.0`), booleans and strings raise `ValueError`
        naming the argument — and the check runs *before* the
        divisibility arithmetic so the builder rejects exactly what the
        direct constructor rejects. Enforces `d_model % heads == 0` and
        an even head width (`d_model / heads`, required by RoPE)
        immediately — this is the Builder's safety value-add over the
        direct-kwarg ctor, which only catches the mismatch at
        __post_init__ time after all kwargs have already been typed.

        Raises:
            ValueError: for a non-integral or non-positive `n`, `heads`
                or `d_model`, for `d_model % heads != 0`, or for an odd
                `d_model // heads`.
        """
        owner = "NNTransformerParams.builder().layers"
        n = require_count(n, "n", owner=owner, minimum=0, exclusive_min=True)
        heads = require_count(heads, "heads", owner=owner, minimum=0, exclusive_min=True)
        d_model = require_count(d_model, "d_model", owner=owner, minimum=0, exclusive_min=True)
        if d_model % heads != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by heads={heads} "
                "(transformer attention requires d_model / n_heads to be integral)"
            )
        if (d_model // heads) % 2 != 0:
            raise ValueError(
                f"d_model={d_model} / heads={heads} gives an odd head width {d_model // heads}; "
                "RoPE requires an even head width"
            )
        self._fields["n_layers"] = n
        self._fields["n_heads"] = heads
        self._fields["d_model"] = d_model
        return self

    def ffn(self, *, mult: int) -> NNTransformerParamsBuilder:
        """FFN expansion ratio. Default is 4 (the SwiGLU-friendly
        ratio); only call this method to override."""
        self._fields["ffn_mult"] = mult
        return self

    def context(
        self,
        *,
        max_seq_len: int,
        rope_base: Optional[float] = None,
    ) -> NNTransformerParamsBuilder:
        """Context-length and RoPE base. `max_seq_len` is required;
        `rope_base=None` is the sentinel for "use the dataclass default
        (10000.0, the LLaMA / GPT convention)". The fluent contract is
        "last call wins": `.context(rope_base=500000.0).context(max_seq_len=128)`
        resets `rope_base` to the default — the second call's implicit
        `rope_base=None` drops the prior override."""
        self._fields["max_seq_len"] = max_seq_len
        if rope_base is None:
            # Drop any prior override so the dataclass default governs
            # at build time; this is what makes last-call-wins work for
            # the None sentinel.
            self._fields.pop("rope_base", None)
        else:
            self._fields["rope_base"] = rope_base
        return self

    def dropout(
        self,
        *,
        attn: float = 0.0,
        resid: float = 0.0,
    ) -> NNTransformerParamsBuilder:
        """Attention and residual dropout rates. Defaults are both
        0.0 (modern LLM convention; regularization comes from data
        scale, not dropout).

        Like `.context()`, a `dropout()` call specifies BOTH rates
        together — each call fully replaces the pair, and a rate left
        at its 0.0 default is reset, not carried over from a prior
        call. So `.dropout(resid=0.3).dropout(attn=0.5)` yields
        `attn=0.5, resid=0.0` (the second call's implicit `resid=0.0`
        drops the prior override); call `.dropout(attn=0.5, resid=0.3)`
        once to set both. Same-field last-call-wins still holds:
        `.dropout(attn=0.5).dropout(attn=0.0)` resets to `attn=0.0`.
        The dataclass's omit-when-default `state()` then handles
        run.id stability automatically."""
        self._fields["attn_dropout"] = attn
        self._fields["resid_dropout"] = resid
        return self

    def tied_embeddings(self, value: bool) -> NNTransformerParamsBuilder:
        """Toggle weight-tying between input embeddings and LM head.
        Default is True. The fluent contract is "last call wins" — a
        prior `.tied_embeddings(False)` followed by `.tied_embeddings(True)`
        leaves the dataclass at the default (which `state()` then omits)."""
        self._fields["tie_embeddings"] = value
        return self

    def causal(self, value: bool) -> NNTransformerParamsBuilder:
        """Choose the attention direction. Default is True: each position
        attends to itself and earlier positions (a decoder). False builds a
        bidirectional encoder: every position attends to every position.
        The fluent contract is "last call wins" — `.causal(False)` followed
        by `.causal(True)` leaves the dataclass at the default (which
        `state()` then omits)."""
        self._fields["causal"] = value
        return self

    def qk_norm(self, value: bool) -> NNTransformerParamsBuilder:
        """Toggle QK-norm: an RMSNorm over each head's query and key before
        RoPE. Default is False. The fluent contract is "last call wins" —
        `.qk_norm(True)` followed by `.qk_norm(False)` leaves the dataclass
        at the default (which `state()` then omits)."""
        self._fields["qk_norm"] = value
        return self

    def attn_gate(self, kind: Literal["none", "elementwise", "headwise"]) -> NNTransformerParamsBuilder:
        """Gate the attention output: `"elementwise"` (one sigmoid gate per
        channel), `"headwise"` (one per head) or `"none"` (the default). The
        fluent contract is "last call wins" — `.attn_gate("headwise")`
        followed by `.attn_gate("none")` leaves the dataclass at the default
        (which `state()` then omits)."""
        self._fields["attn_gate"] = kind
        return self

    def kv_heads(self, n: Optional[int]) -> NNTransformerParamsBuilder:
        """Set the key/value head count for grouped-query attention
        (`n_kv_heads`); it must divide the `heads` of `.layers()`. `None`
        (or `n` equal to `heads`) is multi-head attention, the default. The
        fluent contract is "last call wins" — `.kv_heads(2)` followed by
        `.kv_heads(None)` leaves the dataclass at the default (which
        `state()` then omits)."""
        if n is None:
            self._fields.pop("n_kv_heads", None)
        else:
            self._fields["n_kv_heads"] = n
        return self

    def norm(self, kind: Literal["rms", "dyt"]) -> NNTransformerParamsBuilder:
        """Choose the block and output normalization: `"rms"` (RMSNorm, the
        default) or `"dyt"` (Dynamic Tanh). The fluent contract is "last
        call wins" — `.norm("dyt")` followed by `.norm("rms")` leaves the
        dataclass at the default (which `state()` then omits)."""
        self._fields["norm"] = kind
        return self

    def activation_checkpointing(self, value: bool) -> NNTransformerParamsBuilder:
        """Toggle activation checkpointing: each block recomputes its
        activations during backward instead of keeping them. Default is
        False. The fluent contract is "last call wins" —
        `.activation_checkpointing(True)` followed by
        `.activation_checkpointing(False)` leaves the dataclass at the
        default (which `state()` then omits)."""
        self._fields["activation_checkpointing"] = value
        return self

    def build(self) -> NNTransformerParams:
        """Construct the dataclass.

        Checks for the required fields first: when a required setter was
        not called, it raises a ValueError that names the missing setter
        methods, rather than the dataclass's missing-argument TypeError.
        Every params Builder's ``build()`` behaves this way.

        Supplies `dropout_prob=0.0` — the one dead parent-NNParams field
        the TransformerNN net never reads but the parent dataclass
        requires — *under* the set fields, so a value carried by
        `from_params` wins; `hidden_dims` / `activation` fall to the
        NNParams defaults (`None` / `LEAKY_RELU`) unless carried. Using
        the parent's own defaults keeps the builder's `state()` /
        `run.id` identical to the direct-kwarg ctor's.

        Raises:
            ValueError: if `.vocab(size=...)`, `.layers(n=..., heads=...,
                d_model=...)`, or `.context(max_seq_len=...)` was not
                called before `.build()`. The message names the
                specific setter methods that are still missing so the
                user can complete the chain without consulting the
                dataclass schema.
        """
        missing: list[str] = []
        if "vocab_size" not in self._fields:
            missing.append(".vocab(size=...)")
        if "n_layers" not in self._fields:
            missing.append(".layers(n=..., heads=..., d_model=...)")
        if "max_seq_len" not in self._fields:
            missing.append(".context(max_seq_len=...)")
        if missing:
            raise ValueError(
                "NNTransformerParamsBuilder: call "
                + ", ".join(missing)
                + " before .build() — each setter fills the dataclass's "
                "required-no-default fields for the LM path."
            )
        return NNTransformerParams(**{"dropout_prob": 0.0, **self._fields})
