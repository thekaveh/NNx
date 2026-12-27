"""GGUF writer for ``TransformerNN``.

Single public entry point: :func:`write_gguf`. Writes a TransformerNN
plus its tokenizer to a ``.gguf`` file tagged with NNx's own
``nnx_transformer`` architecture (the default, which stock
llama.cpp-derived runtimes do not implement) or with stock llama.cpp's
``llama`` architecture (``architecture="llama"``).

Quantization scope:

* **F32 / F16 / BF16** — handled directly here via ``GGUFWriter``.
  The numpy array's dtype determines the on-disk storage; GGUFWriter
  records the matching ``GGMLQuantizationType`` in the tensor header.
  Norms and other 1-D tensors are F32 in every mode (#1223).
* **Q8_0 / Q4_0** — quantized here with ``gguf.quants.quantize``
  (pure Python), following llama.cpp's per-tensor rules.
* **K-quants and the rest** (Q4_K_M, Q5_K_M, Q6_K, IQ4_XS, ...) require
  the C++ ``llama-quantize`` binary because the k-quant codebook
  generation is not implemented in pure Python. We raise a clear
  ImportError pointing at an official llama.cpp source build and the
  two-step shell-out path.

The writer is intentionally narrow: it knows how to emit one specific
architecture (NNx's decoder-only TransformerNN) under the
``nnx_transformer`` or the ``llama`` tag. Extending to
encoder-decoders or vision models would warrant a separate writer.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import torch

from ... import _atomic_io
from ..._optional import require
from ..._warnings import _warn_at_user_frame
from .tensor_name_map import _feed_forward_width, map_tensors

if TYPE_CHECKING:
    # Type-only imports so callers see meaningful annotations without
    # paying the cost (and circular-import risk) at runtime.
    from nnx.nn.net.transformer_nn import TransformerNN
    from nnx.nn.params.nn_tokenizer_params import NNTokenizerParams

# ``gguf`` is an optional dep — see pyproject.toml ``gguf-write`` extra.
# We do the import inside ``write_gguf`` so ``import nnx.interop`` works
# without the dep installed; the actual writer call raises a clear
# ImportError if the dep is missing.


# Quantizations we can emit directly without shelling out, each with the
# torch dtype its tensors are cast to (GGUFWriter picks the on-disk type from
# the NumPy dtype) and the gguf.LlamaFileType member recorded as
# general.file_type. Everything else requires the C++ llama-quantize binary.
_QUANTIZATIONS: dict[str, tuple[torch.dtype, str]] = {
    "F32": (torch.float32, "ALL_F32"),
    "F16": (torch.float16, "MOSTLY_F16"),
    "BF16": (torch.bfloat16, "MOSTLY_BF16"),
}
# Block quantizations gguf-py writes in pure Python (gguf.quants.quantize), each with its
# gguf.LlamaFileType member. A block holds 32 consecutive values of a row.
_BLOCK_QUANTIZATIONS: dict[str, str] = {"Q8_0": "MOSTLY_Q8_0", "Q4_0": "MOSTLY_Q4_0"}
_BLOCK_SIZE = 32
SUPPORTED_QUANTIZATIONS: tuple[str, ...] = (*_QUANTIZATIONS, *_BLOCK_QUANTIZATIONS)


# ``general.architecture`` values write_gguf writes. ``llama`` is stock llama.cpp's LLM_ARCH_LLAMA, whose
# LLAMA_ROPE_TYPE_NORM rotates consecutive channel pairs, the layout TransformerNN computes, so the
# tensors are written unchanged under either label.
SUPPORTED_ARCHITECTURES: tuple[str, ...] = ("nnx_transformer", "llama")

# Quantizations that exist in the GGUF format but require the C++
# ``llama-quantize`` post-pass. We list them so the error message can
# tell the user which one they asked for and point at the install.
_NEEDS_LLAMA_QUANTIZE: frozenset[str] = frozenset(
    {
        "Q6_K",
        "Q5_K_M",
        "Q5_K_S",
        "Q4_K_M",
        "Q4_K_S",
        "Q4_1",
        "Q3_K_M",
        "Q3_K_S",
        "Q3_K_L",
        "Q2_K",
        "IQ4_XS",
        "IQ4_NL",
        "IQ3_XS",
        "IQ3_M",
        "IQ2_XS",
        "IQ2_M",
        "IQ1_S",
    }
)


def _require_gguf() -> Any:
    """The ``gguf`` package, imported on use (:func:`nnx._optional.require`):
    a missing one raises an ``ImportError`` naming the ``gguf-write`` extra,
    and an installed one that fails to import raises its own error.

    Returns the imported module so the caller can grab
    ``gguf.GGUFWriter`` and ``gguf.GGMLQuantizationType`` from it.
    """
    return require("gguf", "nnx.interop.gguf.write_gguf")


def _validate_quantization(quantization: str) -> None:
    """Raise ImportError (for things that need llama-quantize) or
    ValueError (for unknown labels).

    Distinct error types so callers can branch on "install something"
    vs. "fix your spelling".
    """
    if quantization in SUPPORTED_QUANTIZATIONS:
        return
    if quantization in _NEEDS_LLAMA_QUANTIZE:
        raise ImportError(
            f"Quantization {quantization!r} requires the C++ `llama-quantize` binary "
            "(NNx's GGUF writer is pure-Python and only supports F32 / F16 / BF16 / Q8_0 / Q4_0 "
            "directly). The canonical path is:\n"
            "  1. Build or install the official llama.cpp `llama-quantize` executable\n"
            "  2. Write F16 first with `nnx.interop.gguf.write_gguf(..., quantization='F16')`\n"
            "  3. Shell out:\n"
            f"     `llama-quantize <input.gguf> <output.gguf> {quantization}`\n"
            "We deliberately don't do the shell-out automatically — the binary's "
            "path varies by install layout and we don't want to silently swallow "
            "a quantization failure."
        )
    raise ValueError(
        f"Unknown quantization {quantization!r}. Supported pure-Python: "
        f"{SUPPORTED_QUANTIZATIONS}. The other llama.cpp quantizations require the C++ "
        f"llama-quantize binary (see error message for `Q4_K_M` for the recipe)."
    )


def write_gguf(
    transformer_nn: TransformerNN,
    tokenizer: NNTokenizerParams,
    out_path: str | os.PathLike,
    *,
    architecture: str = "nnx_transformer",
    quantization: str = "F16",
    model_name: Optional[str] = None,
) -> str:
    """Write a TransformerNN + tokenizer to a single ``.gguf`` file.

    Args:
        transformer_nn: A ``nnx.TransformerNN`` instance. The forward
            path's tensors are exported under llama.cpp's tensor-naming
            convention (see ``tensor_name_map.map_tensors``).
        tokenizer: An ``nnx.NNTokenizerParams`` (or any object with a
            ``.tokenizer`` attribute exposing ``.get_vocab()`` and
            ``.get_vocab_size()``). Tokens + merges are emitted under
            the GGUF tokenizer keys.
        out_path: Destination ``.gguf`` path.
        architecture: ``general.architecture`` metadata value, one of
            :data:`SUPPORTED_ARCHITECTURES`. ``"nnx_transformer"`` (the
            default) is NNx's own label: stock llama.cpp, Ollama and LM
            Studio do not implement it. ``"llama"`` is llama.cpp's
            ``LLM_ARCH_LLAMA``, whose ``LLAMA_ROPE_TYPE_NORM`` rotates
            consecutive channel pairs as ``TransformerNN`` does, so the
            same tensors run there; the file also carries
            ``llama.vocab_size`` and a token list padded to it with
            ``[PAD<id>]`` entries. llama.cpp's text tokenization of NNx's
            whitespace BPE vocabulary is not NNx's: feed token ids.
        quantization: One of ``"F32"``, ``"F16"``, ``"BF16"``, ``"Q8_0"``,
            ``"Q4_0"``. Norms and other 1-D tensors are written as F32 in
            every mode, as llama.cpp's converter writes them. Under Q8_0 /
            Q4_0, a matrix whose rows are not a multiple of 32 values is
            written as F16 and named in a ``UserWarning``, and a Q4_0 file
            writes its head (``output.weight``, or the tied
            ``token_embd.weight``) as Q8_0.
            Other llama.cpp quantizations require the C++
            ``llama-quantize`` binary — see the ``ImportError`` message for
            the shell-out recipe.
        model_name: ``general.name`` metadata. Defaults to a
            ``"nnx_transformer_LxD"`` shape-derived name.

    Returns:
        The absolute path of the written file as a string.

    Raises:
        ValueError: an architecture outside SUPPORTED_ARCHITECTURES, or (for ``"llama"``) a tokenizer with more
            tokens than ``vocab_size``. Raised before anything is written.
        ValueError: when the blocks' feed-forward widths differ (a hand-resized ``ffn``): GGUF stores one
            ``feed_forward_length`` for every block. Raised before anything is written.
        ImportError: when ``gguf`` is not installed, or when a
            quantization is requested that requires ``llama-quantize``.
        ValueError: when an unknown quantization label is passed.
        ValueError: when the network was built with an NNTransformerParams option GGUF cannot express
            (``causal=False``, ``qk_norm=True``, ``attn_gate="elementwise"`` or ``"headwise"``,
            ``norm="dyt"``). The error is also a ``TypeError``, so ``except TypeError`` still catches it.
        TypeError: when ``transformer_nn`` is not a :class:`~nnx.TransformerNN` (an ``NNModel``: pass its ``net``).
        TypeError: when a layer keeps a prune mask (:class:`~nnx.prune.MaskedLinear`, from
            ``keep_mask=True`` or :func:`nnx.prune.keep_masks`). Call :func:`nnx.prune.bake_masks`
            on the ``NNModel`` first.
        TypeError: when a layer holds a torchao weight (:func:`nnx.quantize_int8`). Export the
            float model instead, with ``quantization="Q8_0"`` for 8-bit weights.
        TypeError: when the number of blocks differs from ``NNTransformerParams.n_layers`` (a block
            removed or added by hand): GGUF's ``block_count`` is written from the params.
        TypeError: when the network carries a PEFT adapter (LoRA / DoRA /
            IA3 / prefix tuning), or a projection (``w_qkv`` / ``w_o`` /
            ``w1``–``w3`` / ``lm_head``) is not a plain ``nn.Linear`` (a
            low-rank factorized one): GGUF stores plain weights. Also when
            any module (the tied ``lm_head`` and non-projections included)
            carries an unbaked prune mask or a legacy ``weight_norm`` /
            ``spectral_norm`` hook: these recompute ``.weight`` only when
            the module is called, so the stored weight is stale after a
            ``load_state_dict`` or an optimizer step, and a masked tied head
            has no GGUF slot. Bake the masks first
            (``torch.nn.utils.prune.remove``, or
            ``magnitude_prune(bake=True)``), and remove the legacy norms
            (``torch.nn.utils.remove_weight_norm`` /
            ``remove_spectral_norm``) or use their
            ``torch.nn.utils.parametrizations`` forms, which export reads.
            Also when the embeddings are tied but the ``lm_head`` no
            longer reads the embedding's weight: the ``lm_head`` or
            ``tok_embed`` weight is parametrized
            (``torch.nn.utils.parametrize``), or ``lm_head.weight`` is
            another tensor with different values (reassigned, or left
            untied by ``remove_parametrizations``). The tied head's one
            GGUF slot, ``token_embd``, cannot hold both weights. To keep
            the outputs, copy the weights the forward reads into a model
            built with ``tie_embeddings=False`` and export that; removing
            the parametrization and re-tying the head
            (``net.lm_head.weight = net.tok_embed.weight``) keeps only one
            of the two weights and changes the outputs. Also when the network
            has a ``state_dict`` entry that no GGUF tensor carries (an auxiliary
            head, a ``logit_scale``, a bias): the file would drop it, and the
            error names every such key.
            Nothing is written, and no directory is created; the same holds
            for a tokenizer that cannot be read (its own error propagates).
            A write that fails part-way leaves an existing file at
            ``out_path`` untouched (the file is renamed onto it only once complete).
        OSError: when the resolved ``out_path`` is not a regular file (a
            directory, FIFO, socket or device); nothing is written.
            ``out_path`` is resolved first, so a symlink there is followed:
            the file it names is replaced and the link is kept.
    """
    # The label first: a misspelled or sub-F16 quantization gets its own
    # message (ValueError / the llama-quantize guidance) even without gguf.
    _validate_quantization(quantization)
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Unknown architecture {architecture!r}; write_gguf writes one of {SUPPORTED_ARCHITECTURES}.")
    from nnx.nn.net.transformer_nn import TransformerNN

    if not isinstance(transformer_nn, TransformerNN):
        raise TypeError(
            f"write_gguf exports a TransformerNN, got {type(transformer_nn).__name__} (for an NNModel, pass model.net)."
        )
    gguf = _require_gguf()

    out_path = str(Path(out_path).expanduser().resolve())

    params = transformer_nn.params
    # NNParams declares ``n_heads`` as Optional[int]; NNTransformerParams
    # validates it's non-None in ``__post_init__``. Re-narrow here so
    # pyright / mypy can prove the division below is safe.
    assert params.n_heads is not None, "TransformerNN params must have n_heads set"
    n_heads = params.n_heads
    if model_name is None:
        model_name = f"nnx_transformer_L{params.n_layers}_D{params.d_model}"

    head_dim = params.d_model // n_heads
    # Read the network (which refuses a PEFT adapter, a factorized
    # projection, an unbaked prune mask, a legacy weight_norm /
    # spectral_norm hook, or a tied lm_head that no longer reads the
    # embedding's weight) and the tokenizer before anything touches the disk.
    tensors = map_tensors(transformer_nn)
    # The SwiGLU hidden width, read from the tensors that are written
    # (``SwiGLU`` builds it as ``int(2 * ffn_mult * d_model / 3)``), so a
    # reader rebuilding shapes from the metadata gets the stored ones. The
    # metadata holds one width, so blocks that differ are refused (FIX-196).
    feed_forward_length = _feed_forward_width(tensors, len(transformer_nn.blocks), "write_gguf")
    vocab = _tokenizer_vocab(tokenizer)
    if architecture == "llama":
        vocab = _padded_vocab(vocab, params.vocab_size)

    # Create the parent directory only now that the arguments are valid —
    # the writer needs it to exist, so a fresh cwd writing "out/model.gguf"
    # would otherwise die with FileNotFoundError (the ollama exporter relies
    # on this mkdir for its bundle directory).
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    # The file is written beside the destination and renamed onto it only once
    # complete and fsynced: a failed write leaves the previous file intact and
    # never a truncated model.gguf under the final name.
    fallback: list[str] = []
    with _atomic_io.partial_file(out_path) as partial:
        writer = gguf.GGUFWriter(partial, arch=architecture)

        # try/finally: GGUFWriter opens the file lazily inside
        # write_header_to_file, so an error in the flush sequence (or in a
        # future gguf version that opens earlier) would otherwise leak the
        # handle alongside the partial .gguf. close() is idempotent.
        try:
            # ---------- general metadata ----------
            # ``GGUFWriter(arch=...)`` already records ``general.architecture``;
            # don't call ``add_architecture()`` again (it overwrites with the
            # same value and emits a duplicate-key warning).
            writer.add_name(model_name)
            file_type = _BLOCK_QUANTIZATIONS.get(quantization) or _QUANTIZATIONS[quantization][1]
            writer.add_file_type(int(getattr(gguf.LlamaFileType, file_type)))

            # ---------- architecture metadata (llama.cpp keys) ----------
            # These are the keys llama.cpp reads when reconstructing a model;
            # populating them lets a patched reader rebuild the right shapes
            # without consulting NNx-specific config.
            writer.add_context_length(params.max_seq_len)
            writer.add_block_count(params.n_layers)
            writer.add_embedding_length(params.d_model)
            writer.add_feed_forward_length(feed_forward_length)
            writer.add_head_count(n_heads)
            writer.add_head_count_kv(params.kv_heads)  # n_kv_heads under GQA, else n_heads
            writer.add_layer_norm_rms_eps(1e-6)  # matches RMSNorm default in transformer_layers.py
            writer.add_rope_freq_base(params.rope_base)
            # The RoPE dimension count is the per-head dim (rotary is applied
            # per head). llama.cpp expects this exact number.
            writer.add_rope_dimension_count(head_dim)
            if architecture == "llama":
                # llama.cpp sizes token_embd / output from this key (else from the token list).
                writer.add_vocab_size(params.vocab_size)

            # ---------- tokenizer ----------
            # ``model_name`` here is the *tokenizer* model name ("llama", "gpt2",
            # "bpe", ...). NNx ships a HF tokenizers.Tokenizer trained with the
            # BPE model — emit it as "gpt2" so llama.cpp's BPE path picks it up.
            writer.add_tokenizer_model("gpt2")
            writer.add_tokenizer_pre("default")  # pre-tokenizer is Whitespace; "default" is the catch-all
            _add_tokenizer_vocab(writer, vocab)

            # ---------- tensors ----------
            if quantization in _BLOCK_QUANTIZATIONS:
                fallback = _add_block_quantized_tensors(writer, gguf, tensors, quantization, params.tie_embeddings)
            else:
                target_dtype = _QUANTIZATIONS[quantization][0]
                for name, arr in tensors.items():
                    if _keeps_f32(name, arr):
                        writer.add_tensor(name, arr)  # already F32: the map returns float32 arrays
                        continue
                    # The map returns numpy arrays already in F32. Cast via torch
                    # so we get a single code path for F16 / BF16 / F32 (numpy
                    # doesn't have a native bfloat16 dtype; torch + ml_dtypes is
                    # how the upstream gguf package handles it).
                    t = torch.from_numpy(arr).to(target_dtype)
                    if target_dtype == torch.bfloat16:
                        # GGUFWriter accepts bfloat16 via numpy when the user
                        # passes raw_dtype=BF16; we route through that contract
                        # because numpy proper has no bfloat16 scalar.
                        np_arr = t.view(torch.uint16).numpy()
                        writer.add_tensor(name, np_arr, raw_dtype=gguf.GGMLQuantizationType.BF16)
                    else:
                        writer.add_tensor(name, t.numpy())

            # ---------- flush ----------
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()

    if fallback:
        _warn_at_user_frame(
            f"write_gguf(quantization={quantization!r}) wrote {', '.join(fallback)} as F16: "
            f"{'its rows are' if len(fallback) == 1 else 'their rows are'} not a multiple of the "
            f"{_BLOCK_SIZE}-value {quantization} block. Choose d_model and ffn_mult so every "
            f"weight row length is a multiple of {_BLOCK_SIZE} to quantize every matrix.",
            UserWarning,
        )
    return out_path


def _keeps_f32(name: str, arr: np.ndarray) -> bool:
    """Whether a tensor is written as F32 whatever the requested type: norms and other vectors, as
    llama.cpp's converter writes them. llama.cpp's CPU ``mul`` has no F32 x F16 or F32 x BF16 case,
    so an F16 or BF16 norm aborts the process (#1223)."""
    return arr.ndim <= 1 or name.endswith("_norm.weight")


def _block_tensor_type(name: str, arr: np.ndarray, quantization: str, tie_embeddings: bool) -> str:
    """The type one tensor is written with under a block quantization (follows llama.cpp's rules)."""
    if _keeps_f32(name, arr):
        return "F32"  # norms and other vectors stay F32, as llama.cpp's converter keeps them
    if arr.shape[-1] % _BLOCK_SIZE:
        return "F16"  # a row that is not whole blocks: llama.cpp's converter and llama-quantize fall back to F16
    head = name == "output.weight" or (tie_embeddings and name == "token_embd.weight")
    if quantization == "Q4_0" and head:
        # llama-quantize writes the head as Q6_K (Q8_0 for rows not a multiple of 256); gguf-py has no Q6_K.
        return "Q8_0"
    return quantization


def _add_block_quantized_tensors(
    writer: Any, gguf: Any, tensors: dict[str, np.ndarray], quantization: str, tie_embeddings: bool
) -> list[str]:
    """Add every tensor of a Q8_0 / Q4_0 file; return the names of the matrices written as F16."""
    fallback: list[str] = []
    for name, arr in tensors.items():
        kind = _block_tensor_type(name, arr, quantization, tie_embeddings)
        if kind == "F32":
            writer.add_tensor(name, arr)
        elif kind == "F16":
            fallback.append(name)
            writer.add_tensor(name, arr.astype(np.float16))
        else:
            qtype = getattr(gguf.GGMLQuantizationType, kind)
            writer.add_tensor(name, gguf.quants.quantize(arr, qtype), raw_dtype=qtype)
    return fallback


@dataclass(frozen=True, kw_only=True, slots=True)
class _Vocab:
    """What :func:`_add_tokenizer_vocab` emits, read up front."""

    tokens: list[str]
    token_types: list[int]
    merges: list[str]
    special_ids: dict[str, int]  # "bos" / "eos" / "unk" / "pad" -> id


def _tokenizer_vocab(tokenizer) -> _Vocab:
    """Read the tokenizer vocab + merges for the GGUF writer.

    NNx's ``NNTokenizerParams`` wraps a HF ``tokenizers.Tokenizer`` —
    we extract the vocab (token -> id) and order it by id, then the BPE
    merges for a separate ``tokenizer.ggml.merges`` array. This matches
    what llama.cpp expects for a GPT-2-style BPE tokenizer."""
    # Unwrap NNTokenizerParams to the raw tokenizers.Tokenizer.
    tk = getattr(tokenizer, "tokenizer", tokenizer)

    vocab = tk.get_vocab()
    # Sort tokens by their integer id so the GGUF array index == token id.
    sorted_tokens = sorted(vocab.items(), key=lambda kv: kv[1])
    # GGUFWriter expects the list of tokens as either strings or bytes.
    # Strings are fine for BPE — llama.cpp's reader handles the bytes
    # vs. string normalization.
    tokens = [t for t, _ in sorted_tokens]

    # Token types: 1 = NORMAL, 2 = UNKNOWN, 3 = CONTROL. We mark every
    # token NORMAL by default and bump the registered special tokens
    # to CONTROL so llama.cpp's sampler treats them as non-generative.
    n = len(tokens)
    token_types = [int(_NORMAL_TOKEN)] * n
    special_tokens = _collect_special_tokens(tk)
    for st in special_tokens:
        if st in vocab:
            token_types[vocab[st]] = int(_CONTROL_TOKEN)

    # BPE merges live in tokenizers.Tokenizer's serialized JSON.
    # Extract them via to_str() rather than reaching into internals so
    # we stay forward-compatible across tokenizers versions.
    tk_json = json.loads(tk.to_str())
    merges = (tk_json.get("model") or {}).get("merges") or []
    # tokenizers stores merges as either ["a b", ...] or [["a","b"], ...]
    # depending on version; normalize to space-joined strings.
    normalized_merges = []
    for m in merges:
        if isinstance(m, (list, tuple)):
            normalized_merges.append(" ".join(m))
        else:
            normalized_merges.append(str(m))

    # BOS / EOS / UNK / PAD ids — best-effort. NNx's train_bpe
    # registers `<unk>`, `<pad>`, `<bos>`, `<eos>` by convention.
    special_ids = {kind: vocab[f"<{kind}>"] for kind in ("bos", "eos", "unk", "pad") if f"<{kind}>" in vocab}
    return _Vocab(tokens=tokens, token_types=token_types, merges=normalized_merges, special_ids=special_ids)


def _add_tokenizer_vocab(writer, vocab: _Vocab) -> None:
    """Emit the tokenizer vocab + merges (see :func:`_tokenizer_vocab`)
    into the GGUF writer."""
    writer.add_token_list(vocab.tokens)
    writer.add_token_types(vocab.token_types)
    writer.add_token_merges(vocab.merges)
    setters = {
        "bos": writer.add_bos_token_id,
        "eos": writer.add_eos_token_id,
        "unk": writer.add_unk_token_id,
        "pad": writer.add_pad_token_id,
    }
    for kind, token_id in vocab.special_ids.items():
        setters[kind](token_id)


# Token-type codes — pulled from the GGUF spec.
_NORMAL_TOKEN = 1
_CONTROL_TOKEN = 3


_UNUSED_TOKEN = 5


def _padded_vocab(vocab: _Vocab, vocab_size: int) -> _Vocab:
    """Pad the token list to the network's ``vocab_size`` with ``[PAD<id>]`` tokens of type UNUSED,
    as llama.cpp's own converter does (``conversion/base.py`` ``get_vocab_base``)."""
    n_tokens = len(vocab.tokens)
    if n_tokens > vocab_size:
        raise ValueError(
            f"The tokenizer has {n_tokens} tokens but the network's vocab_size is {vocab_size}: "
            "token ids past the embedding have no row. Export the tokenizer the network was trained with."
        )
    padding = range(n_tokens, vocab_size)
    return replace(
        vocab,
        tokens=vocab.tokens + [f"[PAD{i}]" for i in padding],
        token_types=vocab.token_types + [_UNUSED_TOKEN] * len(padding),
    )


def _collect_special_tokens(tk) -> list[str]:
    """Pull the registered special tokens out of a HF tokenizers.Tokenizer.

    The serialized JSON has an ``added_tokens`` array — entries with
    ``special=True`` are the ones we want to mark CONTROL in GGUF."""
    try:
        tk_json = json.loads(tk.to_str())
    except Exception:  # pragma: no cover — paranoia; to_str shouldn't fail
        # Don't fail the whole export over special-token markers, but
        # don't degrade the artifact silently either — a GGUF with no
        # CONTROL-marked tokens changes downstream chat-template
        # behavior in llama.cpp consumers.
        warnings.warn(
            "could not parse the tokenizer's added_tokens; the GGUF will mark no special tokens as CONTROL.",
            RuntimeWarning,
            stacklevel=2,
        )
        return []
    added = tk_json.get("added_tokens") or []
    return [a["content"] for a in added if isinstance(a, dict) and a.get("special")]
