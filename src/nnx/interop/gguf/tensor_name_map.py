"""Map NNx TransformerNN parameter names to llama.cpp / GGUF naming.

llama.cpp expects a very specific set of tensor names, e.g.::

    token_embd.weight
    blk.{i}.attn_norm.weight
    blk.{i}.attn_q.weight
    blk.{i}.attn_k.weight
    blk.{i}.attn_v.weight
    blk.{i}.attn_output.weight
    blk.{i}.ffn_norm.weight
    blk.{i}.ffn_gate.weight     # = SwiGLU w1
    blk.{i}.ffn_up.weight       # = SwiGLU w3
    blk.{i}.ffn_down.weight     # = SwiGLU w2
    output_norm.weight
    output.weight               # LM head; omitted when embeddings are tied

NNx's ``TransformerNN`` exposes these as a fused QKV projection
(``blocks.{i}.attn.w_qkv.weight`` of shape ``(d_model + 2 * n_kv_heads * head_dim, d_model)``, ``(3 * d_model, d_model)`` without grouped-query attention)
and a SwiGLU triple ``w1`` (gate), ``w3`` (up), ``w2`` (down). The
splitter below unpacks the fused QKV into three tensors so llama.cpp's
expected naming holds without changing the NNx forward path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch.nn.utils import parametrize

from ..._reparameterization import UNNAMED, legacy_reparameterized_paths, qualified_name, weight_reparameterization

if TYPE_CHECKING:
    # Type-only import — same rationale as in writer.py.
    from nnx.nn.net.transformer_nn import TransformerNN


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    """Detach + cpu + contiguous + float32 numpy. GGUFWriter accepts numpy
    arrays; tensors with grad / non-CPU storage / non-contiguous strides
    silently break that path, and numpy has no bfloat16. Upcasting to
    float32 is exact for fp16 / bf16 weights."""
    return t.detach().cpu().float().contiguous().numpy()


def _weight(module) -> torch.Tensor:
    """Grab ``module.weight`` as a ``torch.Tensor``. The cast helper
    exists purely so pyright doesn't widen ``nn.Module`` attribute
    access to ``Tensor | Module`` at every call site."""
    w = module.weight
    assert isinstance(w, torch.Tensor)
    return w


def _refuse_unexportable_options(net: torch.nn.Module) -> None:
    """GGUF describes the default decoder only: refuse a net built with an
    NNTransformerParams option no GGUF key or tensor carries, which a GGUF
    reader would silently rebuild as a different model. The options GGUF
    carries are listed in ``nnx.nn.params.nn_transformer_params._OPTION_SUPPORT``;
    an option it does not list is refused (FIX-204)."""
    from nnx.nn.params.nn_transformer_params import NNTransformerParams, UnsupportedOptionError, _unsupported_options

    params = getattr(net, "params", None)
    if not isinstance(params, NNTransformerParams):
        return
    off = [f"{name}={value!r}" for name, value in _unsupported_options(params, "gguf").items()]
    if off:
        raise UnsupportedOptionError(
            f"GGUF export has no key or tensor for NNTransformerParams({', '.join(off)}), so a GGUF reader "
            "would rebuild a different model. Save the model with NNModel.save_pretrained instead: it keeps "
            "every NNTransformerParams option."
        )


def _refuse_adapters(net: torch.nn.Module) -> None:
    """GGUF stores plain weights: a PEFT-wrapped projection has no weight of
    its own, and a prefix tuner's learned prefix has no GGUF slot, so
    exporting either would fail or silently drop the tuned part."""
    from nnx.peft import IA3Linear, LoRALinear  # DoRALinear is a LoRALinear

    adapted = [
        name
        for name, module in net.named_modules()
        if isinstance(module, (LoRALinear, IA3Linear)) or hasattr(module, "_nnx_prefix_tuner")
    ]
    if adapted:
        raise TypeError(
            f"GGUF export needs plain weights, but {', '.join(adapted[:5])}"
            f"{' …' if len(adapted) > 5 else ''} carry a PEFT adapter (LoRA / DoRA / IA3 / prefix tuning). "
            "Export the base model, or fold the adapter into plain nn.Linear weights first."
        )
    # A factorized projection (low_rank: a Sequential of two Linears) has no
    # single weight for its GGUF slot either.
    projections = ("w_qkv", "w_o", "w1", "w2", "w3", "lm_head")
    factorized = [
        name
        for name, module in net.named_modules()
        if name.rpartition(".")[2] in projections and not isinstance(module, torch.nn.Linear)
    ]
    if factorized:
        raise TypeError(
            f"GGUF export needs plain nn.Linear projections, but {', '.join(factorized[:5])} "
            "are factorized or wrapped. Export a model with plain projections."
        )


def _refuse_kept_prune_masks(net: torch.nn.Module) -> None:
    """A kept prune mask (``MaskedLinear``, from ``keep_mask=True`` or
    ``nnx.prune.keep_masks``) multiplies the weight by its ``mask`` buffer in
    the forward, and GGUF has no tensor for the mask: refuse it and name the
    call that folds it into a plain ``nn.Linear``."""
    from nnx.prune.masked import MaskedLinear

    masked = [name for name, module in net.named_modules() if isinstance(module, MaskedLinear)]
    if masked:
        raise TypeError(
            f"GGUF export reads plain nn.Linear weights, but {_listed(masked, 'a kept prune mask (MaskedLinear)')}. "
            "Call nnx.prune.bake_masks(model) on the NNModel that holds this network first: it folds each mask "
            "into its weight and leaves a plain nn.Linear."
        )


def _refuse_int8_weights(net: torch.nn.Module) -> None:
    """A ``quantize_int8`` layer is still an ``nn.Linear``, but its weight is a
    torchao tensor, which numpy and GGUF's own quantizers cannot read."""
    from nnx.peft.dora import _is_torchao_tensor

    quantized = [
        name
        for name, module in net.named_modules()
        if (weight := module._parameters.get("weight")) is not None and _is_torchao_tensor(weight)
    ]
    if quantized:
        raise TypeError(
            f"GGUF export needs plain float weights, but {_listed(quantized, 'a torchao-quantized weight')} "
            "(nnx.quantize_int8). Export the float model it was made from; write_gguf quantizes that one itself with "
            "quantization='Q8_0'."
        )


def _listed(names: list[str], what: str) -> str:
    """``names`` (the first five, and how many in all) and the verb ``carry``."""
    if len(names) == 1:
        return f"{names[0]} carries {what}"
    if len(names) > 5:
        return f"{', '.join(names[:5])} … ({len(names)} in all) carry {what}"
    return f"{', '.join(names[:-1])} and {names[-1]} carry {what}"


def _refuse_reparameterized(net: torch.nn.Module) -> None:
    """An unbaked prune mask and a legacy ``weight_norm`` / ``spectral_norm``
    recompute ``.weight`` in a forward pre-hook, so the cached tensor export
    reads is stale after a ``load_state_dict`` or an optimizer step, and a
    masked tied ``lm_head`` has no GGUF slot of its own (``token_embd``
    holds the unmasked embedding). Every module is checked, by hook type
    (``nnx._reparameterization``), never by parameter names. The
    ``torch.nn.utils.parametrize`` forms compute ``.weight`` on every read,
    so they export, except on a tied head or embedding
    (:func:`_refuse_untied_tied_weights`)."""
    masked_at, normed_at = legacy_reparameterized_paths(net)
    # The tensor's qualified name, or the module's for a hook without one.
    masked = [(path or "<root>") if name == UNNAMED else qualified_name(path, name) for path, name in masked_at]
    normed = [(path or "<root>") if name == UNNAMED else qualified_name(path, name) for path, name in normed_at]
    if not masked and not normed:
        return
    problems: list[str] = []
    fixes: list[str] = []
    if masked:
        problems.append(_listed(masked, "an unbaked prune mask"))
        fixes.append("bake the masks (torch.nn.utils.prune.remove, or magnitude_prune(bake=True))")
    if normed:
        problems.append(_listed(normed, "a legacy weight_norm / spectral_norm hook"))
        fixes.append(
            "remove the legacy norms (torch.nn.utils.remove_weight_norm / remove_spectral_norm) or use their "
            "torch.nn.utils.parametrizations forms, which export reads"
        )
    tied_head = ""
    if getattr(getattr(net, "params", None), "tie_embeddings", False):
        # Named even past the first five: GGUF has no slot for a tied head's mask or norm.
        if "lm_head.weight" in masked:
            tied_head = (
                " The masked lm_head.weight is tied: its one GGUF slot, token_embd.weight, holds the unmasked "
                "embedding."
            )
        if any(name.startswith("lm_head") for name in normed):
            # Removing the norm (or parametrizing it) unties the head, and token_embd cannot hold both weights.
            tied_head += (
                " The norm unties the tied lm_head, which has no GGUF slot of its own: after removing it, copy "
                "the net's weights into a TransformerNN built with tie_embeddings=False and export that."
            )

    raise TypeError(
        f"GGUF export reads each module's stored weight, but {' and '.join(problems)}. A prune mask or legacy "
        f"norm recomputes the weight only when its module is called, so the file would not hold the weights the "
        f"forward uses.{tied_head} Before exporting, {'; and '.join(fixes)}."
    )


# How to export a tied net whose head and embedding no longer share one weight
# without changing its outputs, and why re-tying is not that.
_UNTIED_EXPORT = (
    "To keep the outputs the model computes, export an untied copy: build a TransformerNN with "
    "tie_embeddings=False, copy into each of its state_dict() entries the weight the net's forward reads (the "
    "same attribute of net, e.g. net.lm_head.weight, which a parametrization computes), and export that; its "
    "output.weight holds the head's weight. Removing a parametrization and re-tying the head "
    "(net.lm_head.weight = net.tok_embed.weight) also exports, but keeps only one of the two weights, so the "
    "exported model's outputs change."
)


def _same_weight(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether ``a`` and ``b`` hold the same values: same shape, dtype and
    device, equal entries, and NaN in the same places."""
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    return bool(torch.allclose(a.detach(), b.detach(), rtol=0.0, atol=0.0, equal_nan=True))


def _refuse_untied_tied_weights(net: torch.nn.Module) -> None:
    """A tied ``lm_head`` has no GGUF slot of its own: readers take it from
    ``token_embd.weight``. A ``torch.nn.utils.parametrize`` parametrization
    on the head's or the embedding's ``weight`` computes that one module's
    weight while the other still reads the raw tensor, and a head reassigned
    (or left with its own tensor by ``remove_parametrizations``) no longer
    shares the embedding's; either way the file would silently drop the
    head's weight. A distinct tensor with the embedding's values exports.
    Untied, both have a slot and export."""
    if not getattr(getattr(net, "params", None), "tie_embeddings", False):
        return
    head, embed = getattr(net, "lm_head", None), getattr(net, "tok_embed", None)
    if head is None or embed is None:
        return
    parametrized = [
        f"{path}.weight is {weight_reparameterization(module)}"
        for path, module in (("lm_head", head), ("tok_embed", embed))
        if parametrize.is_parametrized(module, "weight")
    ]
    if parametrized:
        problem = f"{' and '.join(parametrized)}, so the head and the embedding no longer compute the same weight"
    elif head.weight is embed.weight or _same_weight(head.weight, embed.weight):
        return
    else:
        problem = "lm_head.weight is no longer tok_embed.weight and differs from it (values, shape, dtype or device)"
    raise TypeError(
        f"GGUF export stores a tied lm_head only as token_embd.weight, but {problem}, and the file would drop "
        f"the head's. {_UNTIED_EXPORT}"
    )


def _refuse_block_count_mismatch(net: TransformerNN) -> None:
    """The writers record the block count from ``NNTransformerParams.n_layers``
    and read the tensors from ``net.blocks``: after a block is removed or
    added by hand the two differ, and the file's count would contradict its
    tensors (FIX-215)."""
    n_layers, n_blocks = net.params.n_layers, len(net.blocks)
    if n_blocks != n_layers:
        raise TypeError(
            f"GGUF export writes block_count from NNTransformerParams.n_layers={n_layers}, but the network has "
            f"{n_blocks} {'block' if n_blocks == 1 else 'blocks'}; export a TransformerNN whose blocks match its "
            "params."
        )


def map_tensors(net: TransformerNN) -> dict[str, np.ndarray]:
    """Walk a ``TransformerNN`` and return ``{gguf_name: numpy_array}``.

    The caller (``write_gguf``) then iterates this dict and calls
    ``GGUFWriter.add_tensor`` for each entry. Splitting the iteration
    here (rather than inlining it into the writer) keeps the naming
    convention testable in isolation.

    Args:
        net: A ``TransformerNN`` instance.

    Returns:
        Dict ``gguf_name -> numpy.ndarray``. Q/K/V are emitted as three
        separate tensors even though the NNx side stores them fused.
        When ``net.params.tie_embeddings`` is True, ``output.weight``
        is omitted (llama.cpp re-uses ``token_embd.weight`` for tied
        models).

    Raises:
        ValueError: when the network was built with an NNTransformerParams
            option GGUF cannot express (``causal=False``, ``qk_norm=True``,
            ``attn_gate="elementwise"`` or ``"headwise"``, ``norm="dyt"``).
            The error is also a ``TypeError``, so ``except TypeError`` still catches it.
        TypeError: when a layer keeps a prune mask (:class:`~nnx.prune.MaskedLinear`); call
            :func:`nnx.prune.bake_masks` on the ``NNModel`` first.
        TypeError: when a layer holds a torchao weight (:func:`nnx.quantize_int8`): export the
            float model, with ``quantization="Q8_0"`` for an 8-bit GGUF file.
        TypeError: when the network carries a PEFT adapter, a projection
            is not a plain ``nn.Linear``, or any module carries an unbaked
            prune mask or a legacy ``weight_norm`` / ``spectral_norm``
            hook, or the embeddings are tied but the ``lm_head`` no longer
            reads the embedding's weight (see
            :func:`nnx.interop.gguf.write_gguf`), or a ``state_dict`` entry that no
            tensor of the map carries (it would be dropped; the error names every such key).
        TypeError: when the number of blocks differs from ``NNTransformerParams.n_layers``
            (a block removed or added by hand): the writers record the count from the params.
    """
    _refuse_unexportable_options(net)
    _refuse_adapters(net)
    _refuse_kept_prune_masks(net)
    # A weight that a forward pre-hook recomputes is stale in storage.
    _refuse_reparameterized(net)
    _refuse_int8_weights(net)
    # A tied head that no longer reads the embedding's weight has no GGUF slot.
    _refuse_untied_tied_weights(net)
    # The block count the writers record comes from the params, the tensors from net.blocks.
    _refuse_block_count_mismatch(net)
    out: dict[str, np.ndarray] = {}

    # Every module whose weight the map reads, by path: the state_dict keys
    # that no read module accounts for are refused below.
    paths = {id(module): path for path, module in net.named_modules()}
    read: set[str] = set()

    def weight(module: torch.nn.Module) -> torch.Tensor:
        read.add(paths[id(module)])
        return _weight(module)

    # Token embedding — always present, always named ``token_embd.weight``.
    out["token_embd.weight"] = _to_numpy(weight(net.tok_embed))

    d_model = net.params.d_model
    assert net.params.n_heads is not None  # validated by NNTransformerParams
    kv_dim = net.params.kv_heads * (d_model // net.params.n_heads)  # K and V rows per block

    for i, raw_block in enumerate(net.blocks):
        block = cast(Any, raw_block)
        # Pre-attention norm (RMSNorm).
        out[f"blk.{i}.attn_norm.weight"] = _to_numpy(weight(block.norm1))

        # Split the fused QKV projection. Layout in NNx:
        #   w_qkv.weight has shape (d_model + 2 * kv_dim, d_model) and the
        #   forward path splits w_qkv(x) into [Q | K | V] on the OUTPUT
        #   (kv_dim = n_kv_heads * head_dim; d_model without GQA).
        # That maps cleanly to a row-wise slice of the weight tensor.
        w_qkv = weight(block.attn.w_qkv)  # (d + 2*kv_dim, d)
        out[f"blk.{i}.attn_q.weight"] = _to_numpy(w_qkv[0:d_model, :])
        out[f"blk.{i}.attn_k.weight"] = _to_numpy(w_qkv[d_model : d_model + kv_dim, :])
        out[f"blk.{i}.attn_v.weight"] = _to_numpy(w_qkv[d_model + kv_dim : d_model + 2 * kv_dim, :])

        # Attention output projection.
        out[f"blk.{i}.attn_output.weight"] = _to_numpy(weight(block.attn.w_o))

        # Pre-FFN norm.
        out[f"blk.{i}.ffn_norm.weight"] = _to_numpy(weight(block.norm2))

        # SwiGLU: NNx names them w1 (gate) / w2 (down) / w3 (up);
        # llama.cpp calls the same matrices ffn_gate / ffn_down / ffn_up.
        out[f"blk.{i}.ffn_gate.weight"] = _to_numpy(weight(block.ffn.w1))
        out[f"blk.{i}.ffn_down.weight"] = _to_numpy(weight(block.ffn.w2))
        out[f"blk.{i}.ffn_up.weight"] = _to_numpy(weight(block.ffn.w3))

    # Final output norm — llama.cpp calls this ``output_norm.weight``.
    out["output_norm.weight"] = _to_numpy(weight(net.norm_out))

    # LM head. When embeddings are tied (NNx default), llama.cpp re-uses
    # ``token_embd.weight`` and we deliberately omit ``output.weight`` so
    # the file size halves and the reader doesn't see two copies of the
    # same matrix. The tied head's state_dict key is consumed by that
    # token_embd (_refuse_untied_tied_weights verified it holds the same weight).
    if net.params.tie_embeddings:
        read.add("lm_head")
    else:
        out["output.weight"] = _to_numpy(weight(net.lm_head))

    # A state_dict entry no read weight accounts for (an auxiliary head, a
    # logit_scale, a bias) has no GGUF slot: refuse it, naming it, before anything is written.
    unread = _unread_state_keys(net, read)
    if unread:
        raise TypeError(
            f"GGUF export has no tensor slot for {', '.join(unread)}, so the file would silently drop "
            f"{'it' if len(unread) == 1 else 'them'}. Remove {'it' if len(unread) == 1 else 'them'} from the "
            "network, or export a model whose state_dict holds only the TransformerNN's own weights."
        )

    return out


def _feed_forward_width(tensors: dict[str, np.ndarray], n_blocks: int, owner: str) -> int:
    """The one feed-forward width of the blocks in ``tensors``, the output of :func:`map_tensors`.

    Each block's width is the row count of its stored ``blk.<i>.ffn_gate.weight``, not the layer's
    ``out_features``, which goes stale when a block is resized by assigning narrower weight Parameters.
    The metadata of a GGUF file (and of a Hugging Face Llama checkpoint) holds one width for every
    block, so blocks that differ are refused (FIX-196).

    Raises:
        ValueError: when the blocks' widths differ; the message, prefixed with ``owner``, names each
            width and its blocks in the order of their first block.
    """
    blocks_by_width: dict[int, list[str]] = {}
    for i in range(n_blocks):
        blocks_by_width.setdefault(int(tensors[f"blk.{i}.ffn_gate.weight"].shape[0]), []).append(f"blocks.{i}")
    if len(blocks_by_width) > 1:
        found = "; ".join(f"{width} in {', '.join(blocks)}" for width, blocks in blocks_by_width.items())
        raise ValueError(
            f"{owner}: the blocks' feed-forward widths differ ({found}). GGUF stores one feed_forward_length "
            "for every block, so the file would contradict its tensors; export a network whose blocks share one "
            "width. Nothing was written."
        )
    (width,) = blocks_by_width
    return width


def _unread_state_keys(net: torch.nn.Module, read: set[str]) -> list[str]:
    """The ``net.state_dict()`` keys that no module in ``read`` accounts for: a
    read module's ``weight`` key, or, when that weight is parametrized, the keys
    of its parametrization."""

    def accounted_for(key: str) -> bool:
        return any(key == f"{path}.weight" or key.startswith(f"{path}.parametrizations.weight.") for path in read)

    return [key for key in net.state_dict() if not accounted_for(key)]
