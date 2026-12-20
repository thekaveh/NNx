"""Export a ``TransformerNN`` as a Hugging Face Llama checkpoint (FEAT-174).

``TransformerNN`` computes what ``transformers.LlamaForCausalLM`` computes
(pre-norm RMSNorm blocks, rotary attention, a SwiGLU feed-forward, an
RMSNorm before the head) with one difference in layout: NNx rotates
*consecutive* pairs of each head's query/key channels, ``(0, 1), (2, 3), ...``,
while Hugging Face's Llama rotates the two *halves*, ``(0, D/2), (1, D/2+1), ...``.
Reordering the query and key output rows of each head (even rows first,
then odd rows) makes the two computations identical; the value, output
and feed-forward weights are copied unchanged.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from nnx import _atomic_io
from nnx._optional import require
from nnx.interop.gguf.tensor_name_map import _feed_forward_width, map_tensors

if TYPE_CHECKING:
    from nnx.nn.net.transformer_nn import TransformerNN
    from nnx.nn.params.nn_tokenizer_params import NNTokenizerParams

SUPPORTED_DTYPES: tuple[str, ...] = ("float32", "float16", "bfloat16")
_TORCH_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
# RMSNorm's epsilon in nnx.nn.net.transformer_layers (pinned by #261).
_RMS_NORM_EPS = 1e-6
# The special tokens nnx's train_bpe registers, by Hugging Face role.
_SPECIAL_TOKENS = {"bos_token": "<bos>", "eos_token": "<eos>", "unk_token": "<unk>", "pad_token": "<pad>"}
# config.json moves into place last: a directory without it is not a loadable checkpoint.
_MOVE_ORDER = {"config.json": 1}


def _rotate_half_rows(weight: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Reorder each head's query/key rows from consecutive-pair to rotate-half RoPE."""
    out_features, in_features = weight.shape
    head_dim = out_features // n_heads
    return weight.reshape(n_heads, head_dim // 2, 2, in_features).transpose(1, 2).reshape(out_features, in_features)


def write_hf_llama(
    transformer_nn: TransformerNN,
    tokenizer: NNTokenizerParams,
    out_dir: str | os.PathLike,
    *,
    dtype: str = "float32",
) -> str:
    """Write a TransformerNN + tokenizer as a Hugging Face ``LlamaForCausalLM`` directory.

    The files are written into a hidden ``.nnx-hf-llama-*`` directory inside
    ``out_dir`` and move in only once all are written, ``config.json`` last;
    each is flushed to stable storage before its rename, and ``out_dir``
    after the last one. Staging inside ``out_dir`` keeps every rename on one
    filesystem, so ``out_dir`` can be a mount point, and only ``out_dir``
    itself needs to be writable. A failure while writing leaves the previous
    export intact, and no directory when this call created ``out_dir``; one
    while moving files in can leave files of both exports. An export killed
    part-way can leave the hidden ``.nnx-hf-llama-*`` directory inside
    ``out_dir``; remove it before uploading the directory.

    Args:
        transformer_nn: the network. Its query/key rows are reordered for
            Hugging Face's rotate-half RoPE; every other weight is copied.
        tokenizer: an ``NNTokenizerParams`` (or a ``tokenizers.Tokenizer``)
            with at most ``vocab_size`` tokens. ``<bos>``, ``<eos>``,
            ``<unk>`` and ``<pad>`` become the special tokens when present.
        out_dir: the checkpoint directory. Existing files of the same names
            are replaced and keep their permission bits; other files are
            kept. New files get the mode a plain ``open(path, "w")`` gives.
        dtype: ``"float32"``, ``"float16"`` or ``"bfloat16"`` weights.

    Returns:
        The absolute path of the directory.

    Raises:
        TypeError: ``transformer_nn`` is not a ``TransformerNN``, or
            ``map_tensors`` refuses it (the message wraps its reason): among
            its refusals, a network whose number of blocks differs from
            ``NNTransformerParams.n_layers``.
        ValueError: an unknown ``dtype``; a ``TransformerNN`` option this
            format cannot express (this error is also a ``TypeError``, the
            type ``write_gguf`` documented for it); blocks whose feed-forward
            widths differ (``config.json`` holds one ``intermediate_size``
            for every block); a tokenizer larger than ``vocab_size``.
        ImportError: ``safetensors`` is missing (the ``hub`` extra).
        OSError: one of the files' paths in ``out_dir`` holds a directory,
            FIFO, socket or device (or a symlink to one); no file moves in.
            A symlink to a regular file there is replaced, never written
            through.
        Nothing is written on any refusal.
    """
    from nnx.nn.net.transformer_nn import TransformerNN
    from nnx.nn.params.nn_transformer_params import UnsupportedOptionError, _unsupported_options

    if not isinstance(transformer_nn, TransformerNN):
        raise TypeError(f"write_hf_llama exports a TransformerNN, got {type(transformer_nn).__name__}.")
    if dtype not in _TORCH_DTYPES:
        raise ValueError(f"write_hf_llama dtype must be one of {', '.join(SUPPORTED_DTYPES)}, got {dtype!r}.")
    # The options a Llama checkpoint carries are listed in _OPTION_SUPPORT; any other is refused (FIX-204).
    off = [f"{name}={value!r}" for name, value in _unsupported_options(transformer_nn.params, "hf_llama").items()]
    if off:
        raise UnsupportedOptionError(
            f"write_hf_llama cannot express NNTransformerParams({', '.join(off)}) in a Hugging Face Llama "
            "checkpoint; export a TransformerNN that leaves these options at their defaults."
        )
    safetensors_torch = require("safetensors.torch", "write_hf_llama")

    params = transformer_nn.params
    assert params.n_heads is not None, "TransformerNN params must have n_heads set"
    n_heads = params.n_heads
    kv_heads = params.kv_heads  # n_kv_heads under grouped-query attention, else n_heads (FEAT-171)
    head_dim = params.d_model // n_heads
    try:
        gguf_tensors = map_tensors(transformer_nn)
    except TypeError as error:
        raise TypeError(
            f"write_hf_llama reads the weights the way write_gguf does and refuses the same networks: {error}"
        ) from error
    # config.json holds one intermediate_size for every block: the width of the tensors that are written, and a
    # refusal when the blocks differ, as write_gguf refuses them (FIX-215).
    intermediate_size = _feed_forward_width(gguf_tensors, len(transformer_nn.blocks), "write_hf_llama")
    tk: Any = getattr(tokenizer, "tokenizer", tokenizer)  # the tokenizers.Tokenizer inside NNTokenizerParams
    vocab = tk.get_vocab()
    if tk.get_vocab_size() > params.vocab_size:
        raise ValueError(
            f"write_hf_llama: the tokenizer has {tk.get_vocab_size()} tokens but the network's vocab_size is "
            f"{params.vocab_size}, so some token ids have no embedding row; export the tokenizer the network "
            "was trained with."
        )
    special_ids = {role: vocab[token] for role, token in _SPECIAL_TOKENS.items() if token in vocab}

    target = _TORCH_DTYPES[dtype]

    def tensor(name: str) -> torch.Tensor:
        return torch.from_numpy(gguf_tensors[name]).to(target).contiguous()

    state: dict[str, torch.Tensor] = {"model.embed_tokens.weight": tensor("token_embd.weight")}
    for i in range(params.n_layers):
        prefix = f"model.layers.{i}"
        state[f"{prefix}.input_layernorm.weight"] = tensor(f"blk.{i}.attn_norm.weight")
        state[f"{prefix}.self_attn.q_proj.weight"] = _rotate_half_rows(tensor(f"blk.{i}.attn_q.weight"), n_heads)
        state[f"{prefix}.self_attn.k_proj.weight"] = _rotate_half_rows(tensor(f"blk.{i}.attn_k.weight"), kv_heads)
        state[f"{prefix}.self_attn.v_proj.weight"] = tensor(f"blk.{i}.attn_v.weight")
        state[f"{prefix}.self_attn.o_proj.weight"] = tensor(f"blk.{i}.attn_output.weight")
        state[f"{prefix}.post_attention_layernorm.weight"] = tensor(f"blk.{i}.ffn_norm.weight")
        state[f"{prefix}.mlp.gate_proj.weight"] = tensor(f"blk.{i}.ffn_gate.weight")
        state[f"{prefix}.mlp.up_proj.weight"] = tensor(f"blk.{i}.ffn_up.weight")
        state[f"{prefix}.mlp.down_proj.weight"] = tensor(f"blk.{i}.ffn_down.weight")
    state["model.norm.weight"] = tensor("output_norm.weight")
    if not params.tie_embeddings:
        state["lm_head.weight"] = tensor("output.weight")

    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": params.vocab_size,
        "hidden_size": params.d_model,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": params.n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "max_position_embeddings": params.max_seq_len,
        "rms_norm_eps": _RMS_NORM_EPS,
        # transformers 5 reads rope_parameters; transformers 4 and vLLM read rope_theta.
        "rope_theta": float(params.rope_base),
        "rope_parameters": {"rope_type": "default", "rope_theta": float(params.rope_base)},
        "tie_word_embeddings": bool(params.tie_embeddings),
        "attention_bias": False,
        "mlp_bias": False,
        "attention_dropout": float(params.attn_dropout),
        "initializer_range": 0.02,
        "use_cache": True,
        # transformers 5 reads dtype; transformers 4 reads torch_dtype.
        "torch_dtype": dtype,
        "dtype": dtype,
        "bos_token_id": special_ids.get("bos_token"),
        "eos_token_id": special_ids.get("eos_token"),
        "pad_token_id": special_ids.get("pad_token"),
    }
    generation_config = {
        "bos_token_id": special_ids.get("bos_token"),
        "eos_token_id": special_ids.get("eos_token"),
        "pad_token_id": special_ids.get("pad_token"),
    }
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": params.max_seq_len,
        **{role: token for role, token in _SPECIAL_TOKENS.items() if token in vocab},
    }

    target_dir = Path(out_dir).expanduser().resolve()
    created = not target_dir.exists()
    target_dir.mkdir(parents=True, exist_ok=True)
    # Staged inside the target, not beside it: every rename stays on one filesystem (the target can be a mount
    # point) and only the target needs to be writable (FIX-213).
    staging = tempfile.mkdtemp(prefix=".nnx-hf-llama-", dir=str(target_dir))
    complete = False
    try:
        weights = os.path.join(staging, "model.safetensors")
        with open(weights, "xb"):  # created as a plain write creates a file: the umask in force now applies
            pass
        plain_mode = stat.S_IMODE(os.stat(weights).st_mode)
        safetensors_torch.save_file(state, weights, metadata={"format": "pt"})
        os.chmod(weights, plain_mode)  # safetensors renames its own 0600 temporary file over it
        Path(staging, "tokenizer.json").write_text(tk.to_str(pretty=True), encoding="utf-8")
        for name, payload in (
            ("tokenizer_config.json", tokenizer_config),
            ("generation_config.json", generation_config),
            ("config.json", config),
        ):
            Path(staging, name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for name in os.listdir(staging):  # every destination before the first move (FIX-225)
            _atomic_io.refuse_non_regular(target_dir / name)
        for name in sorted(os.listdir(staging), key=lambda produced: _MOVE_ORDER.get(produced, 0)):
            # Flushed, given the permission bits of the file it replaces, then renamed (FIX-183).
            _atomic_io.commit_partial(os.path.join(staging, name), str(target_dir / name))
        _atomic_io.fsync_directory(str(target_dir))
        complete = True
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if created and not complete:
            # A failed first export leaves no directory behind. rmdir removes only an empty one, so files that
            # had already moved in stay.
            with contextlib.suppress(OSError):
                target_dir.rmdir()
    return str(target_dir)
