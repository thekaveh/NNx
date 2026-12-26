"""Round-trip tests for ``nnx.interop.gguf.write_gguf``.

Covers:
  * Writing a tiny TransformerNN at F16 produces a file readable by
    ``gguf.GGUFReader``, and the tensor shapes round-trip cleanly.
  * The tensor naming convention matches llama.cpp expectations
    (``token_embd.weight`` / ``blk.{i}.attn_q.weight`` / etc.).
  * The fused-QKV split produces three distinct tensors whose
    concatenation equals the original ``w_qkv`` weight (otherwise we
    silently broke attention on the reader side).
  * Sub-F16 quantization raises a clean error pointing at the
    llama-quantize install path.
  * The architecture metadata + model dims round-trip.
  * Tied embeddings cause the LM head to be omitted (file size win).
  * BF16 round-trips.
  * The hard ``gguf``-missing path raises ImportError with install text.

The gate: skipif when the optional ``gguf`` dep is missing, so this
test file is harmless on a minimal install.
"""

from __future__ import annotations

import importlib.util
import os
import re
from typing import Any

import pytest

from nnx.nn.net.transformer_nn import TransformerNN
from nnx.nn.params.nn_transformer_params import NNTransformerParams

_HAS_GGUF = importlib.util.find_spec("gguf") is not None
_HAS_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None

pytestmark = pytest.mark.skipif(
    not _HAS_GGUF,
    reason="`gguf` package not installed (optional dep: nnx[gguf-write])",
)


def _tiny_transformer() -> TransformerNN:
    """A 2-layer, 32-dim, vocab=64 transformer — small enough to be
    instant, large enough to exercise every tensor in the name map."""
    params = NNTransformerParams(
        input_dim=64,
        output_dim=64,
        dropout_prob=0.0,
        vocab_size=64,
        n_layers=2,
        n_heads=4,
        d_model=32,
        ffn_mult=4,
        max_seq_len=16,
    )
    return TransformerNN(params=params)


def _tiny_tokenizer(tmp_path):
    """A trained BPE tokenizer on a tiny corpus. Real-enough that the
    GGUF write path exercises the merge-list extraction."""
    if not _HAS_TOKENIZERS:
        pytest.skip("`tokenizers` not installed")
    from nnx.nn.params.nn_tokenizer_params import NNTokenizerParams, train_bpe

    corpus = ["hello world", "the cat sat", "once upon a time"] * 20
    tk = train_bpe(texts=corpus, vocab_size=64, special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"])
    return NNTokenizerParams.of(tokenizer=tk, path=str(tmp_path / "tokenizer.json"))


# -------------------- tensor name map --------------------


def test_tensor_name_map_emits_expected_keys():
    """The tensor map's keyset is the contract with llama.cpp readers —
    pin it down."""
    from nnx.interop.gguf.tensor_name_map import map_tensors

    net = _tiny_transformer()
    tensors = map_tensors(net)
    # The full expected set for a 2-layer, tie_embeddings=True model.
    expected = {
        "token_embd.weight",
        "output_norm.weight",
        *{
            f"blk.{i}.{name}"
            for i in range(2)
            for name in (
                "attn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_norm.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            )
        },
    }
    assert set(tensors.keys()) == expected, set(tensors.keys()) - expected


@pytest.mark.parametrize("adapter", ["lora", "ia3", "prefix"])
def test_tensor_name_map_refuses_a_peft_adapted_network(adapter):
    """GGUF stores plain weights: a wrapped projection has no weight of its
    own (it raised AttributeError), and a prefix tuner's prefix has no GGUF
    slot (it was silently dropped). Both are refused with a hint."""
    from nnx.interop.gguf.tensor_name_map import map_tensors
    from nnx.peft import PrefixTuner, apply_ia3_to, apply_lora_to

    net = _tiny_transformer()
    if adapter == "lora":
        apply_lora_to(net, "blocks.*.attn.w_qkv", r=2)
    elif adapter == "ia3":
        apply_ia3_to(net, "blocks.*.attn.w_qkv")
    else:
        PrefixTuner(net, n_prefix=2)
    with pytest.raises(TypeError, match="PEFT adapter"):
        map_tensors(net)


def test_tensor_name_map_omits_output_weight_when_tied():
    """tie_embeddings=True (the NNx default) means llama.cpp re-uses
    token_embd.weight — no separate output.weight in the file."""
    from nnx.interop.gguf.tensor_name_map import map_tensors

    net = _tiny_transformer()
    assert net.params.tie_embeddings is True  # defensive
    tensors = map_tensors(net)
    assert "output.weight" not in tensors


def test_tensor_name_map_emits_output_weight_when_untied():
    from nnx.interop.gguf.tensor_name_map import map_tensors

    params = NNTransformerParams(
        input_dim=64,
        output_dim=64,
        dropout_prob=0.0,
        vocab_size=64,
        n_layers=1,
        n_heads=4,
        d_model=32,
        ffn_mult=4,
        max_seq_len=16,
        tie_embeddings=False,
    )
    net = TransformerNN(params=params)
    tensors = map_tensors(net)
    assert "output.weight" in tensors


def test_qkv_split_is_correct():
    """The fused QKV unpack must produce three tensors whose row-wise
    concatenation equals the original. Off-by-one here silently corrupts
    attention on the reader side — pin it down with a numerical check."""
    import numpy as np

    from nnx.interop.gguf.tensor_name_map import map_tensors

    net = _tiny_transformer()
    tensors = map_tensors(net)
    d_model = net.params.d_model
    q = tensors["blk.0.attn_q.weight"]
    k = tensors["blk.0.attn_k.weight"]
    v = tensors["blk.0.attn_v.weight"]
    assert q.shape == (d_model, d_model)
    assert k.shape == (d_model, d_model)
    assert v.shape == (d_model, d_model)
    original = net.blocks[0].attn.w_qkv.weight.detach().cpu().numpy()
    reconstructed = np.concatenate([q, k, v], axis=0)
    assert np.array_equal(reconstructed, original)


# -------------------- writer round-trip --------------------


def test_write_gguf_round_trip_f16(tmp_path):
    """Write a tiny TransformerNN at F16, read it back via GGUFReader,
    verify shapes AND tensor values round-trip. This proves a generic
    GGUF parser can inspect the container and that the bytes are the
    model's actual weights, not runtime architecture compatibility."""
    import gguf
    import numpy as np

    net = _tiny_transformer()
    tok = _tiny_tokenizer(tmp_path)
    out_path = tmp_path / "model.gguf"

    from nnx.interop.gguf import write_gguf

    write_gguf(net, tok, out_path)
    assert out_path.exists()
    assert out_path.stat().st_size > 0

    reader = gguf.GGUFReader(str(out_path))
    # All tensors round-trip with the same shapes.
    from nnx.interop.gguf.tensor_name_map import map_tensors

    expected = map_tensors(net)
    for t in reader.tensors:
        # GGUFReader stores shapes in (..., last-dim) row-major; the
        # NNx side built numpy arrays from torch tensors which also are
        # row-major. Match on shape directly.
        assert t.name in expected, t.name
        expected_shape = expected[t.name].shape
        # ``t.shape`` is a numpy array; convert and reverse — GGUF
        # stores dims in reverse order in the on-disk header.
        observed_shape = tuple(int(x) for x in reversed(list(t.shape)))
        assert observed_shape == expected_shape, (t.name, observed_shape, expected_shape)
        # Values must survive the F16 write+read, not just the shapes. The
        # on-disk buffer is the same row-major order as the source numpy
        # array, so compare flattened with the F16-rounded reference
        # (exact, since write_gguf casts to F16 the same way).
        observed = t.data.astype(np.float32).flatten()
        reference = expected[t.name]
        if reference.ndim > 1:  # norms and other vectors are written as F32 (#1223)
            reference = reference.astype(np.float16)
        assert np.array_equal(observed, reference.astype(np.float32).flatten()), t.name


def test_write_gguf_emits_architecture_metadata(tmp_path):
    """The architecture + dim metadata must be in the file; a reader
    needs every key to reconstruct the model shape without external
    config."""
    import gguf

    net = _tiny_transformer()
    tok = _tiny_tokenizer(tmp_path)
    out_path = tmp_path / "model.gguf"

    from nnx.interop.gguf import write_gguf

    write_gguf(net, tok, out_path, architecture="nnx_transformer")
    reader = gguf.GGUFReader(str(out_path))

    # ReaderField exposes a ``contents()`` helper that returns the
    # native-typed value (str for strings, int for uint32, ...). It's
    # the right knob for "give me the scalar a writer pushed in here."
    assert reader.get_field("general.architecture").contents() == "nnx_transformer"
    assert reader.get_field("nnx_transformer.context_length").contents() == net.params.max_seq_len
    assert reader.get_field("nnx_transformer.block_count").contents() == net.params.n_layers
    assert reader.get_field("nnx_transformer.embedding_length").contents() == net.params.d_model
    assert reader.get_field("nnx_transformer.attention.head_count").contents() == net.params.n_heads


def test_write_gguf_emits_tokenizer_vocab(tmp_path):
    """The vocab list + merges + special-token ids must round-trip."""
    import gguf

    net = _tiny_transformer()
    tok = _tiny_tokenizer(tmp_path)
    out_path = tmp_path / "model.gguf"

    from nnx.interop.gguf import write_gguf

    write_gguf(net, tok, out_path)
    reader = gguf.GGUFReader(str(out_path))

    # tokenizer.ggml.tokens — array field. The reader exposes it as a
    # ReaderField with one entry per token.
    tokens_field = reader.get_field("tokenizer.ggml.tokens")
    assert tokens_field is not None
    # Length matches the tokenizer's vocab.
    assert len(tokens_field.data) == tok.vocab_size, (len(tokens_field.data), tok.vocab_size)


def test_write_gguf_subq8_raises_with_install_hint(tmp_path):
    """A quantization below F16 must raise ImportError pointing at the
    llama-quantize binary. The error message is the user-facing
    contract — assert the install path is in there."""
    net = _tiny_transformer()
    tok = _tiny_tokenizer(tmp_path)
    out_path = tmp_path / "model.gguf"

    from nnx.interop.gguf import write_gguf

    with pytest.raises(ImportError, match="llama-quantize"):
        write_gguf(net, tok, out_path, quantization="Q4_K_M")


def test_write_gguf_unknown_quantization_raises(tmp_path):
    net = _tiny_transformer()
    tok = _tiny_tokenizer(tmp_path)
    out_path = tmp_path / "model.gguf"

    from nnx.interop.gguf import write_gguf

    with pytest.raises(ValueError, match="Unknown quantization"):
        write_gguf(net, tok, out_path, quantization="not_a_real_label")


def test_write_gguf_bf16_round_trip(tmp_path):
    """BF16 takes a different code path than F16 (numpy doesn't have
    bfloat16). Smoke-test it round-trips."""
    import gguf

    net = _tiny_transformer()
    tok = _tiny_tokenizer(tmp_path)
    out_path = tmp_path / "model.gguf"

    from nnx.interop.gguf import write_gguf

    write_gguf(net, tok, out_path, quantization="BF16")
    reader = gguf.GGUFReader(str(out_path))
    # Verify the file-type kv records BF16.
    ft_value = reader.get_field("general.file_type").contents()
    # MOSTLY_BF16 in the GGUF spec; cross-check via the upstream enum.
    assert ft_value == int(gguf.LlamaFileType.MOSTLY_BF16)


# -------------------- export_ollama_modelfile --------------------


def test_the_feed_forward_length_is_read_from_the_network(tmp_path):
    """FEAT-123: the metadata width is the network's own, a hand-resized
    feed-forward layer included (today's formula would give 85)."""
    import gguf
    from torch import nn

    from nnx.interop.gguf import write_gguf

    net = _tiny_transformer()  # d_model 32, ffn_mult 4: SwiGLU width int(2 * 4 * 32 / 3) == 85
    for block in net.blocks:
        block.ffn.w1 = nn.Linear(32, 64, bias=False)
        block.ffn.w3 = nn.Linear(32, 64, bias=False)
        block.ffn.w2 = nn.Linear(64, 32, bias=False)
    out_path = tmp_path / "resized.gguf"
    write_gguf(net, _tiny_tokenizer(tmp_path), out_path, quantization="F32")
    field = gguf.GGUFReader(str(out_path)).get_field("nnx_transformer.feed_forward_length")
    assert field.contents() == 64


def test_blocks_with_different_feed_forward_widths_are_refused(tmp_path):
    """FIX-196: GGUF's feed_forward_length holds one width, so a network whose
    blocks differ is refused before anything is written."""
    from torch import nn

    from nnx.interop.gguf import write_gguf

    net = _tiny_transformer()  # 2 blocks of SwiGLU width 85
    block = net.blocks[1]
    block.ffn.w1 = nn.Linear(32, 64, bias=False)
    block.ffn.w3 = nn.Linear(32, 64, bias=False)
    block.ffn.w2 = nn.Linear(64, 32, bias=False)
    with pytest.raises(ValueError) as caught:
        write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "out" / "resized.gguf", quantization="F32")
    assert str(caught.value) == (
        "write_gguf: the blocks' feed-forward widths differ (85 in blocks.0; 64 in blocks.1). GGUF stores one "
        "feed_forward_length for every block, so the file would contradict its tensors; export a network whose "
        "blocks share one width. Nothing was written."
    )
    assert not (tmp_path / "out").exists()


def test_a_network_whose_block_count_differs_from_n_layers_is_refused(tmp_path):
    """FIX-215: write_gguf records block_count from NNTransformerParams.n_layers and reads the tensors from
    net.blocks. After a block was deleted by hand it wrote block_count = 3 beside two blocks' tensors, a file
    llama.cpp cannot load. The network is refused before anything is written."""
    import torch

    from nnx.interop.gguf import write_gguf
    from nnx.interop.gguf.tensor_name_map import map_tensors

    params = NNTransformerParams(
        input_dim=64, output_dim=64, dropout_prob=0.0, vocab_size=64, n_layers=3, n_heads=4, d_model=32, max_seq_len=16
    )
    net = TransformerNN(params=params).eval()
    del net.blocks[1]
    assert tuple(net(torch.randint(4, 64, (1, 6))).shape) == (1, 6, 64)  # the forward runs on the 2 blocks left
    refusal = (
        r"^GGUF export writes block_count from NNTransformerParams\.n_layers=3, but the network has 2 blocks; "
        r"export a TransformerNN whose blocks match its params\.$"
    )
    with pytest.raises(TypeError, match=refusal):
        map_tensors(net)
    with pytest.raises(TypeError, match=refusal):
        write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "out" / "m.gguf", quantization="F32")
    assert not (tmp_path / "out").exists()


def _resize_ffn_by_assigning_weights(block, width: int) -> None:
    """Drop feed-forward hidden units the usual way: assign narrower weight
    Parameters. The layers' ``out_features`` / ``in_features`` keep the old width."""
    from torch import nn

    ffn = block.ffn
    ffn.w1.weight = nn.Parameter(ffn.w1.weight.detach()[:width].clone())
    ffn.w3.weight = nn.Parameter(ffn.w3.weight.detach()[:width].clone())
    ffn.w2.weight = nn.Parameter(ffn.w2.weight.detach()[:, :width].clone())


def test_blocks_resized_by_assigning_weights_are_refused(tmp_path):
    """FIX-196 amendment: the width is read from the tensors written, so a block
    resized by assigning narrower weights (``out_features`` still 85) is refused."""
    import torch

    from nnx.interop.gguf import write_gguf

    net = _tiny_transformer()  # 2 blocks of SwiGLU width 85
    _resize_ffn_by_assigning_weights(net.blocks[1], 64)
    assert net.blocks[1].ffn.w1.out_features == 85
    assert net(torch.zeros(1, 6, dtype=torch.long)).shape == (1, 6, 64)  # the resized net still runs
    with pytest.raises(ValueError, match=r"feed-forward widths differ \(85 in blocks\.0; 64 in blocks\.1\)"):
        write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "out" / "resized.gguf", quantization="F32")
    assert not (tmp_path / "out").exists()


def test_the_feed_forward_length_is_the_stored_tensors_width(tmp_path):
    """FIX-196 amendment: every block resized by assigning narrower weights is
    written with the stored tensors' width, not the stale ``out_features``."""
    import gguf

    from nnx.interop.gguf import write_gguf

    net = _tiny_transformer()
    for block in net.blocks:
        _resize_ffn_by_assigning_weights(block, 64)
    out_path = tmp_path / "resized.gguf"
    write_gguf(net, _tiny_tokenizer(tmp_path), out_path, quantization="F32")
    field = gguf.GGUFReader(str(out_path)).get_field("nnx_transformer.feed_forward_length")
    assert field.contents() == 64


def test_export_ollama_modelfile_emits_gguf_and_modelfile(tmp_path):
    from nnx.interop import export_ollama_modelfile

    net = _tiny_transformer()
    tok = _tiny_tokenizer(tmp_path)
    out_dir = tmp_path / "bundle"

    mf_path = export_ollama_modelfile(
        net,
        tok,
        out_dir,
        system="You are a helpful assistant.",
        parameters={"temperature": 0.8, "top_k": 40},
    )
    # Both artifacts present.
    assert (out_dir / "model.gguf").exists()
    assert (out_dir / "Modelfile").exists()
    # The returned path is the Modelfile.
    assert str(mf_path) == str(out_dir / "Modelfile")
    import os
    import stat

    if os.name != "nt":  # the Modelfile keeps the mode a plain write gives, not mkstemp's 0600
        reference = tmp_path / "reference.txt"
        reference.write_text("x", encoding="utf-8")
        assert stat.S_IMODE((out_dir / "Modelfile").stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)

    text = (out_dir / "Modelfile").read_text()
    # The FROM line is required by Modelfile syntax. Runtime architecture
    # support is explicitly outside this bundle-structure test.
    assert text.startswith("FROM ./model.gguf"), text
    assert "PARAMETER temperature 0.8" in text
    assert "PARAMETER top_k 40" in text
    assert 'SYSTEM """You are a helpful assistant."""' in text


def test_export_ollama_modelfile_with_list_parameter_emits_repeated_lines(tmp_path):
    """`stop` is a list parameter — Ollama expects one PARAMETER stop
    line per stop string."""
    from nnx.interop import export_ollama_modelfile

    net = _tiny_transformer()
    tok = _tiny_tokenizer(tmp_path)
    out_dir = tmp_path / "bundle"

    export_ollama_modelfile(
        net,
        tok,
        out_dir,
        parameters={"stop": ["<eos>", "<unk>"]},
    )
    text = (out_dir / "Modelfile").read_text()
    assert "PARAMETER stop <eos>" in text
    assert "PARAMETER stop <unk>" in text


def test_export_ollama_modelfile_with_template(tmp_path):
    from nnx.interop import export_ollama_modelfile

    net = _tiny_transformer()
    tok = _tiny_tokenizer(tmp_path)
    out_dir = tmp_path / "bundle"

    template = "{{ .System }}\nUser: {{ .Prompt }}\nAssistant:"
    export_ollama_modelfile(net, tok, out_dir, template=template)
    text = (out_dir / "Modelfile").read_text()
    assert f'TEMPLATE """{template}"""' in text


def test_export_ollama_modelfile_minimal_no_system_no_params(tmp_path):
    """With no extras, the generated Modelfile contains only FROM."""
    from nnx.interop import export_ollama_modelfile

    net = _tiny_transformer()
    tok = _tiny_tokenizer(tmp_path)
    out_dir = tmp_path / "bundle"

    export_ollama_modelfile(net, tok, out_dir)
    text = (out_dir / "Modelfile").read_text()
    # Just the FROM line + trailing newline.
    assert text == "FROM ./model.gguf\n", repr(text)


def test_export_ollama_modelfile_writes_utf8_for_non_ascii_system(tmp_path):
    """Regression: `Path.write_text` was missing `encoding="utf-8"`, so
    a SYSTEM prompt with non-ASCII content (Asian-language fine-tune,
    emoji prompt) silently mojibake-encoded on Windows pre-PEP-686
    (locale-default = cp1252). Round-trip as bytes + utf-8 decode to
    catch any locale-default regression even on Linux/macOS runners."""
    from nnx.interop import export_ollama_modelfile

    net = _tiny_transformer()
    tok = _tiny_tokenizer(tmp_path)
    out_dir = tmp_path / "bundle"

    # Mix of Japanese, accented Latin, and an emoji — every one of these
    # would corrupt under cp1252 / latin-1 / ascii encoders.
    non_ascii_system = "あなたは親切なアシスタントです。Café ☕"

    export_ollama_modelfile(net, tok, out_dir, system=non_ascii_system)

    # Decode as utf-8 from raw bytes; if the file was written with the
    # locale-default encoder on a non-utf-8 platform, this would either
    # raise UnicodeDecodeError or read mojibake.
    raw = (out_dir / "Modelfile").read_bytes()
    text = raw.decode("utf-8")
    assert non_ascii_system in text, "non-ASCII SYSTEM content did not round-trip as utf-8"


def test_export_ollama_modelfile_rejects_injection_shaped_inputs(tmp_path):
    """Modelfiles are line/token-delimited: an embedded triple-quote
    terminates a SYSTEM/TEMPLATE block early and a newline in a
    parameter value injects whole directives — the boundary must reject
    these BEFORE the expensive GGUF write (so the model args are never
    touched on the failure path)."""
    import pytest

    from nnx.interop import export_ollama_modelfile

    with pytest.raises(ValueError, match="triple-quote"):
        export_ollama_modelfile(None, None, str(tmp_path / "a"), system='x"""y')
    with pytest.raises(ValueError, match="whitespace"):
        export_ollama_modelfile(None, None, str(tmp_path / "b"), parameters={"bad key": 1})
    with pytest.raises(ValueError, match="newlines"):
        export_ollama_modelfile(None, None, str(tmp_path / "c"), parameters={"stop": "a\nFROM /etc/x"})


@pytest.mark.parametrize(
    "parameters",
    [
        {"unknown": 1},
        {"top_k": 1.5},
        {"top_k": True},
        {"temperature": True},
        {"temperature": float("nan")},
        {"top_p": float("inf")},
        {"num_ctx": [4096]},
        {"stop": 42},
        {"stop": ["valid", 42]},
        {"stop": "nul\0byte"},
        {"stop": "carriage\rreturn"},
    ],
)
def test_export_ollama_modelfile_rejects_invalid_parameter_contracts(tmp_path, parameters):
    from nnx.interop import export_ollama_modelfile

    with pytest.raises((TypeError, ValueError), match="parameter"):
        export_ollama_modelfile(None, None, str(tmp_path / "invalid"), parameters=parameters)


def test_export_ollama_modelfile_accepts_every_documented_parameter(tmp_path):
    from nnx.interop import export_ollama_modelfile

    net = _tiny_transformer()
    tok = _tiny_tokenizer(tmp_path)
    out_dir = tmp_path / "bundle"
    parameters = {
        "num_ctx": 4096,
        "repeat_last_n": 64,
        "seed": 7,
        "num_predict": 128,
        "draft_num_predict": 16,
        "top_k": 40,
        "repeat_penalty": 1.1,
        "temperature": 0.8,
        "top_p": 0.9,
        "min_p": 0.05,
        "stop": ["<eos>", "<end>"],
    }

    export_ollama_modelfile(net, tok, out_dir, parameters=parameters)
    text = (out_dir / "Modelfile").read_text(encoding="utf-8")
    for name, value in parameters.items():
        values = value if isinstance(value, list) else [value]
        for item in values:
            assert f"PARAMETER {name} {item}" in text


def test_write_gguf_creates_parent_directories(tmp_path):
    """write_gguf("out/model.gguf") from a fresh cwd previously raised
    FileNotFoundError — the ollama exporter mkdirs, the raw writer
    didn't."""
    from nnx.interop.gguf import write_gguf

    net = _tiny_transformer()
    tokenizer = _tiny_tokenizer(tmp_path)
    nested = tmp_path / "deep" / "nested" / "model.gguf"
    out = write_gguf(net, tokenizer, nested)
    assert nested.exists()
    assert out == str(nested)


def test_tensor_name_map_upcasts_bf16_weights_to_float32():
    """numpy has no bfloat16: a bf16-resident net maps to exact float32
    arrays instead of raising in .numpy()."""
    import numpy as np
    import torch

    from nnx.interop.gguf.tensor_name_map import map_tensors

    net = _tiny_transformer().to(torch.bfloat16)
    tensors = map_tensors(net)
    assert all(arr.dtype == np.float32 for arr in tensors.values())
    assert np.array_equal(tensors["token_embd.weight"], net.tok_embed.weight.detach().float().numpy())


def test_a_huge_integer_float_parameter_is_a_type_error():
    """10**400 cannot become a float: refused as a non-finite number, not
    an uncaught OverflowError."""
    from nnx.interop.ollama import _validate_modelfile_inputs

    with pytest.raises(TypeError, match="requires a finite number"):
        _validate_modelfile_inputs("", None, {"temperature": 10**400})


@pytest.mark.parametrize(
    ("label", "error", "match"), [("F8", ValueError, "F8"), ("Q4_K_M", ImportError, "llama-quantize")]
)
def test_the_quantization_label_is_judged_before_gguf_is_required(monkeypatch, label, error, match):
    """Without gguf installed, a misspelled label is still a ValueError and a
    sub-F16 one still gets the two-step llama-quantize guidance."""
    import sys

    from nnx.interop.gguf.writer import write_gguf

    monkeypatch.setitem(sys.modules, "gguf", None)
    with pytest.raises(error, match=match):
        write_gguf(_tiny_transformer(), None, "out.gguf", quantization=label)  # type: ignore[arg-type]


@pytest.mark.parametrize("writer", ["write_gguf", "write_hf_llama"])
@pytest.mark.parametrize("tied", [True, False])
def test_an_int8_quantized_net_is_refused_naming_its_layers(tmp_path, writer, tied):
    """A quantize_int8 projection is still an nn.Linear, but its weight is a
    torchao tensor: export failed inside torch without naming the layer."""
    quantization = pytest.importorskip("torchao.quantization")
    from nnx import interop

    state = {**_tiny_transformer().params.state(), "tie_embeddings": tied}
    net = TransformerNN(NNTransformerParams.from_state(state))
    quantization.quantize_(net, quantization.Int8WeightOnlyConfig(version=2, set_inductor_config=False))
    out = tmp_path / "out"
    with pytest.raises(TypeError, match=r"blocks\.0\.attn\.w_qkv.*carry a torchao-quantized weight.*float model"):
        getattr(interop, writer)(net, None, out)
    assert not out.exists()


def test_a_factorized_projection_is_refused_with_a_type_error():
    """A low-rank factorized projection is a Sequential with no weight of
    its own: refused like an adapter, not an AttributeError mid-export."""
    from nnx.interop.gguf.tensor_name_map import _refuse_adapters
    from nnx.surgery import low_rank_factorize

    net = _tiny_transformer()
    ffn = net.blocks[0].ffn
    ffn.w1 = low_rank_factorize(ffn.w1, rank=4)
    with pytest.raises(TypeError, match="plain nn.Linear projections"):
        _refuse_adapters(net)


def test_a_network_that_is_not_a_transformer_is_named(tmp_path):
    """The likeliest mistake is the NNModel instead of its net: it failed on a missing attribute."""
    import torch

    from nnx.interop import export_ollama_modelfile
    from nnx.interop.gguf import write_gguf

    for other in (torch.nn.Linear(2, 2), None):
        refusal = rf"write_gguf exports a TransformerNN, got {type(other).__name__}"
        with pytest.raises(TypeError, match=refusal):
            write_gguf(other, _tiny_tokenizer(tmp_path), tmp_path / "out" / "model.gguf")
        with pytest.raises(TypeError, match=refusal):
            export_ollama_modelfile(other, _tiny_tokenizer(tmp_path), tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("case", ["not-a-transformer", "lora", "factorized", "tokenizer"])
def test_a_refused_gguf_export_creates_no_directory(tmp_path, case):
    """The network and the tokenizer are read (and refused) before the
    parent directory is created: a refused export leaves nothing on disk."""
    import torch

    from nnx.interop.gguf import write_gguf
    from nnx.peft import apply_lora_to
    from nnx.surgery import low_rank_factorize

    if case == "not-a-transformer":
        net = torch.nn.Linear(2, 2)
    else:
        net = _tiny_transformer()
        if case == "lora":
            apply_lora_to(net, "blocks.*.attn.w_qkv", r=2)
        elif case == "factorized":
            net.blocks[0].ffn.w1 = low_rank_factorize(net.blocks[0].ffn.w1, rank=4)
    path = tmp_path / "gguf" / "model.gguf"
    with (
        pytest.raises(AttributeError, match="get_vocab")
        if case == "tokenizer"
        else pytest.raises((AttributeError, TypeError))
    ):
        write_gguf(net, None, path)  # type: ignore[arg-type]
    assert not (tmp_path / "gguf").exists()


@pytest.mark.parametrize("case", ["quantization", "lora", "tokenizer"])
def test_a_refused_ollama_export_creates_no_directory(tmp_path, case):
    from nnx.interop.ollama import export_ollama_modelfile
    from nnx.peft import apply_lora_to

    out = tmp_path / "ollama" / "bundle"
    if case == "quantization":
        with pytest.raises(ValueError, match="Q9_BAD"):
            export_ollama_modelfile(None, None, out, quantization="Q9_BAD")  # type: ignore[arg-type]
    elif case == "lora":
        net = _tiny_transformer()
        apply_lora_to(net, "blocks.*.attn.w_qkv", r=2)
        with pytest.raises(TypeError, match="PEFT adapter"):
            export_ollama_modelfile(net, None, out)  # type: ignore[arg-type]
    else:
        with pytest.raises(AttributeError, match="get_vocab"):
            export_ollama_modelfile(_tiny_transformer(), None, out)  # type: ignore[arg-type]
    assert not (tmp_path / "ollama").exists()


# -------------------- unbaked reparameterizations (FIX-058) --------------------
#
# An unbaked prune mask and a legacy weight_norm / spectral_norm hook
# recompute ``.weight`` in a forward pre-hook, so the cached tensor the
# export reads goes stale on a load_state_dict or optimizer step, and a
# masked tied head has no GGUF slot of its own (token_embd holds the
# unmasked embedding). Export refuses them, by hook type.

_PRUNE_FIX = ("torch.nn.utils.prune.remove", "magnitude_prune(bake=True)")
_NORM_FIX = ("torch.nn.utils.remove_weight_norm", "remove_spectral_norm", "torch.nn.utils.parametrizations")


def _pruned(seed: int, pattern: str = "blocks.*") -> TransformerNN:
    import torch

    from nnx.prune import magnitude_prune

    torch.manual_seed(seed)
    net = _tiny_transformer()
    magnitude_prune(net, 0.5, layer_pattern=pattern, bake=False)
    return net


def _legacy_normed(seed: int, norm: str, path: str) -> TransformerNN:
    import warnings

    import torch

    torch.manual_seed(seed)
    net = _tiny_transformer()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # legacy weight_norm's deprecation notice
        getattr(torch.nn.utils, norm)(net.get_submodule(path))
    return net


def _refused_net(case: str) -> tuple[TransformerNN, str, tuple[str, ...]]:
    """The net, a tensor the refusal must name, and the fix it must give."""
    import torch

    if case == "reload":  # an unbaked checkpoint reloaded into a re-pruned net
        net = _pruned(1)
        net.load_state_dict(_pruned(0).state_dict())
        return net, "blocks.0.attn.w_qkv.weight", _PRUNE_FIX
    if case == "finetuned":  # a prune-then-finetune loop ending on opt.step()
        net = _pruned(0)
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        net(torch.randint(0, 64, (2, 8))).pow(2).mean().backward()
        opt.step()
        return net, "blocks.0.ffn.w1.weight", _PRUNE_FIX
    if case == "tied-head":  # no reload or step: the masked tied head has no GGUF slot
        return _pruned(0, pattern="*"), "lm_head.weight is tied", _PRUNE_FIX
    norm, path = {
        "weight_norm": ("weight_norm", "blocks.0.ffn.w1"),
        "spectral_norm": ("spectral_norm", "blocks.1.attn.w_o"),
        "embedding-weight_norm": ("weight_norm", "tok_embed"),  # not a projection
        "tied-head-weight_norm": ("weight_norm", "lm_head"),  # removing or parametrizing it unties it
    }[case]
    net = _legacy_normed(1, norm, path)
    net.load_state_dict(_legacy_normed(0, norm, path).state_dict())
    if case == "tied-head-weight_norm":
        return net, "The norm unties the tied lm_head", (*_NORM_FIX, "tie_embeddings=False")
    return net, f"{path}.weight", _NORM_FIX


_REFUSED_CASES = [
    "reload",
    "finetuned",
    "tied-head",
    "weight_norm",
    "spectral_norm",
    "embedding-weight_norm",
    "tied-head-weight_norm",
]


@pytest.mark.parametrize("exporter", ["map_tensors", "write_gguf", "export_ollama_modelfile"])
@pytest.mark.parametrize("case", _REFUSED_CASES)
def test_an_unbaked_reparameterization_is_refused_before_anything_is_written(tmp_path, case, exporter):
    """Every case wrote a stale or unmasked weight (up to 0.35 off per entry)
    with no error; each exporter now raises TypeError naming the tensor and
    the fix, and leaves no .gguf, model.gguf or Modelfile behind."""
    from nnx.interop.gguf import write_gguf
    from nnx.interop.gguf.tensor_name_map import map_tensors
    from nnx.interop.ollama import export_ollama_modelfile

    net, name, fixes = _refused_net(case)
    tokenizer = _tiny_tokenizer(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(TypeError, match="GGUF export reads") as info:
        if exporter == "map_tensors":
            map_tensors(net)
        elif exporter == "write_gguf":
            write_gguf(net, tokenizer, out / "model.gguf")
        else:
            export_ollama_modelfile(net, tokenizer, out)
    message = str(info.value)
    assert name in message
    assert all(fix in message for fix in fixes), message
    assert not out.exists()


def test_the_refusal_detects_the_hooks_by_type_not_by_parameter_names():
    """Plain parameters that merely share the reparameterizations' names are
    not hooks: they are refused as state no GGUF tensor carries (naming them),
    not as a prune hook; a prune hook on a non-projection module is still refused."""
    import torch

    from nnx.interop.gguf.tensor_name_map import map_tensors

    net = _tiny_transformer()
    lin = net.blocks[0].ffn.w1
    for suffix in ("_orig", "_mask", "_g", "_v"):
        lin.register_parameter(f"weight{suffix}", torch.nn.Parameter(torch.zeros_like(lin.weight)))
    with pytest.raises(TypeError, match="no tensor slot for blocks.0.ffn.w1.weight_orig") as refused:
        map_tensors(net)
    assert "prune mask" not in str(refused.value)

    net = _tiny_transformer()
    torch.nn.utils.prune.random_unstructured(net.norm_out, "weight", amount=0.5)
    with pytest.raises(TypeError, match=r"norm_out\.weight"):
        map_tensors(net)


@pytest.mark.parametrize("extra", ["logit_scale", "aux_head"])
def test_the_map_refuses_a_state_entry_no_tensor_carries(extra):
    """A state_dict entry the map does not read (an auxiliary head, a logit_scale) used to be
    dropped without a word; the map now refuses it, naming the key."""
    import torch

    from nnx.interop.gguf.tensor_name_map import map_tensors

    net = _tiny_transformer()
    if extra == "logit_scale":
        net.logit_scale = torch.nn.Parameter(torch.zeros(()))
        key = "logit_scale"
    else:
        net.aux_head = torch.nn.Linear(32, 64)
        key = "aux_head.weight"
    with pytest.raises(TypeError, match=rf"no tensor slot for .*{re.escape(key)}"):
        map_tensors(net)


@pytest.mark.parametrize("tie", [True, False])
def test_a_valid_export_passes_the_unmapped_state_check(tie, tmp_path):
    """Tied (the head's state_dict key is the embedding's weight) and untied exports both write."""
    from nnx.interop.gguf import write_gguf

    params = NNTransformerParams(
        input_dim=64,
        output_dim=64,
        dropout_prob=0.0,
        vocab_size=64,
        n_layers=2,
        n_heads=4,
        d_model=32,
        ffn_mult=4,
        max_seq_len=16,
        tie_embeddings=tie,
    )
    net = TransformerNN(params=params)
    out = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", quantization="F32")
    assert (tmp_path / "model.gguf").exists() and out.endswith("model.gguf")


def test_an_unmapped_state_entry_refuses_the_write_before_any_file_is_made(tmp_path):
    import torch

    from nnx.interop.gguf import write_gguf

    net = _tiny_transformer()
    net.logit_scale = torch.nn.Parameter(torch.zeros(()))
    with pytest.raises(TypeError, match="logit_scale"):
        write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "out" / "model.gguf")
    assert not (tmp_path / "out").exists()


def test_a_failed_write_leaves_the_previous_gguf_intact(tmp_path, monkeypatch):
    """The file is renamed onto the destination only once complete: a write that fails
    part-way leaves the previous model.gguf byte-identical and no partial behind."""
    import gguf

    from nnx.interop.gguf import write_gguf

    net = _tiny_transformer()
    tokenizer = _tiny_tokenizer(tmp_path)
    out = tmp_path / "model.gguf"
    write_gguf(net, tokenizer, str(out), quantization="F32")
    previous = out.read_bytes()

    def failing_tensors(self):
        raise OSError("disk full")  # after the header and key-values have been written

    monkeypatch.setattr(gguf.GGUFWriter, "write_tensors_to_file", failing_tensors)
    with pytest.raises(OSError, match="disk full"):
        write_gguf(_tiny_transformer(), tokenizer, str(out), quantization="F32")

    assert out.read_bytes() == previous
    assert not [name for name in os.listdir(tmp_path) if name.endswith(".partial")]


@pytest.mark.parametrize(
    ("n", "listed"),
    [
        (2, "a.weight and b.weight carry"),
        (3, "a.weight, b.weight and c.weight carry"),
        (7, "a.weight, b.weight, c.weight, d.weight, e.weight … (7 in all) carry"),
    ],
)
def test_the_refusal_lists_the_affected_tensors_as_a_sentence(n, listed):
    """Two to five names join with "and"; more show the first five and a count."""
    import torch

    from nnx.interop.gguf.tensor_name_map import _refuse_reparameterized

    net = torch.nn.Module()
    for name in "abcdefg"[:n]:
        net.add_module(name, torch.nn.Linear(2, 2))
        torch.nn.utils.prune.random_unstructured(getattr(net, name), "weight", amount=0.5)
    with pytest.raises(TypeError, match=re.escape(f"{listed} an unbaked prune mask.")):
        _refuse_reparameterized(net)


def test_a_from_checkpoint_reload_into_an_unbaked_pruned_module_is_refused(tmp_path, monkeypatch):
    """NNModel(module=pruned).train, then from_checkpoint(module=a fresh
    unbaked net): its cached weight is the fresh net's init (about 0.35 off
    per entry), which write_gguf exported."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from nnx import Losses, NNCheckpoint, NNModel, NNModelParams, NNOptimParams, NNTrainParams
    from nnx.interop.gguf import write_gguf
    from nnx.lm_tasks import CausalLMTask
    from nnx.nn.enum.checkpoints import Checkpoints

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    ids = torch.randint(0, 64, (8, 6), generator=torch.Generator().manual_seed(0))
    model = NNModel(module=_pruned(0), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    run = model.train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=DataLoader(TensorDataset(ids, ids), batch_size=4),
            optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
            save_phase_checkpoints=False,
        ),
        objective=CausalLMTask(vocab_size=64, alignment="pre_shifted").objective(),
    )
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    reloaded = NNModel.from_checkpoint(checkpoint, module=_pruned(1))
    out = tmp_path / "out" / "model.gguf"
    with pytest.raises(TypeError, match="unbaked prune mask"):
        write_gguf(reloaded.net, _tiny_tokenizer(tmp_path), out)  # type: ignore[arg-type]
    assert not out.parent.exists()


def _rebuilt_from_gguf(path, params: NNTransformerParams) -> TransformerNN:
    """A plain TransformerNN holding the file's tensors: its forward is what
    a GGUF reader of the file computes."""
    import gguf
    import numpy as np
    import torch

    stored = {
        t.name: torch.from_numpy(np.array(gguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float32))
        for t in gguf.GGUFReader(str(path)).tensors
    }
    net = TransformerNN(params=params)

    def put(module: torch.nn.Module, name: str, rows: slice = slice(None)) -> None:
        weight = module.weight
        assert isinstance(weight, torch.Tensor)
        with torch.no_grad():
            weight[rows].copy_(stored[name].reshape(weight[rows].shape))

    d = params.d_model
    assert params.n_heads is not None
    kv = params.kv_heads * (d // params.n_heads)  # K and V rows per block
    rows = {"q": slice(0, d), "k": slice(d, d + kv), "v": slice(d + kv, d + 2 * kv)}
    put(net.tok_embed, "token_embd.weight")  # also the tied head
    for i, block in enumerate(net.blocks):
        b: Any = block
        put(b.norm1, f"blk.{i}.attn_norm.weight")
        for part in ("q", "k", "v"):
            put(b.attn.w_qkv, f"blk.{i}.attn_{part}.weight", rows[part])
        put(b.attn.w_o, f"blk.{i}.attn_output.weight")
        put(b.norm2, f"blk.{i}.ffn_norm.weight")
        put(b.ffn.w1, f"blk.{i}.ffn_gate.weight")
        put(b.ffn.w2, f"blk.{i}.ffn_down.weight")
        put(b.ffn.w3, f"blk.{i}.ffn_up.weight")
    put(net.norm_out, "output_norm.weight")
    if not params.tie_embeddings:
        put(net.lm_head, "output.weight")
    return net.eval()


@pytest.mark.parametrize(
    "case", ["bake=True", "prune.remove", "parametrizations.weight_norm", "parametrizations.spectral_norm"]
)
def test_baked_and_parametrized_nets_still_export_the_weights_the_forward_uses(tmp_path, case):
    """A baked mask is a plain weight, and a torch.nn.utils.parametrize
    form computes ``.weight`` on every read, so the file holds the forward's
    weights: a plain net rebuilt from it gives the same logits exactly. The
    spectral_norm parametrization is compared in eval mode, where reading
    the weight does not step its power iteration."""
    import torch
    from torch.nn.utils import parametrizations
    from torch.nn.utils import prune as torch_prune

    from nnx.interop.gguf import write_gguf
    from nnx.prune import magnitude_prune

    torch.manual_seed(0)
    net = _tiny_transformer()
    if case == "bake=True":
        magnitude_prune(net, 0.5)  # every Linear, the tied head included
    elif case == "prune.remove":
        magnitude_prune(net, 0.5, layer_pattern="blocks.*", bake=False)
        net.load_state_dict(_pruned(1).state_dict())
        for module in net.modules():
            if hasattr(module, "weight_mask"):
                torch_prune.remove(module, "weight")
    elif case == "parametrizations.weight_norm":
        parametrizations.weight_norm(net.blocks[0].ffn.w1)
        parametrizations.weight_norm(net.blocks[1].attn.w_qkv)
    else:
        parametrizations.spectral_norm(net.blocks[1].attn.w_o)
    net.eval()
    path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", quantization="F32")
    rebuilt = _rebuilt_from_gguf(path, net.params)
    x = torch.randint(0, 64, (2, 8), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.equal(rebuilt(x), net(x))


# A tied lm_head has no GGUF slot of its own: readers take it from
# token_embd.weight. A torch.nn.utils.parametrize parametrization on the
# head's or the embedding's weight, or a head reassigned to another tensor
# with different values, makes the two hold different weights, so export
# refuses it instead of dropping the head's weight.

_TIED_PARAMETRIZED = {
    "lm_head-weight_norm": ("lm_head", "weight_norm", "_WeightNorm"),
    "lm_head-spectral_norm": ("lm_head", "spectral_norm", "_SpectralNorm"),
    "tok_embed-weight_norm": ("tok_embed", "weight_norm", "_WeightNorm"),
}

# The fix that keeps the outputs, and the warning that re-tying does not.
_UNTIED_EXPORT_FIX = ("tie_embeddings=False", "state_dict()", "re-tying the head", "outputs change")


def _with_tie(tie_embeddings: bool) -> TransformerNN:
    import torch

    torch.manual_seed(0)
    params = _tiny_transformer().params
    return TransformerNN(params=NNTransformerParams.from_state({**params.state(), "tie_embeddings": tie_embeddings}))


def _parametrized(path: str, norm: str, *, tie_embeddings: bool = True) -> TransformerNN:
    import torch
    from torch.nn.utils import parametrizations

    net = _with_tie(tie_embeddings)
    module = net.get_submodule(path)
    getattr(parametrizations, norm)(module)
    if norm == "weight_norm":
        with torch.no_grad():  # the head's weight moves off the embedding's
            module.parametrizations.weight.original0.mul_(3.0)
    return net.eval()


def _export(exporter: str, net: TransformerNN, tokenizer, out) -> None:
    from nnx.interop.gguf import write_gguf
    from nnx.interop.gguf.tensor_name_map import map_tensors
    from nnx.interop.ollama import export_ollama_modelfile

    if exporter == "map_tensors":
        map_tensors(net)
    elif exporter == "write_gguf":
        write_gguf(net, tokenizer, out / "model.gguf")
    else:
        export_ollama_modelfile(net, tokenizer, out)


@pytest.mark.parametrize("exporter", ["map_tensors", "write_gguf", "export_ollama_modelfile"])
@pytest.mark.parametrize("case", list(_TIED_PARAMETRIZED))
def test_a_parametrized_tied_head_or_embedding_is_refused_before_anything_is_written(tmp_path, case, exporter):
    """The file held only token_embd.weight, so a parametrized tied head's
    own weight was dropped with no error (a weight_norm head's logits came
    out 3x too small). Each exporter now raises TypeError naming the tensor,
    its parametrization and the fix, and leaves nothing behind."""
    import torch

    path, norm, kind = _TIED_PARAMETRIZED[case]
    net = _parametrized(path, norm)
    assert not torch.equal(net.lm_head.weight, net.tok_embed.weight)
    out = tmp_path / "out"
    with pytest.raises(TypeError, match="tied lm_head") as info:
        _export(exporter, net, _tiny_tokenizer(tmp_path), out)
    message = str(info.value)
    assert f"{path}.weight is parametrized by {kind}" in message
    assert all(fix in message for fix in _UNTIED_EXPORT_FIX), message
    assert not out.exists()


def _untied_by_hand(case: str) -> TransformerNN:
    """A tied net whose lm_head.weight is another tensor with other values."""
    import torch
    from torch.nn.utils import parametrize

    if case == "reassigned":
        net = _with_tie(True)
        net.lm_head.weight = torch.nn.Parameter(net.tok_embed.weight.detach() * 3.0)
        return net.eval()
    path = {"lm_head-removed": "lm_head", "tok_embed-removed": "tok_embed"}[case]
    net = _parametrized(path, "weight_norm")
    # The first half of the old advice: the computed weight stays, the tie does not.
    parametrize.remove_parametrizations(net.get_submodule(path), "weight")
    return net


_UNTIED_BY_HAND = ["reassigned", "lm_head-removed", "tok_embed-removed"]


@pytest.mark.parametrize("exporter", ["map_tensors", "write_gguf", "export_ollama_modelfile"])
@pytest.mark.parametrize("case", _UNTIED_BY_HAND)
def test_a_tied_head_with_its_own_different_weight_is_refused_before_anything_is_written(tmp_path, case, exporter):
    """A tied net whose head was reassigned, or whose parametrization was
    removed without re-tying, exported without output.weight and without an
    error, so the head's weight was lost. Each exporter now refuses it."""
    import torch

    net = _untied_by_hand(case)
    assert net.lm_head.weight is not net.tok_embed.weight
    assert not torch.equal(net.lm_head.weight, net.tok_embed.weight)
    out = tmp_path / "out"
    with pytest.raises(TypeError, match="lm_head.weight is no longer tok_embed.weight") as info:
        _export(exporter, net, _tiny_tokenizer(tmp_path), out)
    assert all(fix in str(info.value) for fix in _UNTIED_EXPORT_FIX), str(info.value)
    assert not out.exists()


@pytest.mark.parametrize("case", ["clone", "assign=True", "nan"])
def test_a_tied_head_with_its_own_equal_weight_still_exports(tmp_path, case):
    """A distinct tensor with the embedding's exact values (NaN in the same
    places counts as equal) loses nothing, so it exports as before: no
    output.weight, and the file computes the net's logits."""
    import torch

    from nnx.interop.gguf import write_gguf

    net = _with_tie(True).eval()
    if case == "clone":
        net.lm_head.weight = torch.nn.Parameter(net.tok_embed.weight.detach().clone())
    elif case == "assign=True":
        net.load_state_dict({k: v.clone() for k, v in _with_tie(True).state_dict().items()}, assign=True)
    else:
        with torch.no_grad():
            net.tok_embed.weight[3, 5] = float("nan")
        net.lm_head.weight = torch.nn.Parameter(net.tok_embed.weight.detach().clone())
    assert net.lm_head.weight is not net.tok_embed.weight
    path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", quantization="F32")
    rebuilt = _rebuilt_from_gguf(path, net.params)
    import gguf

    assert "output.weight" not in {t.name for t in gguf.GGUFReader(str(path)).tensors}
    x = torch.randint(0, 64, (2, 8), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(x), net(x), rtol=0, atol=0, equal_nan=True)


def test_the_tied_weight_comparison_counts_a_shape_dtype_or_device_mismatch_as_different():
    import torch

    from nnx.interop.gguf.tensor_name_map import _same_weight

    a = torch.tensor([[1.0, float("nan")], [3.0, 4.0]])
    assert _same_weight(a, a.clone())
    assert not _same_weight(a, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))  # NaN only on one side
    assert not _same_weight(a, a.clone().reshape(4))
    assert not _same_weight(a, a.double())
    assert not _same_weight(a, torch.empty_like(a, device="meta"))


@pytest.mark.parametrize("case", [*_TIED_PARAMETRIZED, "reassigned"])
def test_the_untied_export_the_refusal_advises_keeps_the_outputs_and_re_tying_does_not(tmp_path, case):
    """The refusal's fix (copy the weights the forward reads into a
    tie_embeddings=False model, as docs/gguf.md shows) writes a file that
    computes the net's logits exactly and leaves the net as it was;
    removing the parametrization and re-tying the head, which the refusal
    warns about, changes them."""
    import operator

    import torch
    from torch.nn.utils import parametrize

    from nnx.interop.gguf import write_gguf

    net = _untied_by_hand(case) if case == "reassigned" else _parametrized(*_TIED_PARAMETRIZED[case][:2])
    x = torch.randint(0, 64, (2, 8), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected = net(x)
        untied = TransformerNN(params=NNTransformerParams.from_state({**net.params.state(), "tie_embeddings": False}))
        for name, tensor in untied.state_dict().items():
            tensor.copy_(operator.attrgetter(name)(net))
    path = write_gguf(untied.eval(), _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", quantization="F32")
    with torch.no_grad():
        assert torch.equal(_rebuilt_from_gguf(path, untied.params)(x), expected)
        assert torch.equal(net(x), expected)
    for module in (net.lm_head, net.tok_embed):
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(module, "weight")
    net.lm_head.weight = net.tok_embed.weight
    with torch.no_grad():
        assert not torch.allclose(net(x), expected)


@pytest.mark.parametrize("case", list(_TIED_PARAMETRIZED))
def test_an_untied_parametrized_head_or_embedding_still_exports_its_weight(tmp_path, case):
    """Untied, the head has its own output.weight slot, so a parametrized
    head or embedding exports the weight its forward reads."""
    import gguf
    import numpy as np
    import torch

    from nnx.interop.gguf import write_gguf

    path, norm, _ = _TIED_PARAMETRIZED[case]
    net = _parametrized(path, norm, tie_embeddings=False)
    out = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", quantization="F32")
    stored = {t.name: np.array(t.data) for t in gguf.GGUFReader(str(out)).tensors}
    for name, module in (("output.weight", net.lm_head), ("token_embd.weight", net.tok_embed)):
        with torch.no_grad():
            expected = module.weight.detach().numpy()
        np.testing.assert_array_equal(stored[name].reshape(expected.shape), expected)


_GGUF_REFUSED_OPTIONS = [("causal", False), ("qk_norm", True), ("attn_gate", "elementwise"), ("norm", "dyt")]


@pytest.mark.parametrize(("option", "value"), _GGUF_REFUSED_OPTIONS)
def test_write_gguf_refuses_an_option_gguf_cannot_express(tmp_path, option, value):
    import dataclasses

    from nnx.interop.gguf import write_gguf

    net = TransformerNN(params=dataclasses.replace(_tiny_transformer().params, **{option: value}))
    with pytest.raises(TypeError, match=re.escape(f"no key or tensor for NNTransformerParams({option}={value!r})")):
        write_gguf(net, None, tmp_path / "gguf" / "model.gguf")
    assert not (tmp_path / "gguf").exists()


# -------------------- architecture="llama" --------------------


def _llama_cpp_reference_logits(path, tokens, *, rope_type="norm"):
    """What llama.cpp's LLM_ARCH_LLAMA graph computes from the file (src/models/llama.cpp), in torch:
    RMSNorm with the file's epsilon, LLAMA_ROPE_TYPE_NORM rotation of consecutive channel pairs
    (ggml-cpu ops.cpp rotate_pairs) with the file's freq_base, causal softmax attention scaled by
    1/sqrt(head_dim), a SwiGLU feed-forward, and token_embd as the head when output.weight is absent."""
    import gguf
    import numpy as np
    import torch

    reader = gguf.GGUFReader(str(path))
    arch = reader.get_field("general.architecture").contents()

    def key(name):
        return reader.get_field(f"{arch}.{name}").contents()

    w = {
        t.name: torch.from_numpy(np.array(gguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float32)).reshape(
            [int(d) for d in reversed(t.shape)]
        )
        for t in reader.tensors
    }
    n_head, eps, base = key("attention.head_count"), key("attention.layer_norm_rms_epsilon"), key("rope.freq_base")
    n_rot = key("rope.dimension_count")
    n_head_kv = key("attention.head_count_kv")  # query head h reads key/value head h // (n_head // n_head_kv)

    def rms(x, weight):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight

    def rope(x):  # (T, H, D): pair k turns by p * base^(-2k/n_rot)
        t = torch.arange(x.shape[0], dtype=torch.float32)[:, None]
        theta = t * base ** (-torch.arange(0, n_rot, 2, dtype=torch.float32) / n_rot)
        cos, sin = theta.cos()[:, None, :], theta.sin()[:, None, :]
        if rope_type == "neox":  # LLAMA_ROPE_TYPE_NEOX: channel i pairs with i + n_rot/2
            x0, x1 = x[..., : n_rot // 2], x[..., n_rot // 2 :]
            return torch.cat((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
        x0, x1 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2)

    out = []
    for seq in tokens:
        h = w["token_embd.weight"][seq]
        t_len = h.shape[0]
        mask = torch.full((t_len, t_len), float("-inf")).triu(1)
        for i in range(key("block_count")):
            x = rms(h, w[f"blk.{i}.attn_norm.weight"])
            q = rope((x @ w[f"blk.{i}.attn_q.weight"].T).view(t_len, n_head, -1))
            k = rope((x @ w[f"blk.{i}.attn_k.weight"].T).view(t_len, n_head_kv, -1))
            v = (x @ w[f"blk.{i}.attn_v.weight"].T).view(t_len, n_head_kv, -1)
            k = k.repeat_interleave(n_head // n_head_kv, dim=1)
            v = v.repeat_interleave(n_head // n_head_kv, dim=1)
            scores = torch.einsum("thd,shd->hts", q, k) / q.shape[-1] ** 0.5 + mask
            attn = torch.einsum("hts,shd->thd", scores.softmax(-1), v).reshape(t_len, -1)
            h = h + attn @ w[f"blk.{i}.attn_output.weight"].T
            x = rms(h, w[f"blk.{i}.ffn_norm.weight"])
            gate = torch.nn.functional.silu(x @ w[f"blk.{i}.ffn_gate.weight"].T)
            h = h + (gate * (x @ w[f"blk.{i}.ffn_up.weight"].T)) @ w[f"blk.{i}.ffn_down.weight"].T
        head = w.get("output.weight", w["token_embd.weight"])
        out.append(rms(h, w["output_norm.weight"]) @ head.T)
    return torch.stack(out)


def _nontrivial(net: TransformerNN) -> TransformerNN:
    import torch

    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.normal_(0.0, 0.3)  # nontrivial norms and weights: a wrong layout shows
    return net.eval()


def _llama_tokens(batch: int):
    import torch

    return torch.randint(0, 64, (batch, 12), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("tie_embeddings", [True, False])
def test_a_llama_gguf_computes_the_network_under_llama_cpps_llama_graph(tmp_path, tie_embeddings):
    import dataclasses

    import gguf
    import torch

    from nnx.interop.gguf import write_gguf

    params = dataclasses.replace(_tiny_transformer().params, tie_embeddings=tie_embeddings, rope_base=500.0)
    net = _nontrivial(TransformerNN(params=params))
    path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", architecture="llama", quantization="F32")
    reader = gguf.GGUFReader(path)
    assert reader.get_field("general.architecture").contents() == "llama"
    assert reader.get_field("llama.vocab_size").contents() == 64
    assert reader.get_field("llama.attention.head_count_kv").contents() == 4
    tokens = reader.get_field("tokenizer.ggml.tokens").contents()
    assert len(tokens) == 64 and tokens[-1] == "[PAD63]"
    assert reader.get_field("tokenizer.ggml.token_type").contents()[-1] == 5
    llama_names = {
        gguf.TENSOR_NAMES[t].format(bid=i) + ".weight"
        for t in gguf.MODEL_TENSORS[gguf.MODEL_ARCH.LLAMA]
        for i in range(2)
    }
    assert {t.name for t in reader.tensors} <= llama_names
    ids = _llama_tokens(2)
    with torch.no_grad():
        expected = net(ids)
    assert torch.allclose(_llama_cpp_reference_logits(path, ids), expected, atol=1e-4, rtol=1e-4)


def test_the_reference_graph_tells_the_two_rope_layouts_apart(tmp_path):
    """Control: with Hugging Face's rotate-half pairing the reference gives different logits, so the
    parity above shows the layout is right."""
    import torch

    from nnx.interop.gguf import write_gguf

    net = _nontrivial(_tiny_transformer())
    path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", architecture="llama", quantization="F32")
    ids = _llama_tokens(2)
    with torch.no_grad():
        expected = net(ids)
    assert (_llama_cpp_reference_logits(path, ids, rope_type="neox") - expected).abs().max() > 1e-2


def test_an_unknown_architecture_is_refused_before_anything_is_written(tmp_path):
    from nnx.interop.gguf import write_gguf

    with pytest.raises(
        ValueError, match=r"Unknown architecture 'qwen2'; write_gguf writes one of \('nnx_transformer', 'llama'\)"
    ):
        write_gguf(
            _tiny_transformer(), _tiny_tokenizer(tmp_path), tmp_path / "out" / "model.gguf", architecture="qwen2"
        )
    assert not (tmp_path / "out").exists()


def test_a_llama_gguf_refuses_a_tokenizer_larger_than_the_vocabulary(tmp_path):
    import dataclasses

    from nnx.interop.gguf import write_gguf

    params = dataclasses.replace(_tiny_transformer().params, vocab_size=8, input_dim=8, output_dim=8)
    with pytest.raises(ValueError, match="the network's vocab_size is 8"):
        write_gguf(
            TransformerNN(params=params),
            _tiny_tokenizer(tmp_path),
            tmp_path / "out" / "model.gguf",
            architecture="llama",
        )
    assert not (tmp_path / "out").exists()


def test_the_default_architecture_file_is_unchanged(tmp_path):
    import gguf

    from nnx.interop.gguf import write_gguf

    tokenizer = _tiny_tokenizer(tmp_path)
    path = write_gguf(_tiny_transformer(), tokenizer, tmp_path / "model.gguf")
    reader = gguf.GGUFReader(path)
    assert reader.get_field("general.architecture").contents() == "nnx_transformer"
    assert len(reader.get_field("tokenizer.ggml.tokens").contents()) == tokenizer.tokenizer.get_vocab_size()
    assert reader.get_field("nnx_transformer.vocab_size") is None


_LLAMA_CPP_RUN = """
import sys

import llama_cpp
import numpy as np

ids = [int(i) for i in sys.argv[2].split(",")]
llm = llama_cpp.Llama(model_path=sys.argv[1], n_ctx=16, n_threads=1, logits_all=True, verbose=False)
llm.eval(ids)
np.save(sys.argv[3], np.array(llm.scores[: len(ids)], dtype=np.float32))
"""


# Tolerances: the largest |llama.cpp - network| measured on 2-layer test networks with
# llama-cpp-python 0.3.38 was 1.5e-3 at F16 and 1.6e-2 at BF16. Q8_0 / Q4_0 have none:
# llama.cpp also quantizes activations there, and the reference-graph test checks their weights.
@pytest.mark.parametrize(
    ("quantization", "atol"), [("F32", 1e-3), ("F16", 1e-2), ("BF16", 5e-2), ("Q8_0", None), ("Q4_0", None)]
)
def test_llama_cpp_python_runs_a_llama_gguf_with_the_networks_logits(tmp_path, quantization, atol):
    """Runs only where llama-cpp-python is installed; no NNx extra or CI lane installs it.
    Each file runs in its own process: llama.cpp aborts the interpreter on a tensor type
    its kernels lack, as it did on F16 and BF16 norms (#1223)."""
    pytest.importorskip("llama_cpp")
    import subprocess
    import sys

    import numpy as np
    import torch

    from nnx.interop.gguf import write_gguf

    blocks = quantization in ("Q8_0", "Q4_0")
    net = _nontrivial(_block_friendly_transformer() if blocks else _tiny_transformer())
    path = write_gguf(
        net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", architecture="llama", quantization=quantization
    )
    ids = _llama_tokens(1)
    scores = tmp_path / "scores.npy"
    run = subprocess.run(
        [sys.executable, "-c", _LLAMA_CPP_RUN, str(path), ",".join(str(i) for i in ids[0].tolist()), str(scores)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, run.stderr[-2000:]  # -6 (SIGABRT) was the F16 / BF16 norm abort
    got = torch.from_numpy(np.load(scores))
    assert tuple(got.shape) == (ids.shape[1], 64) and bool(torch.isfinite(got).all())
    if atol is not None:
        with torch.no_grad():
            expected = net(ids)[0]
        assert torch.allclose(got, expected, atol=atol, rtol=atol)


@pytest.mark.parametrize("architecture", ["nnx_transformer", "llama"])
@pytest.mark.parametrize("quantization", ["F32", "F16", "BF16", "Q8_0", "Q4_0"])
def test_norms_and_other_vectors_are_written_as_f32_in_every_mode(tmp_path, architecture, quantization):
    """llama.cpp's CPU backend has no F16 or BF16 case for the norm multiply, so a file with
    F16 or BF16 norms aborts it (#1223). Every 1-D tensor is F32 and holds the network's exact
    value; the matrices keep the requested type and general.file_type follows the mode."""
    import gguf
    import numpy as np

    from nnx.interop.gguf import write_gguf
    from nnx.interop.gguf.tensor_name_map import map_tensors

    file_types = {
        "F32": "ALL_F32",
        "F16": "MOSTLY_F16",
        "BF16": "MOSTLY_BF16",
        "Q8_0": "MOSTLY_Q8_0",
        "Q4_0": "MOSTLY_Q4_0",
    }
    net = _nontrivial(_block_friendly_transformer())
    path = write_gguf(
        net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", architecture=architecture, quantization=quantization
    )
    reader = gguf.GGUFReader(str(path))
    assert reader.get_field("general.file_type").contents() == int(gguf.LlamaFileType[file_types[quantization]])
    expected = map_tensors(net)
    vectors = {t.name: t for t in reader.tensors if len(t.shape) == 1}
    assert set(vectors) == {name for name, array in expected.items() if array.ndim == 1}
    assert {"blk.0.attn_norm.weight", "blk.0.ffn_norm.weight", "output_norm.weight"} <= set(vectors)
    for name, tensor in vectors.items():
        assert tensor.tensor_type == gguf.GGMLQuantizationType.F32, (name, tensor.tensor_type.name)
        assert np.array_equal(np.asarray(tensor.data), expected[name]), name
    if quantization in ("F32", "F16", "BF16"):
        matrices = {t.tensor_type.name for t in reader.tensors if len(t.shape) > 1}
        assert matrices == {quantization}


def test_write_gguf_exports_grouped_query_attention(tmp_path):
    import dataclasses

    import gguf
    import torch

    from nnx.interop.gguf import write_gguf

    net = TransformerNN(params=dataclasses.replace(_tiny_transformer().params, n_kv_heads=2)).eval()
    path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", quantization="F32")
    reader = gguf.GGUFReader(str(path))
    assert reader.get_field("nnx_transformer.attention.head_count").contents() == 4
    assert reader.get_field("nnx_transformer.attention.head_count_kv").contents() == 2
    shapes = {t.name: tuple(int(d) for d in t.shape) for t in reader.tensors}
    assert shapes["blk.0.attn_k.weight"] == (32, 16)
    assert shapes["blk.0.attn_v.weight"] == (32, 16)
    x = torch.randint(0, 64, (2, 8), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        torch.testing.assert_close(_rebuilt_from_gguf(path, net.params)(x), net(x), atol=0, rtol=0)


def test_a_llama_gguf_computes_a_grouped_query_network(tmp_path):
    import dataclasses

    import gguf
    import torch

    from nnx.interop.gguf import write_gguf

    params = dataclasses.replace(_tiny_transformer().params, n_kv_heads=2, rope_base=500.0)
    net = _nontrivial(TransformerNN(params=params))
    path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", architecture="llama", quantization="F32")
    reader = gguf.GGUFReader(str(path))
    assert reader.get_field("llama.attention.head_count").contents() == 4
    assert reader.get_field("llama.attention.head_count_kv").contents() == 2
    ids = _llama_tokens(2)
    torch.testing.assert_close(_llama_cpp_reference_logits(path, ids), net(ids), atol=1e-4, rtol=1e-4)


# -------------------- Q8_0 / Q4_0 --------------------


def _block_friendly_transformer(*, tie_embeddings: bool = True) -> TransformerNN:
    """Every weight row is a multiple of 32 values: d_model 96, SwiGLU hidden int(2 * 4 * 96 / 3) = 256."""
    import torch

    torch.manual_seed(0)
    params = NNTransformerParams(
        input_dim=64,
        output_dim=64,
        dropout_prob=0.0,
        vocab_size=64,
        n_layers=2,
        n_heads=4,
        d_model=96,
        ffn_mult=4,
        max_seq_len=16,
        tie_embeddings=tie_embeddings,
    )
    return TransformerNN(params=params).eval()


def _dequantized(path) -> dict:
    import gguf
    import numpy as np

    out = {}
    for t in gguf.GGUFReader(str(path)).tensors:
        shape = [int(d) for d in reversed(t.shape)]
        out[t.name] = (t.tensor_type.name, np.asarray(gguf.quants.dequantize(t.data, t.tensor_type)).reshape(shape))
    return out


@pytest.mark.parametrize("quantization", ["Q8_0", "Q4_0"])
@pytest.mark.parametrize("tie_embeddings", [True, False])
def test_block_quantizations_follow_llama_cpps_per_tensor_rules(tmp_path, quantization, tie_embeddings):
    import warnings

    import gguf
    import numpy as np

    from nnx.interop.gguf import write_gguf
    from nnx.interop.gguf.tensor_name_map import map_tensors

    net = _block_friendly_transformer(tie_embeddings=tie_embeddings)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", quantization=quantization)
    reader = gguf.GGUFReader(path)
    assert reader.get_field("general.file_type").contents() == int(
        getattr(gguf.LlamaFileType, f"MOSTLY_{quantization}")
    )
    stored = _dequantized(path)
    head = "token_embd.weight" if tie_embeddings else "output.weight"
    for name, original in map_tensors(net).items():
        kind, values = stored[name]
        if name.endswith("_norm.weight"):
            assert kind == "F32"
            assert np.array_equal(values, original)
            continue
        expected = "Q8_0" if (quantization == "Q4_0" and name == head) else quantization
        assert kind == expected, name
        qtype = getattr(gguf.GGMLQuantizationType, expected)
        assert np.array_equal(values, gguf.quants.dequantize(gguf.quants.quantize(original, qtype), qtype))


@pytest.mark.parametrize("quantization", ["Q8_0", "Q4_0"])
def test_a_row_that_is_not_a_whole_number_of_blocks_is_written_as_f16_with_a_warning(tmp_path, quantization):
    import numpy as np

    from nnx.interop.gguf import write_gguf
    from nnx.interop.gguf.tensor_name_map import map_tensors

    net = _tiny_transformer()  # d_model 32: ffn_down rows hold int(2 * 4 * 32 / 3) = 85 values
    expected = (
        rf"write_gguf\(quantization='{quantization}'\) wrote blk\.0\.ffn_down\.weight, blk\.1\.ffn_down\.weight as F16"
    )
    with pytest.warns(UserWarning, match=expected):
        path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", quantization=quantization)
    stored = _dequantized(path)
    assert stored["blk.0.ffn_down.weight"][0] == "F16"
    original = map_tensors(net)["blk.0.ffn_down.weight"]
    assert np.array_equal(stored["blk.0.ffn_down.weight"][1], original.astype(np.float16).astype(np.float32))


@pytest.mark.parametrize("quantization", ["Q8_0", "Q4_0"])
@pytest.mark.parametrize("tie_embeddings", [True, False])
def test_llama_cpps_graph_on_a_block_quantized_file_computes_the_stored_weights(tmp_path, quantization, tie_embeddings):
    import torch

    from nnx.interop.gguf import write_gguf

    net = _block_friendly_transformer(tie_embeddings=tie_embeddings)
    path = write_gguf(
        net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", architecture="llama", quantization=quantization
    )
    ids = _llama_tokens(2)
    with torch.no_grad():
        expected = _rebuilt_from_gguf(path, net.params)(ids)
    assert torch.allclose(_llama_cpp_reference_logits(path, ids), expected, atol=1e-4, rtol=1e-4)


def test_write_gguf_exports_an_activation_checkpointed_net_unchanged(tmp_path):
    import dataclasses
    from pathlib import Path

    from nnx.interop.gguf import write_gguf

    plain = _tiny_transformer()
    checkpointed = TransformerNN(params=dataclasses.replace(plain.params, activation_checkpointing=True))
    checkpointed.load_state_dict(plain.state_dict())
    tokenizer = _tiny_tokenizer(tmp_path)
    a = write_gguf(plain, tokenizer, str(tmp_path / "plain.gguf"), quantization="F32")
    b = write_gguf(checkpointed, tokenizer, str(tmp_path / "checkpointed.gguf"), quantization="F32")
    assert Path(a).read_bytes() == Path(b).read_bytes()
