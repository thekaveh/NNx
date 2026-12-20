"""FEAT-174: write_hf_llama exports a TransformerNN as a Hugging Face LlamaForCausalLM checkpoint that transformers loads with the same logits."""

from __future__ import annotations

import dataclasses
import errno
import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Optional

import pytest
import torch

pytest.importorskip("tokenizers")

from nnx import Devices, GenerativeNNModel, Losses, Nets, NNModelParams, NNTransformerParams, TransformerNN  # noqa: E402
from nnx.interop import hf_llama, write_hf_llama  # noqa: E402
from nnx.interop.hf_llama import _rotate_half_rows  # noqa: E402
from nnx.nn.net.transformer_layers import RoPE, apply_rotary  # noqa: E402
from nnx.nn.params.nn_tokenizer_params import NNTokenizerParams, train_bpe  # noqa: E402


def _net(*, tie_embeddings: bool = True, rope_base: float = 10000.0, n_kv_heads: Optional[int] = None) -> TransformerNN:
    torch.manual_seed(0)
    params = NNTransformerParams(
        input_dim=64,
        output_dim=64,
        dropout_prob=0.0,
        vocab_size=64,
        n_layers=2,
        n_heads=4,
        d_model=32,
        max_seq_len=16,
        tie_embeddings=tie_embeddings,
        rope_base=rope_base,
        n_kv_heads=n_kv_heads,
    )
    net = TransformerNN(params=params).eval()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.normal_(0.0, 0.3)  # nontrivial norms and weights: a wrong layout shows
    return net


def _tokenizer(tmp_path: Path) -> NNTokenizerParams:
    corpus = ["hello world", "the cat sat", "once upon a time"] * 20
    tk = train_bpe(texts=corpus, vocab_size=64, special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"])
    return NNTokenizerParams.of(tokenizer=tk, path=str(tmp_path / "tokenizer.json"))


def _rotate_half(x: torch.Tensor, base: float) -> torch.Tensor:
    """transformers' Llama rotary embedding on (T, D): channel i pairs with i + D/2."""
    t_len, d = x.shape
    inv_freq = 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    freqs = torch.outer(torch.arange(t_len, dtype=torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    rotated = torch.cat((-x[:, d // 2 :], x[:, : d // 2]), dim=-1)
    return x * emb.cos() + rotated * emb.sin()


def test_rotate_half_rows_turns_consecutive_pair_rope_into_rotate_half():
    torch.manual_seed(0)
    n_heads, head_dim, d_model, t_len, base = 2, 8, 16, 6, 500.0
    weight = torch.randn(n_heads * head_dim, d_model)
    x = torch.randn(t_len, d_model)
    cos, sin = RoPE(dim=head_dim, max_seq_len=t_len, base=base)(seq_len=t_len)
    nnx_q = apply_rotary((x @ weight.T).view(t_len, n_heads, head_dim).transpose(0, 1)[None], cos, sin)[0]
    hf_q = (x @ _rotate_half_rows(weight, n_heads).T).view(t_len, n_heads, head_dim).transpose(0, 1)
    order = torch.cat((torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)))
    for head in range(n_heads):
        assert torch.allclose(_rotate_half(hf_q[head], base), nnx_q[head][:, order], atol=1e-5)


@pytest.mark.parametrize("tie_embeddings", [True, False])
@pytest.mark.parametrize("rope_base", [10000.0, 500.0])
def test_transformers_computes_the_networks_logits(tmp_path, tie_embeddings, rope_base):
    transformers = pytest.importorskip("transformers")
    net = _net(tie_embeddings=tie_embeddings, rope_base=rope_base)
    out = write_hf_llama(net, _tokenizer(tmp_path), tmp_path / "llama")
    config = json.loads((Path(out) / "config.json").read_text(encoding="utf-8"))
    assert config["architectures"] == ["LlamaForCausalLM"]
    assert config["tie_word_embeddings"] is tie_embeddings
    model = transformers.LlamaForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    tokens = torch.randint(0, 64, (3, 16), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected = net(tokens)
        actual = model(input_ids=tokens).logits
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_without_the_row_permutation_the_logits_differ(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    net = _net()
    monkeypatch.setattr(hf_llama, "_rotate_half_rows", lambda weight, n_heads: weight)
    out = write_hf_llama(net, _tokenizer(tmp_path), tmp_path / "llama")
    model = transformers.LlamaForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    tokens = torch.randint(0, 64, (3, 16), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        difference = (model(input_ids=tokens).logits - net(tokens)).abs().max().item()
    assert difference > 1e-2


def test_the_tokenizer_and_bfloat16_weights_load_in_transformers(tmp_path):
    transformers = pytest.importorskip("transformers")
    tokenizer = _tokenizer(tmp_path)
    net = _net()
    out = write_hf_llama(net, tokenizer, tmp_path / "llama")
    auto = transformers.AutoTokenizer.from_pretrained(out)
    text = "hello world the cat"
    assert auto.encode(text, add_special_tokens=False) == tokenizer.tokenizer.encode(text).ids
    vocab = tokenizer.tokenizer.get_vocab()
    assert auto.bos_token_id == vocab["<bos>"]
    assert auto.eos_token_id == vocab["<eos>"]
    assert auto.pad_token_id == vocab["<pad>"]
    out16 = write_hf_llama(net, tokenizer, tmp_path / "llama16", dtype="bfloat16")
    model = transformers.LlamaForCausalLM.from_pretrained(out16, dtype="auto")
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}


def test_refused_exports_write_nothing(tmp_path, monkeypatch):
    tokenizer = _tokenizer(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(TypeError, match="write_hf_llama exports a TransformerNN, got Linear"):
        write_hf_llama(torch.nn.Linear(2, 2), tokenizer, out)
    with pytest.raises(ValueError, match=r"dtype must be one of float32, float16, bfloat16, got 'int8'"):
        write_hf_llama(_net(), tokenizer, out, dtype="int8")
    tiny = TransformerNN(
        NNTransformerParams(
            input_dim=8, output_dim=8, dropout_prob=0.0, vocab_size=8, n_layers=1, n_heads=2, d_model=8, max_seq_len=8
        )
    )
    with pytest.raises(ValueError, match="the network's vocab_size is 8"):
        write_hf_llama(tiny, tokenizer, out)
    net = _net()
    net.register_buffer("logit_scale", torch.ones(1))
    with pytest.raises(TypeError, match="refuses the same networks: GGUF export has no tensor slot for logit_scale"):
        write_hf_llama(net, tokenizer, out)
    original_state = NNTransformerParams.state
    monkeypatch.setattr(NNTransformerParams, "state", lambda self: {**original_state(self), "qk_norm": True})
    with pytest.raises(ValueError, match=r"write_hf_llama cannot express NNTransformerParams\(qk_norm=True\)"):
        write_hf_llama(_net(), tokenizer, out)
    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "safetensors", None)
    monkeypatch.setitem(sys.modules, "safetensors.torch", None)
    with pytest.raises(
        ImportError, match=re.escape('write_hf_llama needs safetensors: pip install "thekaveh-nnx[hub]"')
    ):
        write_hf_llama(_net(), tokenizer, out)
    assert not out.exists()


def test_an_export_into_an_existing_directory_keeps_other_files(tmp_path):
    target = tmp_path / "llama"
    target.mkdir()
    (target / "README.md").write_text("keep me", encoding="utf-8")
    write_hf_llama(_net(), _tokenizer(tmp_path), target)
    assert sorted(p.name for p in target.iterdir()) == [
        "README.md",
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    assert not any(p.name.startswith(".nnx-hf-llama-") for p in tmp_path.iterdir())
    assert (target / "README.md").read_text(encoding="utf-8") == "keep me"


def test_a_generative_model_exports_its_network_and_tokenizer(tmp_path):
    def build(tokenizer):
        return GenerativeNNModel(
            net_params=NNTransformerParams(
                input_dim=64,
                output_dim=64,
                dropout_prob=0.0,
                vocab_size=64,
                n_layers=2,
                n_heads=4,
                d_model=32,
                max_seq_len=16,
            ),
            params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
            tokenizer=tokenizer,
        )

    without = build(None)
    with pytest.raises(ValueError, match="GenerativeNNModel.to_hf_llama requires a tokenizer"):
        without.to_hf_llama(tmp_path / "none")
    assert not (tmp_path / "none").exists()

    with_tokenizer = build(_tokenizer(tmp_path))
    out = with_tokenizer.to_hf_llama(tmp_path / "gen")
    assert Path(out).is_absolute()
    config = json.loads((Path(out) / "config.json").read_text(encoding="utf-8"))
    assert config["model_type"] == "llama"


@pytest.mark.parametrize("n_kv_heads", [2, 1])
def test_transformers_computes_a_grouped_query_networks_logits(tmp_path, n_kv_heads):
    transformers = pytest.importorskip("transformers")
    net = _net(n_kv_heads=n_kv_heads, rope_base=500.0)
    out = write_hf_llama(net, _tokenizer(tmp_path), tmp_path / "llama")
    config = json.loads((Path(out) / "config.json").read_text(encoding="utf-8"))
    assert config["num_attention_heads"] == 4
    assert config["num_key_value_heads"] == n_kv_heads
    hf = transformers.LlamaForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    assert hf.model.layers[0].self_attn.k_proj.weight.shape == (n_kv_heads * 8, 32)
    ids = torch.randint(0, 64, (2, 12), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        torch.testing.assert_close(hf(ids).logits, net(ids), atol=1e-4, rtol=1e-4)


_HF_REFUSED_OPTIONS = [("causal", False), ("qk_norm", True), ("attn_gate", "elementwise"), ("norm", "dyt")]


@pytest.mark.parametrize(("option", "value"), _HF_REFUSED_OPTIONS)
def test_write_hf_llama_refuses_an_option_llama_cannot_express(tmp_path, option, value):
    net = TransformerNN(params=dataclasses.replace(_net().params, **{option: value}))
    message = (
        f"write_hf_llama cannot express NNTransformerParams({option}={value!r}) in a Hugging Face Llama checkpoint"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        write_hf_llama(net, _tokenizer(tmp_path), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_write_hf_llama_exports_an_activation_checkpointed_net_unchanged(tmp_path):
    plain = _net()
    checkpointed = TransformerNN(params=dataclasses.replace(plain.params, activation_checkpointing=True))
    checkpointed.load_state_dict(plain.state_dict())
    a = write_hf_llama(plain, _tokenizer(tmp_path), tmp_path / "plain")
    b = write_hf_llama(checkpointed, _tokenizer(tmp_path), tmp_path / "checkpointed")
    for name in ("config.json", "model.safetensors"):
        assert (Path(a) / name).read_bytes() == (Path(b) / name).read_bytes()


# --- FIX-183: the export's files are flushed, keep an existing file's mode, and a failure keeps the previous export


_EXPORTED = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")


def _contents(directory: Path) -> dict[str, bytes]:
    return {name: (directory / name).read_bytes() for name in _EXPORTED}


def _modes(directory: Path) -> dict[str, int]:
    return {name: stat.S_IMODE((directory / name).stat().st_mode) for name in _EXPORTED}


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_a_fresh_export_gives_every_file_the_mode_a_plain_write_gives(tmp_path):
    tokenizer = _tokenizer(tmp_path)
    old = os.umask(0o022)
    try:
        out = Path(write_hf_llama(_net(), tokenizer, tmp_path / "llama"))
    finally:
        os.umask(old)
    assert _modes(out) == dict.fromkeys(_EXPORTED, 0o644)


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_a_re_export_keeps_the_mode_of_the_files_it_replaces(tmp_path):
    tokenizer = _tokenizer(tmp_path)
    old = os.umask(0o022)  # a fresh file gives 0644, so a kept 0600 is visible
    try:
        out = Path(write_hf_llama(_net(), tokenizer, tmp_path / "llama"))
        for name in _EXPORTED:
            os.chmod(out / name, 0o600)
        write_hf_llama(_net(), tokenizer, out)
    finally:
        os.umask(old)
    assert _modes(out) == dict.fromkeys(_EXPORTED, 0o600)


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root opens a read-only file for writing; POSIX modes"
)
def test_a_re_export_over_read_only_files_keeps_their_mode(tmp_path):
    """FIX-224: a re-export over read-only files failed with ``PermissionError`` on a staged file."""
    tokenizer = _tokenizer(tmp_path)
    out = Path(write_hf_llama(_net(), tokenizer, tmp_path / "llama"))
    before = _contents(out)
    for name in _EXPORTED:
        os.chmod(out / name, 0o400)
    write_hf_llama(_net(tie_embeddings=False), tokenizer, out)  # other weights: the files really are replaced
    assert _modes(out) == dict.fromkeys(_EXPORTED, 0o400)
    assert _contents(out)["model.safetensors"] != before["model.safetensors"]
    assert sorted(os.listdir(out)) == sorted(_EXPORTED)


def test_every_file_is_flushed_before_it_is_renamed_and_the_directory_after(tmp_path, monkeypatch):
    import nnx._atomic_io as atomic_io

    tokenizer = _tokenizer(tmp_path)
    target = tmp_path / "llama"
    events: list[tuple[str, str, bool]] = []
    real_fsync_file, real_fsync_directory = atomic_io.fsync_file, atomic_io.fsync_directory

    def fsync_file(path):
        events.append(("file", os.path.basename(path), (target / os.path.basename(path)).exists()))
        real_fsync_file(path)

    def fsync_directory(path):
        events.append(("directory", path, True))
        real_fsync_directory(path)

    monkeypatch.setattr(atomic_io, "fsync_file", fsync_file)
    monkeypatch.setattr(atomic_io, "fsync_directory", fsync_directory)
    write_hf_llama(_net(), tokenizer, target)
    assert sorted(name for kind, name, _ in events if kind == "file") == list(_EXPORTED)
    assert not any(renamed for kind, _, renamed in events if kind == "file")  # each flush precedes its rename
    assert events[-1] == ("directory", str(target.resolve()), True)


def test_a_failed_weights_write_leaves_the_previous_export_intact(tmp_path, monkeypatch):
    import safetensors.torch

    tokenizer = _tokenizer(tmp_path)
    out = Path(write_hf_llama(_net(), tokenizer, tmp_path / "llama"))
    previous = _contents(out)

    def interrupted_save(tensors, path, metadata=None):
        with open(path, "wb") as handle:  # a partial write, then the failure
            handle.write(b"truncated")
        raise OSError("disk full")

    monkeypatch.setattr(safetensors.torch, "save_file", interrupted_save)
    with pytest.raises(OSError, match="disk full"):
        write_hf_llama(_net(rope_base=500.0), tokenizer, out)
    assert _contents(out) == previous
    assert sorted(p.name for p in out.iterdir()) == list(_EXPORTED)  # FIX-213: no staging directory left inside
    assert sorted(p.name for p in tmp_path.iterdir()) == ["llama", "tokenizer.json"]


def test_a_failed_flush_replaces_no_file(tmp_path, monkeypatch):
    import nnx._atomic_io as atomic_io

    tokenizer = _tokenizer(tmp_path)
    out = Path(write_hf_llama(_net(), tokenizer, tmp_path / "llama"))
    previous = _contents(out)

    def failing_flush(fd):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(atomic_io, "full_fsync", failing_flush)
    with pytest.raises(OSError, match="I/O error"):
        write_hf_llama(_net(rope_base=500.0), tokenizer, out)
    assert _contents(out) == previous
    assert sorted(p.name for p in out.iterdir()) == list(_EXPORTED)  # FIX-213: no staging directory left inside
    assert sorted(p.name for p in tmp_path.iterdir()) == ["llama", "tokenizer.json"]


# --- FIX-213: the export is staged inside out_dir, so no rename leaves it ---


def test_write_hf_llama_stages_inside_out_dir(tmp_path, monkeypatch):
    """FIX-213: the staging directory was created in out_dir's parent, so an export into a mount point failed
    with EXDEV at the first rename, and one into a writable directory under an unwritable parent failed at
    mkdtemp. It is created inside out_dir, every rename stays inside out_dir, and nothing hidden is left there."""
    tokenizer = _tokenizer(tmp_path)
    target = tmp_path / "models" / "llama"
    staged_in: list[str] = []
    renames: list[tuple[str, str]] = []
    real_mkdtemp, real_replace = hf_llama.tempfile.mkdtemp, os.replace

    def mkdtemp(*args, **kwargs):
        if kwargs.get("prefix") == ".nnx-hf-llama-":
            staged_in.append(os.fspath(kwargs["dir"]))
        return real_mkdtemp(*args, **kwargs)

    def replace(src, dst, *args, **kwargs):
        renames.append((os.fspath(src), os.fspath(dst)))
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(hf_llama.tempfile, "mkdtemp", mkdtemp)
    monkeypatch.setattr(os, "replace", replace)
    out = write_hf_llama(_net(), tokenizer, target)
    monkeypatch.undo()

    inside = str(target.resolve()) + os.sep
    assert out == str(target.resolve())
    assert staged_in == [str(target.resolve())]
    moved_in = sorted(os.path.basename(dst) for _, dst in renames if os.path.dirname(dst) + os.sep == inside)
    assert moved_in == list(_EXPORTED)
    assert all(src.startswith(inside) and dst.startswith(inside) for src, dst in renames)
    assert sorted(p.name for p in target.iterdir()) == list(_EXPORTED)


def test_a_failed_first_export_leaves_no_directory(tmp_path, monkeypatch):
    """FIX-213: out_dir is created before the files are written, to stage inside it; when this call created it
    and the write fails, it is removed again."""
    import safetensors.torch

    tokenizer = _tokenizer(tmp_path)

    def interrupted_save(tensors, path, metadata=None):
        raise OSError("disk full")

    monkeypatch.setattr(safetensors.torch, "save_file", interrupted_save)
    with pytest.raises(OSError, match="disk full"):
        write_hf_llama(_net(), tokenizer, tmp_path / "llama")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tokenizer.json"]


def test_blocks_with_different_feed_forward_widths_are_refused(tmp_path):
    """FIX-215: config.json holds one intermediate_size, which was read from block 0, so a network whose blocks
    differ was written as a checkpoint transformers refuses to load. It is refused before anything is written,
    as write_gguf refuses it (#1447)."""
    net = _net()  # 2 blocks of SwiGLU width 85
    block = net.blocks[1]
    block.ffn.w1 = torch.nn.Linear(32, 64, bias=False)
    block.ffn.w3 = torch.nn.Linear(32, 64, bias=False)
    block.ffn.w2 = torch.nn.Linear(64, 32, bias=False)
    with pytest.raises(
        ValueError, match=r"^write_hf_llama: .*feed-forward widths differ \(85 in blocks\.0; 64 in blocks\.1\)"
    ):
        write_hf_llama(net, _tokenizer(tmp_path), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_intermediate_size_is_the_stored_tensors_width(tmp_path):
    """FIX-215: the width in config.json is the row count of the gate tensors that are written. Blocks resized
    by assigning new weight Parameters keep a stale nn.Linear.out_features of 85."""
    net = _net()
    for block in net.blocks:
        ffn = block.ffn
        ffn.w1.weight = torch.nn.Parameter(ffn.w1.weight[:64].detach().clone())
        ffn.w3.weight = torch.nn.Parameter(ffn.w3.weight[:64].detach().clone())
        ffn.w2.weight = torch.nn.Parameter(ffn.w2.weight[:, :64].detach().clone())
    assert net.blocks[0].ffn.w1.out_features == 85
    out = Path(write_hf_llama(net, _tokenizer(tmp_path), tmp_path / "out"))
    assert json.loads((out / "config.json").read_text(encoding="utf-8"))["intermediate_size"] == 64


def test_a_network_whose_block_count_differs_from_n_layers_is_refused(tmp_path):
    """FIX-215: write_hf_llama writes num_hidden_layers from NNTransformerParams.n_layers and reads the tensors
    from net.blocks. After a block was deleted by hand it failed with KeyError 'blk.2.attn_norm.weight'. It
    refuses the network as write_gguf does, and writes nothing."""
    params = NNTransformerParams(
        input_dim=64, output_dim=64, dropout_prob=0.0, vocab_size=64, n_layers=3, n_heads=4, d_model=32, max_seq_len=16
    )
    net = TransformerNN(params=params).eval()
    del net.blocks[1]
    refusal = (
        r"^write_hf_llama reads the weights the way write_gguf does and refuses the same networks: GGUF export "
        r"writes block_count from NNTransformerParams\.n_layers=3, but the network has 2 blocks; "
    )
    with pytest.raises(TypeError, match=refusal):
        write_hf_llama(net, _tokenizer(tmp_path), tmp_path / "out")
    assert not (tmp_path / "out").exists()


# --- FIX-225: a file of the export that is not a regular file -------------------------------------


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="this platform has no FIFOs")
def test_a_fifo_where_an_exported_file_goes_is_refused_before_any_file_moves(tmp_path):
    """Each staged file was renamed over whatever was at its name: a FIFO was replaced by a regular file."""
    tokenizer = _tokenizer(tmp_path)
    out = Path(write_hf_llama(_net(), tokenizer, tmp_path / "llama"))
    os.remove(out / "tokenizer.json")
    os.mkfifo(out / "tokenizer.json")
    kept = {name: (out / name).read_bytes() for name in _EXPORTED if name != "tokenizer.json"}
    with pytest.raises(OSError, match=r"is not a regular file \(a FIFO\)") as refused:
        write_hf_llama(_net(rope_base=500.0), tokenizer, out)
    assert refused.value.filename == str(out / "tokenizer.json")
    assert stat.S_ISFIFO(os.lstat(out / "tokenizer.json").st_mode)
    assert {name: (out / name).read_bytes() for name in kept} == kept  # no file of the new export moved in
    assert sorted(os.listdir(out)) == sorted(_EXPORTED)
