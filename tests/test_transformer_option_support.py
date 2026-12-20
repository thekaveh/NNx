"""FIX-204: one registry of the NNTransformerParams options GGUF export, Hugging Face
Llama export and prefix tuning support, and prune-mask refusals that name
nnx.prune.bake_masks."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")

from nnx import Devices, GenerativeNNModel, Losses, Nets, NNModelParams, NNTransformerParams, TransformerNN  # noqa: E402
from nnx.interop import write_hf_llama  # noqa: E402
from nnx.interop.gguf.tensor_name_map import map_tensors  # noqa: E402
from nnx.nn.params.nn_tokenizer_params import NNTokenizerParams, train_bpe  # noqa: E402
from nnx.peft import PrefixTuner  # noqa: E402
from nnx.prune import bake_masks, magnitude_prune  # noqa: E402


def _params(**options) -> NNTransformerParams:
    return NNTransformerParams(
        input_dim=64,
        output_dim=64,
        dropout_prob=0.0,
        vocab_size=64,
        n_layers=1,
        n_heads=4,
        d_model=32,
        max_seq_len=16,
        **options,
    )


def _tokenizer(tmp_path: Path) -> NNTokenizerParams:
    corpus = ["hello world", "the cat sat", "once upon a time"] * 20
    tk = train_bpe(texts=corpus, vocab_size=64, special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"])
    return NNTokenizerParams.of(tokenizer=tk, path=str(tmp_path / "tokenizer.json"))


def test_every_params_field_has_a_support_entry():
    """A field added to NNTransformerParams without an entry fails here, before
    any exporter meets it."""
    from nnx.nn.params.nn_transformer_params import _OPTION_SUPPORT

    fields = {field.name for field in dataclasses.fields(NNTransformerParams) if field.init}
    assert set(_OPTION_SUPPORT) == fields


def test_an_option_without_a_support_entry_is_refused_by_every_consumer(tmp_path, monkeypatch):
    """A non-default option that the registry does not list (here a future
    `rope_scaling`, added to state() as a new field would be) is refused by
    GGUF export, Hugging Face Llama export and prefix tuning alike."""
    original_state = NNTransformerParams.state
    monkeypatch.setattr(NNTransformerParams, "state", lambda self: {**original_state(self), "rope_scaling": 2.0})
    net = TransformerNN(_params()).eval()

    with pytest.raises(
        TypeError, match=r"GGUF export has no key or tensor for NNTransformerParams\(rope_scaling=2.0\)"
    ):
        map_tensors(net)
    with pytest.raises(ValueError, match=r"write_hf_llama cannot express NNTransformerParams\(rope_scaling=2.0\)"):
        write_hf_llama(net, _tokenizer(tmp_path), tmp_path / "out")
    with pytest.raises(ValueError, match=r"built with NNTransformerParams\(rope_scaling=2.0\)"):
        PrefixTuner(net, n_prefix=2)
    assert not (tmp_path / "out").exists()


def test_each_consumer_reads_the_registry(monkeypatch):
    """Taking a consumer out of an option's entry makes that consumer refuse
    the option; the other consumers are unaffected."""
    from nnx.nn.params import nn_transformer_params

    supported = nn_transformer_params._OPTION_SUPPORT["activation_checkpointing"]
    monkeypatch.setitem(
        nn_transformer_params._OPTION_SUPPORT, "activation_checkpointing", supported - {"prefix_tuning"}
    )
    net = TransformerNN(_params(activation_checkpointing=True)).eval()

    with pytest.raises(ValueError, match=r"built with NNTransformerParams\(activation_checkpointing=True\)"):
        PrefixTuner(net, n_prefix=2)
    assert "token_embd.weight" in map_tensors(net)


@pytest.mark.parametrize("consumer", ["gguf", "hf_llama", "prefix_tuning"])
@pytest.mark.parametrize(("option", "value"), [("qk_norm", True), ("causal", False)])
def test_every_consumer_raises_one_type_for_an_unsupported_option(tmp_path, consumer, option, value):
    """FIX-216: the three consumers read one table, but GGUF export raised TypeError and the other two
    ValueError, and write_hf_llama named the option without its value. Each raises UnsupportedOptionError,
    which is both types, and names the option as NNTransformerParams(name=value)."""
    from nnx.nn.params.nn_transformer_params import UnsupportedOptionError

    net = TransformerNN(_params(**{option: value})).eval()
    calls = {
        "gguf": lambda: map_tensors(net),  # write_gguf reads the network through map_tensors
        "hf_llama": lambda: write_hf_llama(net, _tokenizer(tmp_path), tmp_path / "out"),
        "prefix_tuning": lambda: PrefixTuner(net, n_prefix=2),
    }
    with pytest.raises((ValueError, TypeError)) as refusal:
        calls[consumer]()
    assert type(refusal.value) is UnsupportedOptionError
    assert isinstance(refusal.value, ValueError) and isinstance(refusal.value, TypeError)
    assert f"NNTransformerParams({option}={value!r})" in str(refusal.value)
    assert not (tmp_path / "out").exists()


def _pruned_model(tmp_path: Path) -> tuple[GenerativeNNModel, TransformerNN, NNTokenizerParams]:
    """A model whose three feed-forward projections keep a 50% prune mask."""
    torch.manual_seed(0)
    tokenizer = _tokenizer(tmp_path)
    model = GenerativeNNModel(
        net_params=_params(),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        tokenizer=tokenizer,
    )
    magnitude_prune(model, 0.5, "blocks.0.ffn.*", keep_mask=True)
    net = model.net.eval()
    assert isinstance(net, TransformerNN)
    return model, net, tokenizer


def test_gguf_export_names_bake_masks_for_a_kept_prune_mask(tmp_path):
    _, net, _ = _pruned_model(tmp_path)

    with pytest.raises(TypeError) as refusal:
        map_tensors(net)
    assert "blocks.0.ffn.w1, blocks.0.ffn.w2 and blocks.0.ffn.w3 carry a kept prune mask (MaskedLinear)" in str(
        refusal.value
    )
    assert "nnx.prune.bake_masks(model)" in str(refusal.value)


def test_write_hf_llama_names_bake_masks_for_a_kept_prune_mask(tmp_path):
    _, net, tokenizer = _pruned_model(tmp_path)

    with pytest.raises(TypeError, match=r"refuses the same networks: .*nnx\.prune\.bake_masks\(model\)"):
        write_hf_llama(net, tokenizer, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_both_writers_export_the_model_after_bake_masks(tmp_path):
    model, _, tokenizer = _pruned_model(tmp_path)
    assert bake_masks(model) == 3
    net = model.net
    assert isinstance(net, TransformerNN)

    tensors = map_tensors(net)
    write_hf_llama(net, tokenizer, tmp_path / "out")

    assert float((torch.from_numpy(tensors["blk.0.ffn_gate.weight"]) == 0).float().mean()) == 0.5
    assert (tmp_path / "out" / "model.safetensors").is_file()
