"""Tests for nnx.peft.prompt — PromptTuner + save/load."""

from __future__ import annotations

import pytest
import torch

from nnx import (
    Activations,
    NNTransformerParams,
    PromptTuner,
    TransformerNN,
    load_prompt_weights,
    save_prompt_weights,
    set_seed,
)


def _tiny_transformer() -> TransformerNN:
    """Small TransformerNN fixture — kept tiny for test speed."""
    params = NNTransformerParams(
        input_dim=100,
        output_dim=100,
        dropout_prob=0.0,
        activation=Activations.RELU,
        n_heads=4,
        vocab_size=100,
        n_layers=2,
        d_model=32,
        max_seq_len=64,
    )
    return TransformerNN(params)


def test_prompt_tuner_freezes_base():
    """Every parameter of the wrapped TransformerNN must be frozen
    on construction — the PEFT contract."""
    set_seed(0)
    model = _tiny_transformer()
    tuner = PromptTuner(model, n_prompt_tokens=8)
    for name, p in tuner.model.named_parameters():
        assert not p.requires_grad, f"base parameter {name!r} not frozen"
    # The soft prompt itself IS trainable.
    assert tuner.soft_prompt.requires_grad


def test_prompt_tuner_only_prompt_trainable():
    """`trainable_parameters()` must yield exactly the soft-prompt
    tensor and nothing else."""
    set_seed(0)
    model = _tiny_transformer()
    tuner = PromptTuner(model, n_prompt_tokens=8)
    trainable = list(tuner.trainable_parameters())
    assert len(trainable) == 1
    assert trainable[0] is tuner.soft_prompt


def test_prompt_tuner_forward_shape_unchanged():
    """The wrapper returns logits over only the real input tokens —
    the soft-prompt positions are scaffolding and get trimmed off.
    Output shape must therefore match the base model's exactly."""
    set_seed(0)
    model = _tiny_transformer()
    tuner = PromptTuner(model, n_prompt_tokens=8)
    # n_prompt + t (16) = 24 <= max_seq_len (64).
    tokens = torch.randint(0, model.params.vocab_size, (2, 16))
    out = tuner(tokens)
    assert out.shape == (2, 16, model.params.vocab_size)


def test_prompt_tuner_save_load_round_trip(tmp_path):
    """Save the soft prompt, load into a fresh tuner, verify the
    loaded values match bit-exactly."""
    set_seed(0)
    model_a = _tiny_transformer()
    tuner_a = PromptTuner(model_a, n_prompt_tokens=8)
    with torch.no_grad():
        tuner_a.soft_prompt.fill_(0.31)

    path = save_prompt_weights(tuner_a, tmp_path / "prompt.pt")
    assert path.endswith("prompt.pt")

    set_seed(1)
    model_b = _tiny_transformer()
    tuner_b = PromptTuner(model_b, n_prompt_tokens=8)
    # Pre-load: tuner_b.soft_prompt is at its random init, NOT 0.31.
    assert not torch.allclose(tuner_a.soft_prompt, tuner_b.soft_prompt)

    n_loaded = load_prompt_weights(tuner_b, path)
    assert n_loaded > 0
    assert torch.equal(tuner_a.soft_prompt.detach(), tuner_b.soft_prompt.detach())


def test_load_prompt_weights_refuses_a_wrong_shape_before_loading(tmp_path):
    set_seed(0)
    path = tmp_path / "prompt.pt"
    save_prompt_weights(PromptTuner(_tiny_transformer(), n_prompt_tokens=8), path)
    tuner = PromptTuner(_tiny_transformer(), n_prompt_tokens=4)
    before = tuner.soft_prompt.detach().clone()
    with pytest.raises(RuntimeError, match=r"load_prompt_weights: size mismatch, nothing was loaded: soft_prompt"):
        load_prompt_weights(tuner, path)
    assert torch.equal(tuner.soft_prompt, before)


def test_prompt_tuner_validates_n_prompt_tokens():
    """n_prompt_tokens <= 0 must raise — a zero-token soft prompt is
    a no-op."""
    model = _tiny_transformer()
    with pytest.raises(ValueError, match="n_prompt_tokens"):
        PromptTuner(model, n_prompt_tokens=0)
    with pytest.raises(ValueError, match="n_prompt_tokens"):
        PromptTuner(model, n_prompt_tokens=-1)


def test_prompt_tuned_generate_survives_window_overflow(tmp_path):
    """generate() sized its sliding window from net_params.max_seq_len,
    but a PromptTuner consumes n_prompt_tokens of those slots — long
    generations crashed mid-stream once the window plus the soft prompt
    exceeded the wrapped model's max_seq_len. generate() now honors the
    wrapper's effective_max_seq_len."""
    pytest.importorskip("tokenizers")
    from nnx import GenerativeNNModel, NNModelParams
    from nnx.nn.enum.devices import Devices
    from nnx.nn.enum.losses import Losses
    from nnx.nn.enum.nets import Nets
    from nnx.nn.params.nn_tokenizer_params import NNTokenizerParams, train_bpe

    set_seed(0)
    params = NNTransformerParams(
        input_dim=64,
        output_dim=64,
        dropout_prob=0.0,
        vocab_size=64,
        n_layers=1,
        n_heads=2,
        d_model=16,
        ffn_mult=2,
        max_seq_len=32,
    )
    tk = train_bpe(
        files=None,
        texts=["the cat sat on the mat", "the dog ran in the park"],
        vocab_size=64,
        special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"],
    )
    tokenizer = NNTokenizerParams.of(tokenizer=tk, path=str(tmp_path / "tok.json"))
    model = GenerativeNNModel(
        net_params=params,
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        tokenizer=tokenizer,
    )
    model.net = PromptTuner(model.net, n_prompt_tokens=4)
    assert model.net.effective_max_seq_len == 28
    # 40 new tokens forces the sliding window well past 28 — pre-fix
    # this raised ValueError mid-generation.
    out = model.generate(prompt="the", max_new_tokens=40, temperature=0.0)
    assert isinstance(out, str)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float16, torch.bfloat16], ids=str)
def test_prompt_inherits_embedding_placement(dtype, tmp_path):
    """FIX-003: the soft prompt is allocated from the wrapped model's
    token-embedding weight, so a model converted BEFORE wrapping runs a
    token forward immediately; adapter-only load into an already
    converted destination keeps the destination's placement and its
    frozen base identity."""
    set_seed(0)
    model = _tiny_transformer().to(dtype)
    embed_weight = model.tok_embed.weight
    tuner = PromptTuner(model, n_prompt_tokens=3)
    assert tuner.soft_prompt.dtype == embed_weight.dtype == dtype
    assert tuner.soft_prompt.device == embed_weight.device
    assert model.tok_embed.weight is embed_weight

    ids = torch.randint(0, 100, (2, 5))
    out = tuner(ids)
    assert out.dtype == dtype and out.shape == (2, 5, 100) and torch.isfinite(out).all()
    out.float().sum().backward()
    assert tuner.soft_prompt.grad is not None and torch.isfinite(tuner.soft_prompt.grad).all()
    assert all(p.grad is None for p in model.parameters())

    # Adapter-only round trip from an FP32 tuner into the converted destination.
    source = PromptTuner(_tiny_transformer(), n_prompt_tokens=3)
    path = save_prompt_weights(source, tmp_path / "prompt.pt")
    assert load_prompt_weights(tuner, path) == 1
    assert tuner.soft_prompt.dtype == dtype
    assert torch.equal(tuner.soft_prompt.detach(), source.soft_prompt.detach().to(dtype))
    assert model.tok_embed.weight is embed_weight and embed_weight.dtype == dtype


def test_prompt_state_dict_excludes_nested_name_collisions(tmp_path):
    """FIX-002: only the tuner-owned ``soft_prompt`` belongs in a prompt
    artifact — a nested base submodule whose name contains the marker
    is neither saved nor writable through the loader."""
    set_seed(0)
    model = _tiny_transformer()
    model.soft_prompt_bias = torch.nn.Linear(2, 2)  # name collision inside the frozen base
    tuner = PromptTuner(model, n_prompt_tokens=3)
    before = {k: v.detach().clone() for k, v in tuner.state_dict().items()}

    assert set(tuner.prompt_state_dict()) == {"soft_prompt"}
    path = save_prompt_weights(tuner, tmp_path / "prompt.pt")
    assert set(torch.load(path, weights_only=True)) == {"soft_prompt"}

    source = {k: v.detach().clone() for k, v in tuner.state_dict().items()}
    source["model.soft_prompt_bias.weight"].zero_()
    source["model.tok_embed.weight"].zero_()
    assert load_prompt_weights(tuner, source) == 1
    for k, v in tuner.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_prompt_tuner_refuses_a_prompt_that_fills_the_context():
    model = _tiny_transformer()
    with pytest.raises(ValueError, match="max_seq_len"):
        PromptTuner(model, n_prompt_tokens=model.params.max_seq_len)


@pytest.mark.parametrize("bad", [2.0, True])
def test_peft_sizes_must_be_integers_checked_before_freezing(bad):
    """A fractional size failed inside torch.empty after the base was
    frozen; a bool read as 1. Both are refused before anything changes."""
    from torch import nn

    from nnx import apply_lora_to

    model = nn.Sequential(nn.Linear(4, 4))
    with pytest.raises(ValueError, match="requires r to be an integer"):
        apply_lora_to(model, "*", r=bad)
    assert all(p.requires_grad for p in model.parameters())
    base = _tiny_transformer()
    with pytest.raises(ValueError, match="requires n_prompt_tokens to be an integer"):
        PromptTuner(base, n_prompt_tokens=bad)
    assert all(p.requires_grad for p in base.parameters())
