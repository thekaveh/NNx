"""NNTransformerParams architecture options.

Every option is omitted from ``state()`` at its default, so a default TRANSFORMER config keeps the
run id it had before the option existed.

- ``causal`` (FEAT-168): False builds a bidirectional encoder.
- ``qk_norm`` (FEAT-169): RMSNorm over each head's query and key before RoPE.
- ``attn_gate`` (FEAT-170): a sigmoid gate on the attention output.
- ``activation_checkpointing`` (FEAT-173): recompute block activations in backward.
"""

from __future__ import annotations

import re

import pytest
import torch
import torch.nn.functional as F

from nnx import (
    Devices,
    GenerativeNNModel,
    Losses,
    ModelSpec,
    Nets,
    NNCheckpoint,
    NNModel,
    NNModelParams,
    NNRun,
    NNTrainParams,
    NNTransformerParams,
    PrefixTuner,
    PromptTuner,
    TransformerNN,
    register_model_factory,
    unregister_model_factory,
)
from nnx.nn.net.transformer_layers import (
    DYT_ALPHA_INIT,
    DyT,
    MultiHeadCausalAttention,
    RMSNorm,
    StaticKVCache,
    apply_rotary,
)

PINNED_DEFAULT_RUN_ID = "2d3da00e676b666e759ffecc3f28693f"  # computed at 747ac31, before any architecture option


def _params(**overrides) -> NNTransformerParams:
    defaults = dict(
        input_dim=32,
        output_dim=32,
        dropout_prob=0.0,
        vocab_size=32,
        n_layers=2,
        n_heads=4,
        d_model=32,
        ffn_mult=4,
        max_seq_len=16,
    )
    defaults.update(overrides)
    return NNTransformerParams(**defaults)


def _model_params() -> NNModelParams:
    return NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)


def _net(causal: bool, seed: int = 0) -> TransformerNN:
    torch.manual_seed(seed)
    return TransformerNN(_params(causal=causal)).eval()


def test_a_default_transformer_run_keeps_its_pinned_id():
    run = NNRun(net=_params(), model=_model_params(), train=NNTrainParams(n_epochs=1))
    assert run.id == PINNED_DEFAULT_RUN_ID


def test_causal_is_omitted_from_state_at_its_default_and_round_trips():
    assert "causal" not in _params().state()
    assert "causal" not in _params(causal=True).state()
    assert _params(causal=False).state()["causal"] is False
    for params in (_params(), _params(causal=False)):
        assert NNTransformerParams.from_state(params.state()) == params
    built = (
        NNTransformerParams.builder()
        .vocab(32)
        .layers(n=2, heads=4, d_model=32)
        .context(max_seq_len=16)
        .causal(False)
        .build()
    )
    assert built.causal is False


@pytest.mark.parametrize("value", ["no", 0, None])
def test_causal_must_be_a_bool(value):
    with pytest.raises(ValueError, match="NNTransformerParams.causal must be a bool"):
        _params(causal=value)


def test_the_builder_causal_setter_is_last_call_wins():
    built = NNTransformerParams.builder().vocab(32).layers(n=2, heads=4, d_model=32).context(max_seq_len=16)
    built = built.causal(False).causal(True).build()
    assert built == _params()
    assert "causal" not in built.state()


def test_a_bidirectional_net_reads_later_tokens_and_a_causal_net_does_not():
    causal = _net(causal=True)
    bidirectional = _net(causal=False)
    first = torch.tensor([[1, 2, 3, 4, 5, 6]])
    changed = torch.tensor([[1, 2, 3, 4, 5, 7]])
    with torch.no_grad():
        assert torch.allclose(causal(first)[:, :5], causal(changed)[:, :5])
        assert not torch.allclose(bidirectional(first)[:, :5], bidirectional(changed)[:, :5])


@pytest.mark.parametrize("attn_dropout", [0.0, 0.1])
def test_bidirectional_attention_is_unmasked_attention(attn_dropout):
    torch.manual_seed(0)
    attention = MultiHeadCausalAttention(32, 4, 16, attn_dropout=attn_dropout, causal=False).eval()
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        out, _ = attention(x)
        qkv = attention.w_qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        shape = (2, 5, 4, 8)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        cos, sin = attention.rope(seq_len=5, offset=0)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        reference = F.scaled_dot_product_attention(q, k, v)
        reference = attention.w_o(reference.transpose(1, 2).contiguous().view(2, 5, 32))
    torch.testing.assert_close(out, reference, rtol=1e-5, atol=1e-6)

    attention.train()
    base = torch.randn(1, 4, 32)
    changed = base.clone()
    changed[:, -1] += 1.0
    torch.manual_seed(1)
    first, _ = attention(base)
    torch.manual_seed(1)
    second, _ = attention(changed)
    assert not torch.allclose(first[:, 0], second[:, 0])


def test_a_bidirectional_net_reloads_bidirectional(tmp_path):
    net = _net(causal=False)
    checkpoint = NNCheckpoint(
        idp=None, model_params=_model_params(), net_params=_params(causal=False), net_state=net.state_dict()
    )
    path = str(tmp_path / "bidirectional.pt")
    checkpoint.to_file(path)
    restored = NNModel.from_checkpoint(NNCheckpoint.from_file(path))
    assert restored.net_params.causal is False
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        torch.testing.assert_close(restored.net(tokens), net(tokens))


def test_forward_with_cache_refuses_a_bidirectional_net():
    net = _net(causal=False)
    with pytest.raises(ValueError, match="forward_with_cache needs a causal net"):
        net.forward_with_cache(torch.tensor([[1, 2, 3]]))


def test_generative_nn_model_refuses_a_bidirectional_net():
    with pytest.raises(ValueError, match="GenerativeNNModel decodes left to right"):
        GenerativeNNModel(net_params=_params(causal=False), params=_model_params())


def test_the_causal_lm_task_refuses_a_bidirectional_net():
    # Imported here: another test reloads nnx.lm_tasks, which would make a module-level class stale.
    from nnx.lm_tasks import CausalLMTask, LMTaskError

    task = CausalLMTask(vocab_size=32)
    bidirectional = NNModel(net_params=_params(causal=False), params=_model_params())
    causal = NNModel(net_params=_params(), params=_model_params())
    inputs, targets = task.split(torch.tensor([[1, 2, 3, 4]]))[:2]
    with pytest.raises(LMTaskError, match="needs a causal net"):
        task.objective().check_run(bidirectional, optimizers={}, callbacks=[])
    with pytest.raises(LMTaskError, match="needs a causal net"):
        task.logits(bidirectional, inputs, targets)
    task.objective().check_run(causal, optimizers={}, callbacks=[])


_PREFIX_REFUSED_OPTIONS = [("causal", False), ("qk_norm", True), ("attn_gate", "headwise"), ("n_kv_heads", 2)]


@pytest.mark.parametrize(("option", "value"), _PREFIX_REFUSED_OPTIONS)
def test_prefix_tuner_refuses_a_non_default_attention_option(option, value):
    net = TransformerNN(_params(**{option: value}))
    with pytest.raises(ValueError, match=re.escape(f"NNTransformerParams({option}={value!r})")):
        PrefixTuner(net, n_prefix=2)


def test_a_pickle_written_before_the_causal_option_restores_a_causal_net():
    params = _params()
    restored = NNTransformerParams.__new__(NNTransformerParams)
    restored.__setstate__(params.__getstate__()[:-1])
    assert restored == params
    assert restored.causal is True

    net = _net(causal=True)
    tokens = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        before = net(tokens)
    for block in net.blocks:
        del block.attn.__dict__["causal"]
    with torch.no_grad():
        after = net(tokens)
    torch.testing.assert_close(after, before)


# ---------------- qk_norm (FEAT-169) ----------------


def _rms(t, weight):
    """RMSNorm over the last dim, as NNx's RMSNorm (eps 1e-6), with a learned per-channel weight."""
    return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * weight


def test_qk_norm_is_omitted_from_state_at_its_default_and_round_trips():
    assert "qk_norm" not in _params().state()
    assert _params(qk_norm=True).state()["qk_norm"] is True
    for params in (_params(), _params(qk_norm=True)):
        assert NNTransformerParams.from_state(params.state()) == params


def test_qk_norm_must_be_a_bool():
    with pytest.raises(ValueError, match="NNTransformerParams.qk_norm must be a bool"):
        _params(qk_norm=1)


def test_qk_norm_adds_one_head_width_weight_per_projection():
    net = TransformerNN(_params(qk_norm=True))
    state = net.state_dict()
    names = [name for name in state if name.endswith(("q_norm.weight", "k_norm.weight"))]
    assert names == [f"blocks.{i}.attn.{kind}_norm.weight" for i in (0, 1) for kind in ("q", "k")]
    assert state["blocks.0.attn.q_norm.weight"].shape == (8,)
    assert not any("q_norm" in name for name in TransformerNN(_params()).state_dict())


def test_qk_norm_normalizes_each_head_before_rope():
    torch.manual_seed(0)
    attention = MultiHeadCausalAttention(32, 4, 16, qk_norm=True).eval()
    # A non-uniform weight is what makes the order (norm before RoPE) observable.
    with torch.no_grad():
        attention.q_norm.weight.uniform_(0.5, 1.5)
        attention.k_norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        out, _ = attention(x)
        q, k, v = attention.w_qkv(x).chunk(3, dim=-1)
        shape = (2, 5, 4, 8)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        q = _rms(q, attention.q_norm.weight)
        k = _rms(k, attention.k_norm.weight)
        cos, sin = attention.rope(seq_len=5, offset=0)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        reference = attention.w_o(reference.transpose(1, 2).contiguous().view(2, 5, 32))
    torch.testing.assert_close(out, reference, rtol=1e-5, atol=1e-6)


def test_qk_norm_cached_decoding_matches_the_full_forward():
    torch.manual_seed(0)
    net = TransformerNN(_params(qk_norm=True)).eval()
    tokens = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
    with torch.no_grad():
        full = net(tokens)
        logits, cache = net.forward_with_cache(tokens[:, :5])
        pieces = [logits]
        for index in range(5, 8):
            step, cache = net.forward_with_cache(tokens[:, index : index + 1], past_kvs=cache)
            pieces.append(step)
    torch.testing.assert_close(torch.cat(pieces, dim=1), full, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("static", [False, True])
def test_qk_norm_cached_decoding_works_under_autocast(static):
    """The norms' fp32 weights promote the keys; the cache holds them in the values' dtype all the same."""
    torch.manual_seed(0)
    net = TransformerNN(_params(qk_norm=True)).eval()
    tokens = torch.tensor([[3, 1, 4, 1, 5, 9]])
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        full = net(tokens)
        cache = StaticKVCache(8) if static else None
        first, cache = net.forward_with_cache(tokens[:, :5], past_kvs=cache)
        last, cache = net.forward_with_cache(tokens[:, 5:], past_kvs=cache)
    assert last.dtype == torch.bfloat16
    torch.testing.assert_close(torch.cat([first, last], dim=1), full, rtol=0, atol=5e-2)


# ---------------- attn_gate (FEAT-170) ----------------


def test_attn_gate_is_omitted_from_state_at_its_default_and_round_trips():
    assert "attn_gate" not in _params().state()
    for kind in ("elementwise", "headwise"):
        params = _params(attn_gate=kind)
        assert params.state()["attn_gate"] == kind
        assert NNTransformerParams.from_state(params.state()) == params


@pytest.mark.parametrize("kind", ["sigmoid", "", None, True])
def test_attn_gate_must_be_a_known_kind(kind):
    with pytest.raises(ValueError, match="NNTransformerParams.attn_gate must be one of"):
        _params(attn_gate=kind)


def test_attn_gate_stores_a_numpy_string_as_plain_text():
    np = pytest.importorskip("numpy")
    params = _params(attn_gate=np.str_("headwise"))
    assert type(params.attn_gate) is str
    assert type(params.state()["attn_gate"]) is str


@pytest.mark.parametrize(("kind", "gates"), [("elementwise", 32), ("headwise", 4)])
def test_attn_gate_multiplies_each_head_output_before_the_projection(kind, gates):
    torch.manual_seed(0)
    attention = MultiHeadCausalAttention(32, 4, 16, attn_gate=kind).eval()
    assert attention.w_gate.weight.shape == (gates, 32)
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        out, _ = attention(x)
        q, k, v = attention.w_qkv(x).chunk(3, dim=-1)
        shape = (2, 6, 4, 8)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        cos, sin = attention.rope(seq_len=6, offset=0)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)  # (B, T, H, D)
        gate = torch.sigmoid(attention.w_gate(x))
        gate = gate.view(2, 6, 4, 8) if kind == "elementwise" else gate.unsqueeze(-1)
        reference = attention.w_o((attended * gate).reshape(2, 6, 32))
    torch.testing.assert_close(out, reference, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", ["elementwise", "headwise"])
def test_attn_gate_cached_decoding_matches_the_full_forward(kind):
    torch.manual_seed(0)
    net = TransformerNN(_params(attn_gate=kind)).eval()
    tokens = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
    with torch.no_grad():
        full = net(tokens)
        logits, cache = net.forward_with_cache(tokens[:, :5])
        pieces = [logits]
        for index in range(5, 8):
            step, cache = net.forward_with_cache(tokens[:, index : index + 1], past_kvs=cache)
            pieces.append(step)
    torch.testing.assert_close(torch.cat(pieces, dim=1), full, rtol=1e-5, atol=1e-5)


# ---------------- n_kv_heads (FEAT-171) ----------------


def test_n_kv_heads_is_omitted_from_state_at_its_default_and_round_trips():
    assert "n_kv_heads" not in _params().state()
    assert _params(n_kv_heads=4).n_kv_heads is None
    assert "n_kv_heads" not in _params(n_kv_heads=4).state()
    gqa = _params(n_kv_heads=2)
    assert gqa.state()["n_kv_heads"] == 2
    assert gqa.kv_heads == 2
    assert _params().kv_heads == 4
    assert NNTransformerParams.from_state(gqa.state()) == gqa


@pytest.mark.parametrize(
    ("value", "message"),
    [(3, "requires n_kv_heads to divide n_heads"), (0, "n_kv_heads"), (2.0, "n_kv_heads"), (8, "divide")],
)
def test_n_kv_heads_must_be_a_positive_divisor_of_n_heads(value, message):
    with pytest.raises(ValueError, match=message):
        _params(n_kv_heads=value)


def test_the_builder_kv_heads_setter_is_last_call_wins():
    builder = NNTransformerParams.builder().vocab(32).layers(n=2, heads=4, d_model=32).context(max_seq_len=16)
    assert builder.kv_heads(2).build().n_kv_heads == 2
    assert "n_kv_heads" not in builder.kv_heads(2).kv_heads(None).build().state()


def test_grouped_query_attention_equals_attention_with_repeated_key_value_heads():
    torch.manual_seed(0)
    gqa = MultiHeadCausalAttention(32, 4, 16, n_kv_heads=2).eval()
    assert gqa.w_qkv.weight.shape == (64, 32)
    wq, wk, wv = gqa.w_qkv.weight.detach().split([32, 16, 16], dim=0)

    def repeat(w):  # key/value head g serves query heads 2g and 2g+1
        return w.reshape(2, 8, 32).repeat_interleave(2, dim=0).reshape(32, 32)

    mha = MultiHeadCausalAttention(32, 4, 16).eval()
    with torch.no_grad():
        mha.w_qkv.weight.copy_(torch.cat([wq, repeat(wk), repeat(wv)]))
        mha.w_o.weight.copy_(gqa.w_o.weight)
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        torch.testing.assert_close(gqa(x)[0], mha(x)[0], rtol=1e-5, atol=1e-6)


def test_grouped_query_attention_caches_the_key_value_heads():
    torch.manual_seed(0)
    net = TransformerNN(_params(n_kv_heads=2)).eval()
    tokens = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
    with torch.no_grad():
        full = net(tokens)
        logits, cache = net.forward_with_cache(tokens[:, :5])
        assert cache[0][0].shape == (1, 2, 5, 8)
        pieces = [logits]
        for index in range(5, 8):
            step, cache = net.forward_with_cache(tokens[:, index : index + 1], past_kvs=cache)
            pieces.append(step)
        torch.testing.assert_close(torch.cat(pieces, dim=1), full, rtol=1e-5, atol=1e-5)
        wrong = [(torch.zeros(1, 4, 1, 8), torch.zeros(1, 4, 1, 8)) for _ in range(2)]
        with pytest.raises(ValueError, match=re.escape("past_kvs layer 0 head count must be 2, got 4")):
            net.forward_with_cache(tokens[:, :1], past_kvs=wrong)


# ---------------- norm (FEAT-172) ----------------


def test_norm_is_omitted_from_state_at_its_default_and_round_trips():
    assert "norm" not in _params().state()
    dyt = _params(norm="dyt")
    assert dyt.state()["norm"] == "dyt"
    assert NNTransformerParams.from_state(dyt.state()) == dyt


@pytest.mark.parametrize("kind", ["layer", "RMS", None, 1])
def test_norm_must_be_a_known_kind(kind):
    with pytest.raises(ValueError, match="NNTransformerParams.norm must be one of"):
        _params(norm=kind)


def test_dyt_replaces_every_block_and_output_norm():
    net = TransformerNN(_params(norm="dyt", qk_norm=True))
    norms = [net.blocks[0].norm1, net.blocks[0].norm2, net.blocks[1].norm1, net.blocks[1].norm2, net.norm_out]
    assert all(type(m) is DyT for m in norms)
    assert all(m.alpha.item() == DYT_ALPHA_INIT == 0.5 for m in norms)
    assert type(net.blocks[0].attn.q_norm) is RMSNorm  # QK-norm stays an RMSNorm over each head
    assert {"blocks.0.norm1.alpha", "blocks.0.norm1.weight", "blocks.0.norm1.bias"} <= set(net.state_dict())


def test_dyt_computes_weight_times_tanh_of_alpha_x_plus_bias():
    torch.manual_seed(0)
    norm = DyT(8, alpha_init=0.7)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
        norm.bias.uniform_(-0.5, 0.5)
    x = torch.randn(2, 3, 8)
    torch.testing.assert_close(norm(x), norm.weight * torch.tanh(0.7 * x) + norm.bias)
    assert norm.half()(x.half()).dtype == torch.float16


def test_a_trained_dyt_alpha_survives_a_checkpoint_reload(tmp_path):
    model = NNModel(net_params=_params(norm="dyt"), params=_model_params())
    with torch.no_grad():
        for module in model.net.modules():
            if isinstance(module, DyT):
                module.alpha.fill_(2.0)
    path = tmp_path / "dyt.ckpt"
    NNCheckpoint(
        idp=None, model_params=model.params, net_params=model.net_params, net_state=model.net.state_dict()
    ).to_file(str(path))
    loaded = NNCheckpoint.from_file(str(path))
    assert loaded is not None
    restored = NNModel.from_checkpoint(loaded)
    assert restored.net_params.norm == "dyt"
    assert [m.alpha.item() for m in restored.net.modules() if isinstance(m, DyT)] == [2.0] * 5


def test_dyt_cached_decoding_matches_the_full_forward():
    torch.manual_seed(0)
    net = TransformerNN(_params(norm="dyt")).eval()
    tokens = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
    with torch.no_grad():
        full = net(tokens)
        logits, cache = net.forward_with_cache(tokens[:, :5])
        steps = [logits]
        for i in range(5, 8):
            logits, cache = net.forward_with_cache(tokens[:, i : i + 1], past_kvs=cache)
            steps.append(logits)
    torch.testing.assert_close(torch.cat(steps, dim=1), full, rtol=1e-5, atol=1e-5)


# ---------------- activation_checkpointing (FEAT-173) ----------------


def test_activation_checkpointing_is_omitted_from_state_at_its_default_and_round_trips():
    assert "activation_checkpointing" not in _params().state()
    on = _params(activation_checkpointing=True)
    assert on.state()["activation_checkpointing"] is True
    assert NNTransformerParams.from_state(on.state()) == on
    run = NNRun(net=on, model=_model_params(), train=NNTrainParams(n_epochs=1))
    assert run.id != PINNED_DEFAULT_RUN_ID  # a recorded setting, like save_phase_checkpoints


def test_activation_checkpointing_must_be_a_bool():
    with pytest.raises(ValueError, match="NNTransformerParams.activation_checkpointing must be a bool"):
        _params(activation_checkpointing="yes")


@pytest.mark.parametrize("dropout", [0.0, 0.1])
def test_activation_checkpointing_gives_the_same_loss_and_gradients(dropout):
    """Checkpointed blocks recompute their activations during backward, with
    the dropout masks replayed: the loss and every gradient are bit-identical."""
    results = []
    for checkpointing in (False, True):
        torch.manual_seed(0)
        params = _params(attn_dropout=dropout, resid_dropout=dropout, activation_checkpointing=checkpointing)
        net = TransformerNN(params).train()
        tokens = torch.randint(0, 32, (4, 12), generator=torch.Generator().manual_seed(1))
        torch.manual_seed(2)
        loss = F.cross_entropy(net(tokens[:, :-1]).reshape(-1, 32), tokens[:, 1:].reshape(-1))
        loss.backward()
        results.append((loss.detach(), {n: p.grad.clone() for n, p in net.named_parameters()}))
    (loss_a, grads_a), (loss_b, grads_b) = results
    assert torch.equal(loss_a, loss_b)
    assert grads_a.keys() == grads_b.keys() and all(torch.equal(grads_a[n], grads_b[n]) for n in grads_a)


def test_activation_checkpointing_runs_only_when_training_with_autograd(monkeypatch):
    import nnx.nn.net.transformer_layers as layers

    calls = []
    real = layers.checkpoint
    monkeypatch.setattr(layers, "checkpoint", lambda *a, **k: calls.append(1) or real(*a, **k))
    net = TransformerNN(_params(activation_checkpointing=True))
    tokens = torch.tensor([[1, 2, 3, 4]])
    net.train()
    net(tokens)
    assert len(calls) == 2  # one per block
    with torch.no_grad():
        net(tokens)
    net.eval()
    net(tokens)
    net.forward_with_cache(tokens)
    assert len(calls) == 2


def test_activation_checkpointing_keeps_fewer_tensors_for_backward():
    def saved_bytes(checkpointing: bool) -> int:
        torch.manual_seed(0)
        net = TransformerNN(_params(n_layers=4, activation_checkpointing=checkpointing)).train()
        kept: list[int] = []

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            if not isinstance(tensor, torch.nn.Parameter):
                kept.append(tensor.numel() * tensor.element_size())
            return tensor

        tokens = torch.randint(0, 32, (8, 16), generator=torch.Generator().manual_seed(1))
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            net(tokens).sum().backward()
        return sum(kept)

    assert saved_bytes(True) < 0.25 * saved_bytes(False)  # measured 137216 vs 1906176 bytes (0.072)


@pytest.fixture
def bidirectional_spec():
    """FIX-200: a registered factory that returns a ``causal=False`` TransformerNN (``net_params`` is None)."""
    register_model_factory("tests.bidirectional_lm", 1, lambda config: TransformerNN(_params(causal=False)))
    try:
        yield ModelSpec("tests.bidirectional_lm", 1)
    finally:
        unregister_model_factory("tests.bidirectional_lm", 1)


def test_generative_nn_model_refuses_a_registered_bidirectional_net(bidirectional_spec):
    with pytest.raises(ValueError, match="GenerativeNNModel decodes left to right"):
        GenerativeNNModel(params=NNModelParams(net=bidirectional_spec, loss=Losses.CROSS_ENTROPY))


def test_the_causal_lm_task_refuses_a_registered_or_hosted_bidirectional_net(bidirectional_spec):
    from nnx.lm_tasks import CausalLMTask, LMTaskError

    task = CausalLMTask(vocab_size=32)
    inputs, targets = task.split(torch.tensor([[1, 2, 3, 4]]))[:2]
    registered = NNModel(params=NNModelParams(net=bidirectional_spec, loss=Losses.CROSS_ENTROPY))
    hosted = NNModel(module=TransformerNN(_params(causal=False)), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    for model in (registered, hosted):
        assert model.net_params is None
        with pytest.raises(LMTaskError, match="needs a causal net"):
            task.objective().check_run(model, optimizers={}, callbacks=[])
        with pytest.raises(LMTaskError, match="needs a causal net"):
            task.logits(model, inputs, targets)
    causal = NNModel(module=TransformerNN(_params()), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    task.objective().check_run(causal, optimizers={}, callbacks=[])
    assert task.logits(causal, inputs, targets).shape == (1, 3, 32)


# --- FIX-218: one check for every entry point that needs a causal LM ---


class _Compiled(torch.nn.Module):  # the shape of torch.compile's wrapper
    def __init__(self, module):
        super().__init__()
        self._orig_mod = module

    def forward(self, tokens):
        return self._orig_mod(tokens)


def _hosted(net: torch.nn.Module) -> NNModel:
    return NNModel(module=net, params=NNModelParams(loss=Losses.CROSS_ENTROPY))


@pytest.mark.parametrize("wrap", [lambda tuner: tuner, _Compiled], ids=["prompt-tuner", "compiled-prompt-tuner"])
def test_the_causal_lm_task_refuses_a_prompt_tuned_bidirectional_net(wrap):
    from nnx.lm_tasks import CausalLMTask, LMTaskError

    task = CausalLMTask(vocab_size=32)
    inputs, targets = task.split(torch.tensor([[1, 2, 3, 4]]))[:2]
    model = _hosted(wrap(PromptTuner(TransformerNN(_params(causal=False)), n_prompt_tokens=2)))
    with pytest.raises(LMTaskError, match="needs a causal net"):
        task.objective().check_run(model, optimizers={}, callbacks=[])
    with pytest.raises(LMTaskError, match="needs a causal net"):
        task.logits(model, inputs, targets)
    causal = _hosted(wrap(PromptTuner(TransformerNN(_params()), n_prompt_tokens=2)))
    task.objective().check_run(causal, optimizers={}, callbacks=[])
    assert task.logits(causal, inputs, targets).shape == (1, 3, 32)


def test_only_a_net_nnx_can_tell_is_read_as_bidirectional():
    from nnx._causal import net_sees_future_tokens, sees_future_tokens

    class Reranker(torch.nn.Module):  # a module of the user's that holds bidirectional encoders
        def __init__(self):
            super().__init__()
            self.encoder = TransformerNN(_params(causal=False))
            self.model = TransformerNN(_params(causal=False))  # PromptTuner's attribute name, on another class

    bidirectional = TransformerNN(_params(causal=False))
    tuned = PromptTuner(TransformerNN(_params(causal=False)), n_prompt_tokens=2)
    for net in (bidirectional, _Compiled(bidirectional), tuned, _Compiled(tuned)):
        assert net_sees_future_tokens(net) and sees_future_tokens(_hosted(net))
    for net in (TransformerNN(_params()), PromptTuner(TransformerNN(_params()), n_prompt_tokens=2), Reranker()):
        assert not net_sees_future_tokens(net) and not sees_future_tokens(_hosted(net))
    assert sees_future_tokens(NNModel(net_params=_params(causal=False), params=_model_params()))
    assert not sees_future_tokens(NNModel(net_params=_params(), params=_model_params()))
    assert not net_sees_future_tokens(None) and not sees_future_tokens(object())
