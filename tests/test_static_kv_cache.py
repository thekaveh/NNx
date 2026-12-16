"""FEAT-167: StaticKVCache, a preallocated KV cache for ``TransformerNN.forward_with_cache``.

The static cache writes each step's keys and values into buffers allocated once; its logits and tokens are
bit-identical to the tuple cache's (``torch.equal``).
"""

from __future__ import annotations

import pytest
import torch

from nnx import (
    Devices,
    GenerativeNNModel,
    Losses,
    Nets,
    NNModelParams,
    NNTransformerParams,
    PrefixTuner,
    StaticKVCache,
    TransformerNN,
    set_seed,
)

VOCAB = 50


def _params(window: int = 32, n_layers: int = 2) -> NNTransformerParams:
    return NNTransformerParams(
        input_dim=VOCAB,
        output_dim=VOCAB,
        vocab_size=VOCAB,
        dropout_prob=0.0,
        n_layers=n_layers,
        n_heads=2,
        d_model=16,
        ffn_mult=2,
        max_seq_len=window,
    )


def _net(window: int = 32, n_layers: int = 2) -> TransformerNN:
    torch.manual_seed(0)
    return TransformerNN(_params(window, n_layers)).eval()


def _model(window: int = 32) -> GenerativeNNModel:
    set_seed(0)
    return GenerativeNNModel(
        net_params=_params(window),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _decode(net: TransformerNN, prompt: torch.Tensor, steps: int, past):
    """Prefill ``prompt`` in chunks of 3 tokens, then feed ``steps`` greedy tokens one at a time; every logits
    tensor and the final cache."""
    outputs: list[torch.Tensor] = []
    cache = past
    with torch.no_grad():
        for start in range(0, prompt.size(1), 3):
            logits, cache = net.forward_with_cache(prompt[:, start : start + 3], past_kvs=cache)
            outputs.append(logits)
        for _ in range(steps):
            token = outputs[-1][:, -1:].argmax(-1)
            logits, cache = net.forward_with_cache(token, past_kvs=cache)
            outputs.append(logits)
    return outputs, cache


def test_a_static_cache_gives_the_tuple_cache_outputs():
    net = _net()
    prompt = torch.randint(0, VOCAB, (3, 8), generator=torch.Generator().manual_seed(1))
    tuple_out, _ = _decode(net, prompt, 12, None)
    static_out, cache = _decode(net, prompt, 12, StaticKVCache(20))
    assert len(tuple_out) == len(static_out) == 3 + 12
    assert all(torch.equal(a, b) for a, b in zip(tuple_out, static_out, strict=True))
    assert cache.length == 20 and len(cache.keys) == 2
    assert cache.keys[0].shape == (3, 2, 20, 8)


def test_a_static_cache_gives_the_tuple_cache_outputs_on_padded_rows():
    net = _net()
    tokens = torch.tensor([[0, 0, 5, 9, 2], [7, 1, 3, 3, 8]])

    def run(past):
        mask = tokens.ne(0)
        outputs = []
        with torch.no_grad():
            logits, cache = net.forward_with_cache(tokens, past_kvs=past, attention_mask=mask)
            outputs.append(logits)
            for _ in range(4):
                token = logits[:, -1:].argmax(-1)
                mask = torch.cat([mask, torch.ones(2, 1, dtype=torch.bool)], dim=1)
                logits, cache = net.forward_with_cache(token, past_kvs=cache, attention_mask=mask)
                outputs.append(logits)
        return outputs

    tuple_out, static_out = run(None), run(StaticKVCache(9))
    assert len(tuple_out) == len(static_out) == 5
    assert all(torch.equal(a, b) for a, b in zip(tuple_out, static_out, strict=True))


def test_the_buffers_are_written_in_place_and_reset_keeps_them():
    net = _net()
    prompt = torch.tensor([[4, 8, 15, 16]])
    cache = StaticKVCache(16)
    with torch.no_grad():
        logits, returned = net.forward_with_cache(prompt, past_kvs=cache)
        assert returned is cache
        pointer = cache.keys[0].data_ptr()
        for _ in range(4):
            logits, returned = net.forward_with_cache(logits[:, -1:].argmax(-1), past_kvs=cache)
            assert returned is cache and cache.keys[0].data_ptr() == pointer
        cache.reset()
        assert cache.length == 0 and cache.keys[0].data_ptr() == pointer
        fresh, _ = net.forward_with_cache(prompt, past_kvs=cache)
        expected, _ = net.forward_with_cache(prompt)
    assert torch.equal(fresh, expected)
    assert cache.keys[0].data_ptr() == pointer


@pytest.mark.parametrize(
    "decoding",
    [{"temperature": 0.0}, {"top_k": 8, "seed": 3}, {"top_p": 0.9, "seed": 5}],
    ids=["greedy", "top_k", "top_p"],
)
def test_generate_ids_and_sample_emit_the_tuple_cache_tokens(monkeypatch, decoding):
    model = _model(window=16)  # 40 new tokens slide the window, so the cache is rebuilt
    prompts = [[3, 1, 4], [1, 5, 9, 2, 6]]
    static_ids = model.generate_ids([1, 2, 3], max_new_tokens=40, **decoding)
    static_batch = model.sample(prompts, num_generations=2, max_new_tokens=10, **decoding)
    monkeypatch.setattr(GenerativeNNModel, "_static_kv_cache", lambda self, capacity: None)
    tuple_ids = model.generate_ids([1, 2, 3], max_new_tokens=40, **decoding)
    tuple_batch = model.sample(prompts, num_generations=2, max_new_tokens=10, **decoding)
    assert static_ids == tuple_ids
    assert torch.equal(static_batch.completion_ids, tuple_batch.completion_ids)
    assert torch.equal(static_batch.logprobs, tuple_batch.logprobs)


def test_generate_allocates_the_prompt_plus_new_tokens(monkeypatch):
    model = _model(window=32)
    capacities: list[int] = []
    original = GenerativeNNModel._static_kv_cache

    def spy(self, capacity):
        capacities.append(capacity)
        return original(self, capacity)

    monkeypatch.setattr(GenerativeNNModel, "_static_kv_cache", spy)
    model.generate_ids([1, 2, 3], max_new_tokens=5)
    model.generate_ids([1, 2, 3], max_new_tokens=50)
    model.sample([[1, 2], [3, 4, 5]], max_new_tokens=6)
    assert capacities == [8, 32, 9]


def test_a_prefix_tuned_net_keeps_the_tuple_cache():
    model = _model(window=32)
    PrefixTuner(model.net, n_prefix=2)
    assert model._static_kv_cache(8) is None
    assert len(model.generate_ids([1, 2, 3], max_new_tokens=4)) == 4
    with pytest.raises(ValueError, match="a StaticKVCache needs TransformerNN's own attention forward"):
        model.net.forward_with_cache(torch.tensor([[1, 2]]), past_kvs=StaticKVCache(4))


def test_static_cache_refusals():
    with pytest.raises(ValueError, match="StaticKVCache requires capacity to be an integer >= 1"):
        StaticKVCache(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="StaticKVCache requires capacity >= 1, got 0"):
        StaticKVCache(0)
    net = _net()
    cache = StaticKVCache(4)
    with torch.no_grad():
        net.forward_with_cache(torch.tensor([[1, 2, 3]]), past_kvs=cache)
        with pytest.raises(ValueError, match="= 5 exceeds the StaticKVCache capacity of 4"):
            net.forward_with_cache(torch.tensor([[4, 5]]), past_kvs=cache)
        with pytest.raises(ValueError, match="the StaticKVCache holds batch size 1, got 2"):
            net.forward_with_cache(torch.tensor([[4], [5]]), past_kvs=cache)
        with pytest.raises(ValueError, match="= 9 exceeds max_seq_len=8"):
            _net(window=8).forward_with_cache(torch.arange(9).unsqueeze(0), past_kvs=StaticKVCache(16))
        assert cache.length == 3  # every refusal is checked before the first write
        with pytest.raises(ValueError, match="the StaticKVCache holds 2 layers but the model has 3"):
            _net(n_layers=3).forward_with_cache(torch.tensor([[1]]), past_kvs=cache)


# FIX-199: a reused cache must match the model's head layout, and the cache refuses autograd.

_TOKENS = torch.randint(0, VOCAB, (2, 6), generator=torch.Generator().manual_seed(2))


def _net_with(d_model: int = 32, **options) -> TransformerNN:
    torch.manual_seed(0)
    return TransformerNN(
        NNTransformerParams(
            input_dim=VOCAB,
            output_dim=VOCAB,
            vocab_size=VOCAB,
            dropout_prob=0.0,
            n_layers=2,
            n_heads=4,
            d_model=d_model,
            ffn_mult=2,
            max_seq_len=16,
            **options,
        )
    ).eval()


def _snapshot(cache: StaticKVCache) -> list[torch.Tensor]:
    return [buffer.clone() for buffer in cache.keys + cache.values]


def test_a_cache_with_another_head_count_is_refused_before_any_write():
    cache = StaticKVCache(8)
    with torch.no_grad():
        _net_with(n_kv_heads=2).forward_with_cache(_TOKENS, past_kvs=cache)
    cache.reset()
    before = _snapshot(cache)
    with (
        torch.no_grad(),
        pytest.raises(ValueError, match="the StaticKVCache holds 2 key/value heads, but the model has 1"),
    ):
        _net_with(n_kv_heads=1).forward_with_cache(_TOKENS, past_kvs=cache)
    assert cache.length == 0
    assert all(torch.equal(a, b) for a, b in zip(before, _snapshot(cache), strict=True))


def test_a_cache_with_another_head_size_is_refused_before_any_write():
    cache = StaticKVCache(8)
    with torch.no_grad():
        _net_with(d_model=32).forward_with_cache(_TOKENS, past_kvs=cache)  # head size 32 / 4 = 8
    before = _snapshot(cache)
    with torch.no_grad(), pytest.raises(ValueError, match="the StaticKVCache holds head size 8, but the model's is 4"):
        _net_with(d_model=16).forward_with_cache(_TOKENS[:, :1], past_kvs=cache)  # head size 16 / 4 = 4
    assert cache.length == 6
    assert all(torch.equal(a, b) for a, b in zip(before, _snapshot(cache), strict=True))


def test_a_static_cache_is_refused_while_the_net_records_gradients():
    net = _net().train()
    cache = StaticKVCache(8)
    with pytest.raises(ValueError, match=r"a StaticKVCache is written in place .* torch\.no_grad\(\)"):
        net.forward_with_cache(_TOKENS[:, :4], past_kvs=cache)
    assert cache.length == 0 and cache.keys == []


def test_a_static_cache_runs_with_grad_enabled_when_no_parameter_requires_grad():
    net = _net().requires_grad_(False)
    cache = StaticKVCache(8)
    logits, _ = net.forward_with_cache(_TOKENS[:, :4], past_kvs=cache)
    expected, _ = net.forward_with_cache(_TOKENS[:, :4])
    assert torch.equal(logits, expected) and cache.length == 4


def test_the_tuple_cache_still_backpropagates_through_cached_calls():
    net = _net().train()
    logits, past = net.forward_with_cache(_TOKENS[:, :4])
    more, past = net.forward_with_cache(_TOKENS[:, 4:5], past_kvs=past)
    (logits.sum() + more.sum()).backward()
    assert net.tok_embed.weight.grad is not None
