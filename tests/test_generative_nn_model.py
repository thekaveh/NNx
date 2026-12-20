"""Tests for GenerativeNNModel.generate() — greedy + sampling LM decoding.

Covers:
  * Logits processors (temperature, top-k, top-p, repetition penalty)
    against hand-computed logits, and their composition order.
  * Greedy reproducibility, and KV-cache vs full-recompute parity of
    outputs and per-step logits, including sliding-window overflow.
  * Same-seed sampling reproducibility.
  * ``stop`` strings, the ``max_new_tokens`` cap, the ``on_token``
    callback, and training-mode restoration.
"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("tokenizers")

from nnx.generation.logits_processors import (  # noqa: E402
    RepetitionPenalty,
    TemperatureScaling,
    TopKFilter,
    TopPFilter,
    apply_chain,
)
from nnx.nn.enum.devices import Devices  # noqa: E402
from nnx.nn.enum.losses import Losses  # noqa: E402
from nnx.nn.enum.nets import Nets  # noqa: E402
from nnx.nn.generative_nn_model import GenerativeNNModel  # noqa: E402
from nnx.nn.params.nn_model_params import NNModelParams  # noqa: E402
from nnx.nn.params.nn_tokenizer_params import NNTokenizerParams, train_bpe  # noqa: E402
from nnx.nn.params.nn_transformer_params import NNTransformerParams  # noqa: E402

# ---------------- Helpers ----------------


def _make_tokenizer(tmp_path):
    corpus = [
        "the cat sat on the mat",
        "the dog ran in the park",
        "the fox jumps over the lazy dog",
        "the world is round",
        "hello world hello there",
    ]
    tk = train_bpe(files=None, texts=corpus, vocab_size=64, special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"])
    path = tmp_path / "tok.json"
    return NNTokenizerParams.of(tokenizer=tk, path=str(path))


def _make_model(tokenizer: NNTokenizerParams) -> GenerativeNNModel:
    net_params = NNTransformerParams(
        input_dim=tokenizer.vocab_size,
        output_dim=tokenizer.vocab_size,
        dropout_prob=0.0,
        vocab_size=tokenizer.vocab_size,
        n_layers=2,
        n_heads=2,
        d_model=16,
        ffn_mult=2,
        max_seq_len=32,
    )
    model_params = NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    return GenerativeNNModel(net_params=net_params, params=model_params, tokenizer=tokenizer)


def _pick_stop_string(free_run: str, prompt: str = "the") -> str:
    """Pick a stop string from an unconstrained greedy run so that it
    first appears strictly before the run's last emitted word.

    A ``stop=`` run that honours the string then decodes strictly fewer
    tokens than the free run, which is what a stop test must observe.
    A word that first appears after the first one is preferred, so the
    incremental decode loop (not only the cached prefill step) is the
    step that halts.
    """
    words = free_run[len(prompt) :].split()
    assert len(words) > 1, f"fixture degenerate: free run {free_run!r} is too short to stop early"
    for i in range(1, len(words) - 1):
        if words[i] not in " ".join(words[:i]):
            return words[i]
    return words[0]


# ---------------- LogitsProcessor unit tests ----------------


def test_temperature_scaling_divides_logits():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    out = TemperatureScaling(temperature=2.0)(logits, token_history=[])
    expected = torch.tensor([[0.5, 1.0, 1.5]])
    assert torch.allclose(out, expected)


def test_temperature_zero_returns_argmax_one_hot_via_inf():
    """temperature=0 is greedy. We implement it by mapping to +inf on
    the argmax position so the downstream softmax picks it
    deterministically."""
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    out = TemperatureScaling(temperature=0.0)(logits, token_history=[])
    # Argmax (index 2) should be +inf; others -inf (or any value that
    # softmaxes to ~0 — we use -inf).
    assert torch.isinf(out[0, 2]) and out[0, 2] > 0
    assert torch.isinf(out[0, 0]) and out[0, 0] < 0
    assert torch.isinf(out[0, 1]) and out[0, 1] < 0


def test_top_k_filter_keeps_only_top_k_logits():
    logits = torch.tensor([[1.0, 5.0, 2.0, 4.0, 3.0]])
    out = TopKFilter(top_k=2)(logits, token_history=[])
    # Top-2: indices 1 (5.0) and 3 (4.0). Others must be -inf.
    assert out[0, 1].item() == 5.0
    assert out[0, 3].item() == 4.0
    assert torch.isinf(out[0, 0]) and out[0, 0] < 0
    assert torch.isinf(out[0, 2]) and out[0, 2] < 0
    assert torch.isinf(out[0, 4]) and out[0, 4] < 0


def test_top_p_filter_keeps_smallest_cumulative_p_set():
    # A near-uniform distribution where top-p=0.5 should retain just the
    # top-most token (50% of mass already on the largest).
    logits = torch.tensor([[0.0, 10.0, 0.1]])  # huge prob on idx 1
    out = TopPFilter(top_p=0.5)(logits, token_history=[])
    # idx 1 must survive; the rest get pushed to -inf.
    assert out[0, 1].item() == 10.0
    assert torch.isinf(out[0, 0]) and out[0, 0] < 0
    assert torch.isinf(out[0, 2]) and out[0, 2] < 0


def test_repetition_penalty_divides_logits_for_seen_tokens():
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    history = [1, 3]
    out = RepetitionPenalty(penalty=2.0)(logits, token_history=history)
    # Positions 1 and 3 should be divided by 2 (their logits are positive).
    assert out[0, 1].item() == 1.0  # 2.0 / 2.0
    assert out[0, 3].item() == 2.0  # 4.0 / 2.0
    # Untouched positions:
    assert out[0, 0].item() == 1.0
    assert out[0, 2].item() == 3.0


def test_repetition_penalty_multiplies_negative_logits():
    """For negative logits, the penalty MULTIPLIES (so the magnitude
    grows) — the standard HF repetition-penalty trick."""
    logits = torch.tensor([[-2.0, -4.0]])
    out = RepetitionPenalty(penalty=2.0)(logits, token_history=[0])
    # idx 0: negative, multiply by 2 → -4.0
    assert out[0, 0].item() == -4.0
    # idx 1: not in history, untouched
    assert out[0, 1].item() == -4.0


def test_apply_chain_runs_processors_in_order():
    logits = torch.tensor([[1.0, 5.0, 2.0, 4.0, 3.0]])
    # TopK=2 then Temperature=2: should yield {1: 2.5, 3: 2.0, rest: -inf}.
    out = apply_chain(
        logits,
        token_history=[],
        processors=[TopKFilter(top_k=2), TemperatureScaling(temperature=2.0)],
    )
    assert out[0, 1].item() == 2.5  # 5/2
    assert out[0, 3].item() == 2.0  # 4/2


# ---------------- generate() integration ----------------


def test_generate_restores_training_mode_after_call(tmp_path):
    """``GenerativeNNModel.generate`` must leave ``self.net.training``
    exactly as it found it. The 5 sibling inference helpers
    (NNModel.predict / evaluate, diffusion.sample, embed_texts) and the
    test_inference_helpers_preserve_training_mode.py file cover the
    same invariant for everything that doesn't need the ``tokenizers``
    extra; generate() needs it, so the round-trip lives here.

    Without the try/finally restore in generate(), a caller doing the
    common train → generate → train-more pattern would silently leave
    the model in ``.eval()`` mode after the helper returns, disabling
    Dropout masking and BatchNorm running-stats updates on the next
    training step.
    """
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(0)
    model = _make_model(tokenizer)

    # Caller in train() → must stay in train() after generate.
    model.net.train()
    assert model.net.training is True
    _ = model.generate(prompt="the", max_new_tokens=4, temperature=0.0)
    assert model.net.training is True, "generate() did not restore train() mode"

    # Caller in eval() → must stay in eval() after generate.
    model.net.eval()
    assert model.net.training is False
    _ = model.generate(prompt="the", max_new_tokens=4, temperature=0.0)
    assert model.net.training is False, "generate() flipped eval() caller into train()"


def test_generate_deterministic_greedy_is_reproducible(tmp_path):
    """Greedy generate() (temperature=0) is fully deterministic — same
    prompt, same model, same call → same output. This is the regression
    test the LM-path contract calls out specifically."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(42)
    model = _make_model(tokenizer)
    out_a = model.generate(prompt="the", max_new_tokens=8, temperature=0.0)
    out_b = model.generate(prompt="the", max_new_tokens=8, temperature=0.0)
    assert out_a == out_b
    # And the output is a string longer than the prompt.
    assert isinstance(out_a, str)
    assert len(out_a) >= len("the")


def test_generate_refuses_a_bool_top_p(tmp_path):
    model = _make_model(_make_tokenizer(tmp_path))
    with pytest.raises(ValueError, match="TopPFilter requires top_p"):
        model.generate(prompt="the", max_new_tokens=4, top_p=True)


def test_generate_sampling_is_reproducible_with_same_seed(tmp_path):
    """Same-seed sampling reproducibility — the other LM-path
    reproducibility requirement. Two calls with the same seed must
    produce identical outputs even with temperature > 0."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(0)
    model = _make_model(tokenizer)

    out_a = model.generate(prompt="the", max_new_tokens=6, temperature=1.0, top_k=10, seed=123)
    out_b = model.generate(prompt="the", max_new_tokens=6, temperature=1.0, top_k=10, seed=123)
    assert out_a == out_b


def test_generate_sampling_different_seeds_can_differ(tmp_path):
    """Sanity: different seeds CAN produce different outputs (not
    asserting they always do — for a tiny model collisions are possible
    — but on average they should). We just sanity-check that the seed
    is actually consumed."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(0)
    model = _make_model(tokenizer)
    seen = {model.generate(prompt="the", max_new_tokens=4, temperature=2.0, top_k=20, seed=s) for s in range(20)}
    assert len(seen) > 1


def test_generate_stops_at_max_new_tokens(tmp_path):
    """Hard cap: max_new_tokens limits the output length. We assert that
    the decoded output (after stripping the prompt) contains at most
    max_new_tokens tokens worth of new content."""
    tokenizer = _make_tokenizer(tmp_path)
    model = _make_model(tokenizer)
    prompt_ids = tokenizer.encode("the")
    out = model.generate(prompt="the", max_new_tokens=3, temperature=0.0)
    # Re-encode the output and check it has at most prompt_len + 3 tokens.
    out_ids = tokenizer.encode(out)
    assert len(out_ids) <= len(prompt_ids) + 3


def test_generate_respects_max_seq_len(tmp_path):
    """If the prompt + max_new_tokens would exceed max_seq_len, the
    generator must truncate the context window rather than crash."""
    tokenizer = _make_tokenizer(tmp_path)
    # Make the model with a small max_seq_len.
    net_params = NNTransformerParams(
        input_dim=tokenizer.vocab_size,
        output_dim=tokenizer.vocab_size,
        dropout_prob=0.0,
        vocab_size=tokenizer.vocab_size,
        n_layers=1,
        n_heads=2,
        d_model=16,
        ffn_mult=2,
        max_seq_len=8,
    )
    model_params = NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    model = GenerativeNNModel(net_params=net_params, params=model_params, tokenizer=tokenizer)
    # Prompt is ~5 BPE tokens; ask for 20 new — total far exceeds 8.
    out = model.generate(
        prompt="the cat sat on the mat",
        max_new_tokens=20,
        temperature=0.0,
    )
    assert isinstance(out, str)


def test_generate_accepts_logits_chain_kwarg(tmp_path):
    """When `logits_chain=` is provided, generate() uses it directly
    instead of constructing the inline chain from kwargs. The output
    should be deterministic given the same seed + chain + prompt."""
    from nnx import LogitsChain

    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(0)
    model = _make_model(tokenizer)

    # Build a chain with the same shape generate() would build for
    # the default-ish kwargs.
    chain = LogitsChain.builder().top_k(10).temperature(1.0).build()

    out_a = model.generate(prompt="the", max_new_tokens=4, logits_chain=chain, seed=123)
    out_b = model.generate(prompt="the", max_new_tokens=4, logits_chain=chain, seed=123)

    # Same chain + seed + prompt → identical output.
    assert out_a == out_b
    # Output is a non-empty string at least as long as the prompt.
    assert isinstance(out_a, str)
    assert len(out_a) >= len("the")


def test_generate_logits_chain_matches_equivalent_inline_kwargs(tmp_path):
    """A `logits_chain=` matching the inline-kwargs path must produce
    the SAME output as the inline-kwargs call with equivalent
    parameters (top_k + temperature). This proves the chain is
    actually being used by generate() — a regression that silently
    dropped `logits_chain=` and fell through to the inline path would
    still produce a valid string in test_generate_accepts_logits_chain_kwarg,
    but would diverge HERE if the inline-kwargs path differs from the
    chain path in any way."""
    from nnx import LogitsChain

    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(0)
    model = _make_model(tokenizer)

    chain = LogitsChain.builder().top_k(5).temperature(0.8).build()
    out_chain = model.generate(prompt="the", max_new_tokens=4, logits_chain=chain, seed=123)
    out_inline = model.generate(prompt="the", max_new_tokens=4, top_k=5, temperature=0.8, seed=123)

    assert out_chain == out_inline, (
        f"chain-path output ({out_chain!r}) diverges from inline-kwargs "
        f"output ({out_inline!r}) — the chain wiring in generate() may not "
        f"actually be using `logits_chain.processors`."
    )


def test_default_temperature_generate_matches_an_empty_chain(tmp_path):
    """generate()'s default temperature 1.0 is the identity (#578): the
    seeded text equals an empty chain's, through the kwargs, the builder
    and the ordered-pipeline routes."""
    from nnx import LogitsChain
    from nnx.generation.pipeline import LogitsStage, OrderedLogitsPipeline

    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(0)
    model = _make_model(tokenizer)

    empty = model.generate(prompt="the", max_new_tokens=8, logits_chain=LogitsChain(processors=[]), seed=7)
    assert model.generate(prompt="the", max_new_tokens=8, seed=7) == empty
    chain = LogitsChain.builder().temperature(1.0).build()
    assert model.generate(prompt="the", max_new_tokens=8, logits_chain=chain, seed=7) == empty
    pipeline = OrderedLogitsPipeline.of(LogitsStage.temperature(1.0))
    assert model.generate(prompt="the", max_new_tokens=8, logits_pipeline=pipeline, seed=7) == empty


# ---------------- KV-cache ----------------


def test_kv_cache_produces_same_output_as_full_forward(tmp_path):
    """Equivalence: KV-cached greedy decode must produce identical
    token sequences to the full-recompute path. This is the load-
    bearing correctness test for the cache path — if these diverge,
    the cache implementation has a bug (wrong RoPE offset, off-by-one
    on mask slicing, etc.)."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(7)
    model = _make_model(tokenizer)

    out_cached = model.generate(prompt="the", max_new_tokens=16, temperature=0.0, use_cache=True)
    out_full = model.generate(prompt="the", max_new_tokens=16, temperature=0.0, use_cache=False)
    assert out_cached == out_full


def test_float64_decoder_cache_parity_and_checkpoint_round_trip(tmp_path, rmsnorm_fp64_oracle):
    """FIX-026: a tiny double decoder keeps every RMSNorm in FP64 on both
    decode paths, greedy cached and full-recompute tokens agree, and the
    state-dict keys are unchanged (no new parameter or buffer) across a
    checkpoint save/reload that restores the FP64 weights exactly. Twenty
    new tokens take the context past the CPU SDPA vector width; on AVX2 an
    FP32 causal mask used to make the two decode paths diverge there (the
    logits-level guard for that bug is the TransformerNN FP64 test)."""
    from nnx.nn.params.nn_checkpoint import NNCheckpoint

    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(7)
    model = _make_model(tokenizer)
    float_keys = list(model.net.state_dict())
    model.net.double()
    assert list(model.net.state_dict()) == float_keys

    with rmsnorm_fp64_oracle(model.net) as norms:
        out_cached = model.generate(prompt="the", max_new_tokens=20, temperature=0.0, use_cache=True)
        out_full = model.generate(prompt="the", max_new_tokens=20, temperature=0.0, use_cache=False)
    assert out_cached == out_full
    # The GGUF writer exports layer_norm_rms_eps=1e-6 (a constant); the norms must still match it.
    assert all(norm.eps == 1e-6 for norm in norms)

    path = str(tmp_path / "double_decoder.ckpt")
    NNCheckpoint(
        idp=None, model_params=model.params, net_params=model.net_params, net_state=model.net.state_dict()
    ).to_file(path)
    loaded = NNCheckpoint.from_file(path)
    assert loaded is not None and list(loaded.net_state) == float_keys

    # from_checkpoint rebuilds in the default dtype (its strict load also
    # checks the key set); `.double()` plus an FP64 reload restores it exactly.
    restored = GenerativeNNModel.from_checkpoint(loaded, tokenizer=tokenizer)
    restored.net.double().load_state_dict(loaded.net_state)
    for name, value in model.net.state_dict().items():
        restored_value = restored.net.state_dict()[name]
        assert restored_value.dtype == torch.float64 and torch.equal(restored_value, value), name
    with rmsnorm_fp64_oracle(restored.net):
        assert restored.generate(prompt="the", max_new_tokens=20, temperature=0.0, use_cache=True) == out_cached


def test_kv_cache_matches_full_forward_under_sampling_with_seed(tmp_path):
    """Sampling-path equivalence — same seed, same prompt, both code
    paths should produce the same tokens. The sampler consumes the
    seeded RNG in the same order in both paths."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(0)
    model = _make_model(tokenizer)

    out_cached = model.generate(prompt="the", max_new_tokens=10, temperature=1.0, top_k=10, seed=123, use_cache=True)
    out_full = model.generate(prompt="the", max_new_tokens=10, temperature=1.0, top_k=10, seed=123, use_cache=False)
    assert out_cached == out_full


def test_generate_use_cache_false_is_back_compat(tmp_path):
    """``use_cache=False`` preserves the exact full-recompute behaviour
    — the output for the default-greedy case is the same one the
    existing `test_generate_deterministic_greedy_is_reproducible` covers."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(42)
    model = _make_model(tokenizer)
    a = model.generate(prompt="the", max_new_tokens=8, temperature=0.0, use_cache=False)
    b = model.generate(prompt="the", max_new_tokens=8, temperature=0.0, use_cache=False)
    assert a == b


def test_kv_cache_handles_sliding_window_overflow(tmp_path):
    """When prompt + new tokens exceed max_seq_len, the cache path
    must still produce the same tokens as the no-cache sliding window.
    This guards against an off-by-one in the cache-trim path."""
    tokenizer = _make_tokenizer(tmp_path)
    # Small window so we definitely overflow.
    net_params = NNTransformerParams(
        input_dim=tokenizer.vocab_size,
        output_dim=tokenizer.vocab_size,
        dropout_prob=0.0,
        vocab_size=tokenizer.vocab_size,
        n_layers=1,
        n_heads=2,
        d_model=16,
        ffn_mult=2,
        max_seq_len=8,
    )
    model_params = NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    torch.manual_seed(11)
    model = GenerativeNNModel(net_params=net_params, params=model_params, tokenizer=tokenizer)

    out_cached = model.generate(prompt="the cat sat on the mat", max_new_tokens=12, temperature=0.0, use_cache=True)
    out_full = model.generate(prompt="the cat sat on the mat", max_new_tokens=12, temperature=0.0, use_cache=False)
    assert out_cached == out_full


def test_kv_cache_logits_parity_across_window_overflow(tmp_path, monkeypatch):
    """Logits-level parity across the sliding-window overflow. The
    token-level overflow test above can pass by argmax luck while the
    underlying distributions drift — pre-fix, the cache path dropped
    the oldest RoPE-stamped k/v on overflow, pinning every later
    token's rotary offset at max_seq_len-1 and drifting the sampler's
    logits by ~0.5 on this fixture (argmax happened to agree). This
    test spies on the raw logits entering apply_chain (before
    TemperatureScaling — greedy's temperature=0 collapses them to ±inf
    one-hots that would mask the drift) and requires the cache and
    no-cache paths to produce the same distribution at every step."""
    import nnx.nn.generative_nn_model as gnm

    tokenizer = _make_tokenizer(tmp_path)
    net_params = NNTransformerParams(
        input_dim=tokenizer.vocab_size,
        output_dim=tokenizer.vocab_size,
        dropout_prob=0.0,
        vocab_size=tokenizer.vocab_size,
        n_layers=1,
        n_heads=2,
        d_model=16,
        ffn_mult=2,
        max_seq_len=8,
    )
    model_params = NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    torch.manual_seed(11)
    model = GenerativeNNModel(net_params=net_params, params=model_params, tokenizer=tokenizer)

    real_chain = gnm.apply_chain
    captured: dict[str, list[torch.Tensor]] = {"cache": [], "full": []}

    def _spy(key):
        def spy(logits, *, token_history, processors):
            captured[key].append(logits.detach().clone())
            return real_chain(logits, token_history=token_history, processors=processors)

        return spy

    kwargs = dict(prompt="the cat sat on the mat", max_new_tokens=16, temperature=0.0)
    monkeypatch.setattr(gnm, "apply_chain", _spy("cache"))
    model.generate(**kwargs, use_cache=True)
    monkeypatch.setattr(gnm, "apply_chain", _spy("full"))
    model.generate(**kwargs, use_cache=False)

    assert len(captured["cache"]) == len(captured["full"])
    for step, (a, b) in enumerate(zip(captured["cache"], captured["full"], strict=True)):
        assert torch.allclose(a, b, atol=1e-4), (
            f"sampler logits diverged at step {step}: max diff {(a - b).abs().max().item():.4f}"
        )


def test_kv_cache_incremental_to_rebuild_boundary_parity(tmp_path, monkeypatch):
    """Covers the incremental→rebuild transition the other overflow
    tests miss: with a 1-token prompt and max_seq_len=8, the first ~7
    decode steps take the incremental-append branch and the rest take
    the rebuild branch — the classic off-by-one site is the
    `cached_len + 1 > max_seq_len` boundary between them. Logits-level
    comparison vs the no-cache path at every step."""
    import nnx.nn.generative_nn_model as gnm

    tokenizer = _make_tokenizer(tmp_path)
    net_params = NNTransformerParams(
        input_dim=tokenizer.vocab_size,
        output_dim=tokenizer.vocab_size,
        dropout_prob=0.0,
        vocab_size=tokenizer.vocab_size,
        n_layers=1,
        n_heads=2,
        d_model=16,
        ffn_mult=2,
        max_seq_len=8,
    )
    model_params = NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    torch.manual_seed(5)
    model = GenerativeNNModel(net_params=net_params, params=model_params, tokenizer=tokenizer)

    real_chain = gnm.apply_chain
    captured: dict[str, list[torch.Tensor]] = {"cache": [], "full": []}

    def _spy(key):
        def spy(logits, *, token_history, processors):
            captured[key].append(logits.detach().clone())
            return real_chain(logits, token_history=token_history, processors=processors)

        return spy

    kwargs = dict(prompt="the", max_new_tokens=16, temperature=0.0)
    monkeypatch.setattr(gnm, "apply_chain", _spy("cache"))
    model.generate(**kwargs, use_cache=True)
    monkeypatch.setattr(gnm, "apply_chain", _spy("full"))
    model.generate(**kwargs, use_cache=False)

    assert len(captured["cache"]) == len(captured["full"])
    for step, (a, b) in enumerate(zip(captured["cache"], captured["full"], strict=True)):
        assert torch.allclose(a, b, atol=1e-4), (
            f"logits diverged at step {step}: max diff {(a - b).abs().max().item():.4f}"
        )


def test_generate_max_new_tokens_zero_emits_nothing(tmp_path):
    """max_new_tokens=0 must emit zero new tokens on BOTH decode paths.
    Pre-fix, the cache path's prefill unconditionally sampled one token
    before entering the loop, so it emitted 1 while the no-cache path
    emitted 0 — violating the documented hard cap and path parity."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(42)
    model = _make_model(tokenizer)
    expected = tokenizer.decode(tokenizer.encode("the"))
    out_cached = model.generate(prompt="the", max_new_tokens=0, temperature=0.0, use_cache=True)
    out_full = model.generate(prompt="the", max_new_tokens=0, temperature=0.0, use_cache=False)
    assert out_cached == expected
    assert out_full == expected


def test_generate_stop_string_halts_decoding(tmp_path):
    """`stop=` contract: generation halts early once a stop string
    appears in the decoded text, and the stop string is present in the
    output. We first run unconstrained to learn what the model emits,
    pick a substring from the generated continuation, then re-run with
    it as a stop string — deterministic because decoding is greedy."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(42)
    model = _make_model(tokenizer)

    free_run = model.generate(prompt="the", max_new_tokens=16, temperature=0.0)
    stop_str = _pick_stop_string(free_run)

    for use_cache in (True, False):
        out = model.generate(prompt="the", max_new_tokens=16, temperature=0.0, stop=[stop_str], use_cache=use_cache)
        # Halted on the token that completed the stop string: the
        # output is a strict prefix of the unconstrained run, and the
        # stop string occurs exactly once in the continuation.
        assert free_run.startswith(out)
        assert len(out) < len(free_run), f"stop={stop_str!r} did not halt decoding (use_cache={use_cache})"
        assert out[len("the") :].count(stop_str) == 1


# One-shot forms of a stop list (#559), and the tuple, which never was one.
_ONE_SHOT_STOPS = {
    "generator": lambda stops: (s for s in stops),
    "map": lambda stops: map(str, stops),
    "filter": lambda stops: filter(None, stops),
    "iter": iter,
    "tuple": tuple,
}


def _stop_counts(model, stop, use_cache: bool) -> int:
    """How many tokens a greedy ``stop=`` run hands ``on_token``."""
    emitted: list[int] = []
    model.generate(
        prompt="the", max_new_tokens=16, temperature=0.0, stop=stop, use_cache=use_cache, on_token=emitted.append
    )
    return len(emitted)


@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize("kind", list(_ONE_SHOT_STOPS))
def test_a_one_shot_stop_halts_at_the_list_forms_token(tmp_path, kind, use_cache):
    """#559: the stop check consumed a generator, ``map``, ``filter`` or
    ``iter()`` with ``all(...)``, so the decode loops never matched and ran
    to ``max_new_tokens``. Each now halts at the list form's token on both
    paths: for the first token (the cached path's prefill check) and for a
    string that first matches several tokens in."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(42)
    model = _make_model(tokenizer)
    free: list[int] = []
    free_run = model.generate(prompt="the", max_new_tokens=16, temperature=0.0, on_token=free.append)
    first, later = tokenizer.decode(free[:1]), _pick_stop_string(free_run)

    listed = [_stop_counts(model, [s], use_cache) for s in (first, later)]
    assert listed[0] == 1 and 1 < listed[1] < 16, f"fixture degenerate: list stops halted after {listed} tokens"
    one_shot = [_stop_counts(model, _ONE_SHOT_STOPS[kind]([s]), use_cache) for s in (first, later)]
    assert one_shot == listed


class _CountingStops:
    """An iterable of stop strings that counts how often it is iterated."""

    def __init__(self, stops: list[str]):
        self.stops, self.reads = stops, 0

    def __iter__(self):
        self.reads += 1
        return iter(self.stops)


@pytest.mark.parametrize("use_cache", [True, False])
def test_generate_reads_the_stop_iterable_once(tmp_path, use_cache):
    """#559: the check read the caller's ``stop``, then every decode step read
    it again. It is read once; the check and each step use that copy."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(42)
    model = _make_model(tokenizer)
    stop_str = _pick_stop_string(model.generate(prompt="the", max_new_tokens=16, temperature=0.0))

    stops = _CountingStops([stop_str])
    assert _stop_counts(model, stops, use_cache) == _stop_counts(model, [stop_str], use_cache) < 16
    assert stops.reads == 1
    missing = _CountingStops(["never-decoded"])
    assert _stop_counts(model, missing, use_cache) == 16 and missing.reads == 1


def test_kv_cache_speedup_at_long_context(tmp_path):
    """Performance regression test: the cache path should be measurably
    faster than the full-recompute path on a non-trivial generation.

    We use a small Transformer (4 layers, 64 d_model) generating 256
    new tokens so the O(T^2) vs O(T) cost gap is clearly visible (about
    3x on a laptop; 128 tokens left only ~1.8x, too little margin for a
    loaded 4-vCPU runner). The
    threshold is set conservatively (≥1.2x) because CPU timing on shared
    CI is noisy. This test makes no performance claim for other processors,
    context lengths, or workloads; it only guards against losing the useful
    work performed by the cache path.
    """
    import time

    tokenizer = _make_tokenizer(tmp_path)
    net_params = NNTransformerParams(
        input_dim=tokenizer.vocab_size,
        output_dim=tokenizer.vocab_size,
        dropout_prob=0.0,
        vocab_size=tokenizer.vocab_size,
        n_layers=4,
        n_heads=4,
        d_model=64,
        ffn_mult=4,
        max_seq_len=512,
    )
    model_params = NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    torch.manual_seed(3)
    model = GenerativeNNModel(net_params=net_params, params=model_params, tokenizer=tokenizer)

    # Warm both paths once so torch's JIT/lazy-init costs are excluded
    # from the timed regions.
    model.generate(prompt="the", max_new_tokens=2, temperature=0.0, use_cache=True)
    model.generate(prompt="the", max_new_tokens=2, temperature=0.0, use_cache=False)

    n_new = 256

    # The process's CPU time, not wall time: the suite runs in parallel
    # (pytest-xdist, FIX-031), and other workers' load stretches wall time
    # without changing the work this process does. The two paths are
    # interleaved and each takes its min over the repeats, so a load spike
    # cannot favour one path.
    def _cpu_time(use_cache: bool) -> float:
        t0 = time.process_time()
        model.generate(prompt="the", max_new_tokens=n_new, temperature=0.0, use_cache=use_cache)
        return time.process_time() - t0

    full_times, cached_times = [], []
    for _ in range(3):
        full_times.append(_cpu_time(use_cache=False))
        cached_times.append(_cpu_time(use_cache=True))
    t_full, t_cached = min(full_times), min(cached_times)

    speedup = t_full / t_cached if t_cached > 0 else float("inf")
    # Print so `pytest -s` shows the actual numbers — useful for
    # tracking the speedup over time.
    print(f"\n[kv-cache] full={t_full:.3f}s  cached={t_cached:.3f}s CPU  speedup={speedup:.2f}x")
    assert speedup >= 1.2, (
        f"Expected ≥1.2x speedup, got {speedup:.2f}x (full={t_full:.3f}s, cached={t_cached:.3f}s CPU)"
    )


def test_generate_requires_tokenizer(tmp_path):
    """Constructing a GenerativeNNModel without a tokenizer raises a
    clear error when generate() is called — the model needs the
    tokenizer to encode the prompt and decode the output."""
    net_params = NNTransformerParams(
        input_dim=64,
        output_dim=64,
        dropout_prob=0.0,
        vocab_size=64,
        n_layers=1,
        n_heads=2,
        d_model=16,
        ffn_mult=2,
        max_seq_len=8,
    )
    model_params = NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    model = GenerativeNNModel(net_params=net_params, params=model_params, tokenizer=None)
    with pytest.raises(ValueError, match="tokenizer"):
        model.generate(prompt="anything", max_new_tokens=2)


def test_generate_restores_training_mode_on_early_validation_error(tmp_path):
    """An exception raised BEFORE the decode loop (here: TemperatureScaling
    rejecting a negative temperature) must still leave net.training as it
    found it. Pre-fix, the eval() switch happened before validation /
    chain construction but the restoring try/finally only wrapped the
    loop — early raises stranded the net in eval mode, contradicting the
    docstring's non-destructive promise."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(0)
    model = _make_model(tokenizer)
    model.net.train()
    with pytest.raises(ValueError):
        model.generate(prompt="the", max_new_tokens=4, temperature=-1.0)
    assert model.net.training is True, "early-raise path stranded the net in eval()"


def test_generate_stop_string_in_prompt_does_not_halt_immediately(tmp_path):
    """stop= applies to the CONTINUATION only. Pre-fix the check decoded
    prompt + continuation, so a prompt already containing the stop
    string halted after exactly one token on every path."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(42)
    model = _make_model(tokenizer)
    prompt = "the cat"
    base = model.generate(prompt=prompt, max_new_tokens=8, temperature=0.0, stop=None)
    prompt_decoded = tokenizer.decode(tokenizer.encode(prompt))
    base_continuation = base[len(prompt_decoded) :]
    # Pick a prompt word the greedy continuation provably does NOT emit,
    # so a correctly-scoped stop check never fires and the output must
    # equal the unconstrained run exactly. Pre-fix, the full-text check
    # saw the word in the prompt and halted after one token.
    candidates = [w for w in prompt.split() if w not in base_continuation]
    assert candidates, "fixture degenerate: every prompt word appears in the continuation"
    stop_word = candidates[0]
    for use_cache in (True, False):
        out = model.generate(prompt=prompt, max_new_tokens=8, temperature=0.0, stop=[stop_word], use_cache=use_cache)
        assert out == base, f"prompt-only stop {stop_word!r} halted generation (use_cache={use_cache})"


# ---------------- on_token callback ----------------


def test_generate_on_token_callback_invoked_per_token(tmp_path):
    """``on_token`` fires once per newly generated token, in order,
    with the token id — letting callers stream output without re-
    driving decode. We collect ids via ``list.append`` and verify the
    captured sequence is exactly the continuation generate() produced
    (i.e. ``decode(prompt_ids + seen) == output``)."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(0)
    model = _make_model(tokenizer)
    prompt = "the"
    prompt_ids = tokenizer.encode(prompt)
    seen: list[int] = []
    out = model.generate(prompt=prompt, max_new_tokens=5, temperature=0.0, on_token=seen.append)
    assert len(seen) == 5
    assert all(isinstance(t, int) for t in seen)
    # The callback observed exactly the continuation tokens: prepending
    # the prompt ids and decoding must reproduce generate()'s output.
    assert tokenizer.decode(prompt_ids + seen) == out


@pytest.mark.parametrize("use_cache", [True, False])
def test_generate_on_token_callback_works_on_both_decode_paths(tmp_path, use_cache):
    """The callback fires on BOTH the KV-cache and full-recompute
    decode paths — same per-token contract either way."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(0)
    model = _make_model(tokenizer)
    prompt = "the"
    prompt_ids = tokenizer.encode(prompt)
    seen: list[int] = []
    out = model.generate(
        prompt=prompt,
        max_new_tokens=5,
        temperature=0.0,
        use_cache=use_cache,
        on_token=seen.append,
    )
    assert len(seen) == 5
    assert tokenizer.decode(prompt_ids + seen) == out


def test_generate_on_token_callback_default_none_is_noop(tmp_path):
    """``on_token`` defaults to ``None`` (no-op): omitting the kwarg
    and passing ``on_token=None`` must produce identical output, so
    existing callers are unaffected by the additive parameter."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(1)
    model = _make_model(tokenizer)
    out_default = model.generate(prompt="the", max_new_tokens=6, temperature=0.0)
    out_none = model.generate(prompt="the", max_new_tokens=6, temperature=0.0, on_token=None)
    assert out_default == out_none


@pytest.mark.parametrize("use_cache", [True, False])
def test_generate_on_token_callback_not_invoked_when_max_new_tokens_zero(tmp_path, use_cache):
    """With ``max_new_tokens=0`` no tokens are emitted on either path,
    so the callback must never fire — the collected list stays empty."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(2)
    model = _make_model(tokenizer)
    seen: list[int] = []
    model.generate(
        prompt="the",
        max_new_tokens=0,
        temperature=0.0,
        use_cache=use_cache,
        on_token=seen.append,
    )
    assert seen == []


def test_generate_on_token_callback_fires_before_stop_halts(tmp_path):
    """The callback fires BEFORE the ``stop`` string check, so it
    observes every emitted token — including the one whose append
    makes the stop string appear in the continuation. We learn a stop
    string from an unconstrained greedy run, then re-run with ``stop=``
    and a callback and confirm the stop string is decodable from the
    captured tokens (i.e. the triggering token was delivered)."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(42)
    model = _make_model(tokenizer)

    free_run = model.generate(prompt="the", max_new_tokens=16, temperature=0.0)
    stop_str = _pick_stop_string(free_run)

    seen: list[int] = []
    model.generate(
        prompt="the",
        max_new_tokens=16,
        temperature=0.0,
        stop=[stop_str],
        on_token=seen.append,
    )
    # The callback saw at least one token but fewer than the cap (the
    # stop halted decoding), and decoding the captured tokens yields
    # the continuation — which must contain the stop
    # string, proving the triggering token was delivered to the
    # callback before the stop check halted decoding.
    assert seen, "callback never fired"
    assert len(seen) < 16, f"stop={stop_str!r} did not halt decoding; on_token saw all {len(seen)} tokens"
    assert stop_str in tokenizer.decode(seen), (
        f"stop string {stop_str!r} not in decoded callback tokens; the triggering token was not delivered to on_token"
    )


def test_generate_on_token_callback_fires_across_window_overflow(tmp_path):
    """``on_token`` fires exactly once per generated token even when
    the KV-cache path rebuilds its sliding window mid-generation. The
    rebuild branch (``cached_len + 1 > max_seq_len``) re-runs a full
    window forward AND samples a token, so a buggy integration could
    easily double-fire or skip the callback across that transition —
    this pins the per-token contract on the overflow path the codebase
    explicitly flags as bug-prone."""
    tokenizer = _make_tokenizer(tmp_path)
    # Small window so prompt + new tokens overflow and force a rebuild.
    net_params = NNTransformerParams(
        input_dim=tokenizer.vocab_size,
        output_dim=tokenizer.vocab_size,
        dropout_prob=0.0,
        vocab_size=tokenizer.vocab_size,
        n_layers=1,
        n_heads=2,
        d_model=16,
        ffn_mult=2,
        max_seq_len=8,
    )
    model_params = NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    torch.manual_seed(11)
    model = GenerativeNNModel(net_params=net_params, params=model_params, tokenizer=tokenizer)

    prompt = "the cat sat on the mat"
    prompt_ids = tokenizer.encode(prompt)
    max_new_tokens = 12
    seen: list[int] = []
    out = model.generate(
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        use_cache=True,
        on_token=seen.append,
    )
    # Callback fired exactly once per token — no double-fire or skip
    # across the cache rebuild.
    assert len(seen) == max_new_tokens
    # The streamed tokens reconstruct the full output.
    assert tokenizer.decode(prompt_ids + seen) == out


def test_generate_on_token_callback_raises_restores_training_mode(tmp_path):
    """If ``on_token`` raises, generate()'s try/finally must still
    restore ``net.training`` — mirroring
    ``test_generate_restores_training_mode_on_early_validation_error``
    but for a raise originating INSIDE the decode loop (after eval()
    was switched on) rather than in pre-loop validation."""
    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(0)
    model = _make_model(tokenizer)
    model.net.train()

    def raising_callback(_token_id: int) -> None:
        raise RuntimeError("boom")

    try:
        with pytest.raises(RuntimeError, match="boom"):
            model.generate(
                prompt="the",
                max_new_tokens=5,
                temperature=0.0,
                on_token=raising_callback,
            )
    finally:
        assert model.net.training is True, "on_token raise stranded the net in eval()"


def test_quantized_generative_model_can_generate(tmp_path):
    """FIX-017: quantizing a GenerativeNNModel must keep it a
    GenerativeNNModel — tokenizer shared, `generate` callable — with
    deterministic greedy output on both the cached and full-recompute
    paths, exactly `max_new_tokens` token callbacks, training mode
    restored, and the FP32 source still generating independently."""
    pytest.importorskip("torchao")
    from nnx import quantize_int8

    torch.manual_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    model = _make_model(tokenizer)
    source_types = {n: type(p) for n, p in model.net.named_parameters()}
    source_values = {n: p.detach().clone() for n, p in model.net.named_parameters()}

    quantized = quantize_int8(model)
    assert type(quantized) is GenerativeNNModel
    assert quantized is not model and quantized.net is not model.net
    assert quantized.tokenizer is model.tokenizer
    assert callable(getattr(quantized, "generate", None))

    emitted: list[int] = []
    quantized.net.train()
    cached = quantized.generate(prompt="the", max_new_tokens=3, temperature=0.0, on_token=emitted.append)
    assert quantized.net.training  # mode restored by the non-destructive helper
    assert len(emitted) == 3  # no stop= and no EOS stopping: exactly max_new_tokens
    assert quantized.generate(prompt="the", max_new_tokens=3, temperature=0.0) == cached
    full = quantized.generate(prompt="the", max_new_tokens=3, temperature=0.0, use_cache=False)
    assert isinstance(full, str) and full == cached

    # The FP32 source is isolated: still plain Parameters, values unchanged, still generates.
    for n, p in model.net.named_parameters():
        assert type(p) is source_types[n] is torch.nn.Parameter, n
        assert torch.equal(p.detach(), source_values[n]), n
    assert isinstance(model.generate(prompt="the", max_new_tokens=3, temperature=0.0), str)


def test_generate_restores_lora_wrapped_mixed_modes(tmp_path):
    """FIX-013: after LoRA injection with dropout into a mixed-mode LM,
    ``generate`` restores every wrapper, base and dropout flag."""
    from nnx import LoRALinear, apply_lora_to

    tokenizer = _make_tokenizer(tmp_path)
    torch.manual_seed(0)
    model = _make_model(tokenizer)
    model.net.eval()
    assert apply_lora_to(model.net, "*", r=2, alpha=4.0, dropout=0.5) > 0
    wrappers = [m for m in model.net.modules() if isinstance(m, LoRALinear)]
    assert all(not w.training and not w.lora_dropout.training for w in wrappers)
    wrappers[0].train()
    before = {name: m.training for name, m in model.net.named_modules()}
    _ = model.generate(prompt="the", max_new_tokens=4, temperature=0.0)
    assert {name: m.training for name, m in model.net.named_modules()} == before


def test_the_tokenizer_is_not_written_through_a_symlink(tmp_path):
    """The tokenizer is written by the atomic writer, which replaces a tokenizer.json
    symlink rather than writing through it (tokenizers' save() followed the link)."""
    tokenizer = _make_tokenizer(tmp_path)
    model = _make_model(tokenizer)
    outside = tmp_path / "outside.json"
    outside.write_text("untouched", encoding="utf-8")
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "tokenizer.json").symlink_to(outside)

    config = model._hub_reconstruction_config(str(artifact))

    assert config == {"tokenizer": {"filename": "tokenizer.json"}}
    assert outside.read_text(encoding="utf-8") == "untouched"
    assert not (artifact / "tokenizer.json").is_symlink()
    assert (artifact / "tokenizer.json").read_text(encoding="utf-8") == tokenizer.tokenizer.to_str(pretty=True)


@pytest.mark.parametrize("use_cache", [True, False], ids=["cache", "no-cache"])
@pytest.mark.parametrize("prompt_tuned", [False, True], ids=["transformer", "prompt-tuner"])
def test_generation_refuses_a_bidirectional_net_assigned_after_construction(tmp_path, prompt_tuned, use_cache):
    """FIX-218: the constructor checks the net it builds; a net assigned to ``model.net`` later is checked
    when it decodes, also through ``use_cache=False`` and a PromptTuner (neither calls forward_with_cache)."""
    import dataclasses

    from nnx import PromptTuner, TransformerNN

    model = _make_model(_make_tokenizer(tmp_path))
    net = TransformerNN(dataclasses.replace(model.net_params, causal=False))
    model.net = PromptTuner(net, n_prompt_tokens=2) if prompt_tuned else net
    with pytest.raises(ValueError, match="^GenerativeNNModel decodes left to right"):
        model.generate_ids([1, 2, 3], max_new_tokens=2, seed=0, use_cache=use_cache)
    with pytest.raises(ValueError, match="^GenerativeNNModel decodes left to right"):
        model.generate("the", max_new_tokens=2, seed=0, use_cache=use_cache)
