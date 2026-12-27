"""Tests for nnx.peft.prefix — PrefixTuner + save/load."""

from __future__ import annotations

import pytest
import torch

from nnx import (
    Activations,
    DoRALinear,
    IA3Linear,
    LoRALinear,
    NNTransformerParams,
    PrefixTuner,
    TransformerNN,
    apply_dora_to,
    apply_ia3_to,
    apply_lora_to,
    load_prefix_weights,
    save_prefix_weights,
    set_seed,
)


def _tiny_transformer() -> TransformerNN:
    """Small TransformerNN fixture — kept tiny for test speed."""
    params = NNTransformerParams(
        # Base NNParams fields (input_dim=output_dim=vocab_size is the LM convention).
        input_dim=100,
        output_dim=100,
        dropout_prob=0.0,
        activation=Activations.RELU,
        n_heads=4,
        # Transformer-specific.
        vocab_size=100,
        n_layers=2,
        d_model=32,
        max_seq_len=64,
    )
    return TransformerNN(params)


def test_prefix_tuner_freezes_base():
    """Every parameter of the wrapped TransformerNN must be frozen
    on construction — the PEFT contract."""
    set_seed(0)
    model = _tiny_transformer()
    tuner = PrefixTuner(model, n_prefix=4)
    # Every base param frozen.
    for name, p in tuner.model.named_parameters():
        assert not p.requires_grad, f"base parameter {name!r} not frozen"
    # The prefix tensors themselves ARE trainable.
    for p in tuner.prefix_keys:
        assert p.requires_grad
    for p in tuner.prefix_values:
        assert p.requires_grad


def test_prefix_tuner_only_prefix_trainable():
    """`trainable_parameters()` must yield exactly the prefix tensors —
    nothing from the wrapped model."""
    set_seed(0)
    model = _tiny_transformer()
    tuner = PrefixTuner(model, n_prefix=4)
    trainable = list(tuner.trainable_parameters())
    # 2 layers × {K, V} = 4 tensors.
    assert len(trainable) == 2 * model.params.n_layers
    # All trainable items are the exact tensor objects from
    # prefix_keys / prefix_values (identity, not just value-equal).
    expected_ids = {id(p) for p in tuner.prefix_keys} | {id(p) for p in tuner.prefix_values}
    assert {id(p) for p in trainable} == expected_ids


def test_prefix_tuner_forward_shape_unchanged():
    """Output shape from the wrapper must match the base model's
    output shape exactly — the prefix lives on the K/V side, not the
    query side, so the sequence dimension is preserved."""
    set_seed(0)
    model = _tiny_transformer()
    tuner = PrefixTuner(model, n_prefix=5)
    tokens = torch.randint(0, model.params.vocab_size, (2, 16))
    out = tuner(tokens)
    assert out.shape == (2, 16, model.params.vocab_size)


def test_prefix_tuner_save_load_round_trip(tmp_path):
    """Save the prefix tensors, load into a fresh tuner, verify the
    loaded values match bit-exactly."""
    set_seed(0)
    model_a = _tiny_transformer()
    tuner_a = PrefixTuner(model_a, n_prefix=4)
    # Mutate the prefix tensors away from init so the round-trip is
    # detectable.
    with torch.no_grad():
        for p in tuner_a.prefix_keys:
            p.fill_(0.42)
        for p in tuner_a.prefix_values:
            p.fill_(-0.17)

    path = save_prefix_weights(tuner_a, tmp_path / "prefix.pt")
    assert path.endswith("prefix.pt")

    # Fresh model + fresh tuner (different init, but same shape).
    set_seed(1)
    model_b = _tiny_transformer()
    tuner_b = PrefixTuner(model_b, n_prefix=4)

    n_loaded = load_prefix_weights(tuner_b, path)
    assert n_loaded > 0

    for pa, pb in zip(tuner_a.prefix_keys, tuner_b.prefix_keys, strict=False):
        assert torch.equal(pa.detach(), pb.detach())
    for pa, pb in zip(tuner_a.prefix_values, tuner_b.prefix_values, strict=False):
        assert torch.equal(pa.detach(), pb.detach())


def test_prefix_tuner_param_count_under_1pct():
    """Prefix params must be <1% of base params on a representative
    config — the central efficiency claim of prefix tuning.

    Uses a slightly larger TransformerNN than the rest of this file's
    tests: the absolute prefix budget grows linearly in
    n_layers * n_heads * head_dim, but the base parameter count grows
    quadratically in d_model (the SwiGLU FFN and QKV projections both
    dominate). On a TINY model the <1% claim doesn't hold — bumping
    d_model to 64 and n_layers to 4 puts us well inside the regime
    where prefix tuning is actually efficient (the central PEFT claim).
    """
    set_seed(0)
    params = NNTransformerParams(
        input_dim=100,
        output_dim=100,
        dropout_prob=0.0,
        activation=Activations.RELU,
        n_heads=4,
        vocab_size=100,
        n_layers=4,
        d_model=64,
        max_seq_len=64,
    )
    model = TransformerNN(params)
    tuner = PrefixTuner(model, n_prefix=2)
    base_params = sum(p.numel() for p in tuner.model.parameters())
    prefix_params = sum(p.numel() for p in tuner.trainable_parameters())
    ratio = prefix_params / base_params
    assert ratio < 0.01, (
        f"prefix params {prefix_params} are {ratio:.2%} of base params {base_params}; "
        f"prefix tuning's efficiency claim wants <1%"
    )


def test_prefix_tuner_validates_n_prefix():
    """n_prefix <= 0 must raise — a zero-prefix tuner is a no-op."""
    model = _tiny_transformer()
    with pytest.raises(ValueError, match="n_prefix"):
        PrefixTuner(model, n_prefix=0)
    with pytest.raises(ValueError, match="n_prefix"):
        PrefixTuner(model, n_prefix=-1)


def test_prefix_tuner_rejects_already_tuned_model():
    """A second PrefixTuner on the same net silently hijacked the first:
    the patched forwards read mha._nnx_prefix_tuner, which the second
    tuner overwrote — so the first tuner's parameters stopped receiving
    gradients while its forward injected the SECOND tuner's prefixes
    (training an optimizer over tuner-1's params became a silent no-op).
    Loud rejection instead; deepcopy remains the supported way to fork
    a tuned net."""
    set_seed(0)
    model = _tiny_transformer()
    PrefixTuner(model, n_prefix=2)
    with pytest.raises(ValueError, match="already prefix-tuned"):
        PrefixTuner(model, n_prefix=2)


def test_prefix_tuner_kv_cache_matches_full_forward():
    """Cache-path parity: incremental forward_with_cache on a
    prefix-tuned TransformerNN must match the full forward's last-token
    logits at every decode step, and the cache must hold real-token K/V
    only. Pre-fix, the patched MHA cached the prefix-INJECTED K/V, so
    every decode step re-prepended the prefix on top of the cached copy
    (n_prefix duplicate slots per step) and inflated the RoPE offset by
    n_prefix — cached logits drifted ~2.0 from the full forward."""
    set_seed(0)
    net = _tiny_transformer()
    tuner = PrefixTuner(net, n_prefix=3)
    assert tuner is not None  # patching happens in __init__
    net.eval()

    seq = torch.randint(0, 100, (1, 12))
    with torch.no_grad():
        _, past = net.forward_with_cache(seq[:, :4], past_kvs=None)
        for i in range(4, 12):
            inc, past = net.forward_with_cache(seq[:, i : i + 1], past_kvs=past)
            full = net(seq[:, : i + 1])
            assert torch.allclose(inc[:, -1, :], full[:, -1, :], atol=1e-4), (
                f"cached logits diverged at position {i}: "
                f"max diff {(inc[:, -1, :] - full[:, -1, :]).abs().max().item():.4f}"
            )
            # No prefix slots may leak into the cache.
            assert past[0][0].size(-2) == i + 1, (
                f"cache holds {past[0][0].size(-2)} slots at position {i}; expected {i + 1} real tokens"
            )


def test_prefix_tuner_deepcopy_is_independent():
    """copy.deepcopy of a prefix-tuned net must be fully decoupled.
    Pre-fix, the patched MHA forwards were instance closures, which
    deepcopy treats as atomic — the copy's attention silently kept
    reading the ORIGINAL weights and prefix params (corrupting
    quantize-on-copy, born-again frozen teachers, and surgery copies).
    The patch is now a MethodType-bound module-level function with its
    refs stored on the MHA, so deepcopy rebinds and re-references
    through the memo."""
    import copy

    set_seed(0)
    net = _tiny_transformer()
    tuner = PrefixTuner(net, n_prefix=3)
    net.eval()
    ids = torch.randint(0, 100, (1, 6))

    with torch.no_grad():
        baseline = net(ids).clone()
        clone = copy.deepcopy(net)
        clone.eval()
        assert torch.equal(clone(ids), baseline)

        # Mutating the ORIGINAL (weights + prefix) must not move the clone.
        net.blocks[0].attn.w_qkv.weight.add_(1.0)
        tuner.prefix_keys[0].add_(5.0)
        assert torch.equal(clone(ids), baseline), "deepcopy aliases the original"

        # The clone's own prefix params are live (its attention reads them).
        clone.blocks[0].attn._nnx_prefix_tuner.prefix_keys[0].add_(5.0)
        assert not torch.equal(clone(ids), baseline)


def test_prefix_tuned_net_torch_save_round_trips(tmp_path):
    """torch.save/load of a WHOLE prefix-tuned net must round-trip:
    MethodType pickles by name-lookup on the instance, which the
    class-level _prefix_patched_forward alias resolves. Pre-fix the
    save succeeded but the load died with AttributeError — a silently
    unloadable artifact."""
    set_seed(0)
    net = _tiny_transformer()
    PrefixTuner(net, n_prefix=3)
    net.eval()
    ids = torch.randint(0, 100, (1, 6))
    with torch.no_grad():
        baseline = net(ids).clone()

    path = tmp_path / "prefix_net.pt"
    torch.save(net, path)
    loaded = torch.load(path, weights_only=False)
    loaded.eval()
    with torch.no_grad():
        assert torch.equal(loaded(ids), baseline)
        # The loaded net's prefix refs are live and self-consistent.
        loaded.blocks[0].attn._nnx_prefix_tuner.prefix_keys[0].add_(5.0)
        assert not torch.equal(loaded(ids), baseline)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float16, torch.bfloat16], ids=str)
def test_prefix_forward_on_preconverted_model(dtype, tmp_path):
    """FIX-003: K/V prefixes are allocated from each block's attention
    projection, so a model converted BEFORE wrapping runs a token forward
    (and a cached decode step) immediately; adapter-only load into the
    converted destination keeps its placement and frozen base identity."""
    set_seed(0)
    model = _tiny_transformer().to(dtype)
    proj = model.blocks[0].attn.w_qkv.weight
    tuner = PrefixTuner(model, n_prefix=2)
    for i, (k, v) in enumerate(zip(tuner.prefix_keys, tuner.prefix_values, strict=True)):
        block_weight = model.blocks[i].attn.w_qkv.weight
        assert k.dtype == v.dtype == block_weight.dtype == dtype, i
        assert k.device == v.device == block_weight.device, i
    assert model.blocks[0].attn.w_qkv.weight is proj

    ids = torch.randint(0, 100, (2, 5))
    out = tuner(ids)
    assert out.dtype == dtype and out.shape == (2, 5, 100) and torch.isfinite(out).all()
    out.float().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in tuner.trainable_parameters())
    assert all(p.grad is None for p in model.parameters())

    source = PrefixTuner(_tiny_transformer(), n_prefix=2)
    path = save_prefix_weights(source, tmp_path / "prefix.pt")
    assert load_prefix_weights(tuner, path) == 4
    assert all(p.dtype == dtype for p in tuner.trainable_parameters())
    assert torch.equal(tuner.prefix_keys[0].detach(), source.prefix_keys[0].detach().to(dtype))
    assert model.blocks[0].attn.w_qkv.weight is proj and proj.dtype == dtype


def test_prefix_uses_each_block_placement():
    """Allocation follows the targeted block's own projection, not a
    single model-wide parameter: with blocks converted to different
    dtypes, each layer's prefix matches its block (allocation only — a
    mixed-dtype model is not expected to forward)."""
    set_seed(0)
    model = _tiny_transformer()
    model.blocks[1].to(torch.float64)
    tuner = PrefixTuner(model, n_prefix=2, n_layers=2)
    assert tuner.prefix_keys[0].dtype == torch.float32 == model.blocks[0].attn.w_qkv.weight.dtype
    assert tuner.prefix_keys[1].dtype == torch.float64 == model.blocks[1].attn.w_qkv.weight.dtype
    assert tuner.prefix_values[1].dtype == torch.float64


def _adapt_attention_projections(model: TransformerNN, adapter: str) -> type[torch.nn.Module]:
    """Wrap every block's ``attn.w_qkv`` with ``adapter`` (``lora+ia3``
    nests an IA3 wrapper inside the LoRA wrapper's ``base`` slot); return
    the outermost wrapper type."""
    if adapter == "dora":
        assert apply_dora_to(model, "blocks.*.attn.w_qkv", r=2) == len(model.blocks)
        return DoRALinear
    if adapter == "ia3":
        assert apply_ia3_to(model, "blocks.*.attn.w_qkv") == len(model.blocks)
        return IA3Linear
    assert apply_lora_to(model, "blocks.*.attn.w_qkv", r=2) == len(model.blocks)
    if adapter == "lora+ia3":
        assert apply_ia3_to(model, "blocks.*.attn.w_qkv.base") == len(model.blocks)
    return LoRALinear


@pytest.mark.parametrize("adapter", ["lora", "dora", "ia3", "lora+ia3"])
def test_prefix_tuner_composes_with_adapted_attention_projection(adapter):
    """Prefix tuning on top of LoRA / DoRA / IA3 (worked in v0.2.3): an
    adapted ``attn.w_qkv`` is a wrapper with no ``.weight`` of its own, so
    allocating each prefix from ``w_qkv.weight`` (FIX-003) raised
    AttributeError. Placement now comes from the Linear the wrapper(s)
    hold, the wrappers stay in place and are frozen with the base, a
    forward + backward reaches only the prefix tensors, and the patched
    attention still runs through the adapter."""
    set_seed(0)
    model = _tiny_transformer().to(torch.float64)
    wrapper_type = _adapt_attention_projections(model, adapter)
    tuner = PrefixTuner(model, n_prefix=3)
    for i, (k, v) in enumerate(zip(tuner.prefix_keys, tuner.prefix_values, strict=True)):
        assert isinstance(model.blocks[i].attn.w_qkv, wrapper_type), i
        assert k.dtype == v.dtype == torch.float64, i
    assert all(not p.requires_grad for p in model.parameters())

    ids = torch.randint(0, 100, (2, 6))
    out = tuner(ids)
    assert out.dtype == torch.float64 and out.shape == (2, 6, 100) and torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in tuner.trainable_parameters())
    assert all(p.grad is None for p in model.parameters())

    # The adapter's delta / scaling still shapes the prefixed attention.
    with torch.no_grad():
        for name, p in model.blocks[0].attn.w_qkv.named_parameters():
            if name.rsplit(".", 1)[-1] in ("lora_B", "scaling"):
                p.add_(0.5)
        assert not torch.equal(tuner(ids), out)


def test_prefix_state_dict_excludes_nested_name_collisions(tmp_path):
    """FIX-002: only entries of the tuner-owned ``prefix_keys`` /
    ``prefix_values`` lists belong in a prefix artifact — a nested base
    submodule whose name contains ``prefix_`` is neither saved nor
    writable through the loader."""
    set_seed(0)
    model = _tiny_transformer()
    model.prefix_norm = torch.nn.Linear(2, 2)  # name collision inside the frozen base
    tuner = PrefixTuner(model, n_prefix=2)
    before = {k: v.detach().clone() for k, v in tuner.state_dict().items()}

    owned = {f"prefix_keys.{i}" for i in range(2)} | {f"prefix_values.{i}" for i in range(2)}
    assert set(tuner.prefix_state_dict()) == owned
    path = save_prefix_weights(tuner, tmp_path / "prefix.pt")
    assert set(torch.load(path, weights_only=True)) == owned

    source = {k: v.detach().clone() for k, v in tuner.state_dict().items()}
    source["model.prefix_norm.weight"].zero_()
    source["model.blocks.0.attn.w_qkv.weight"].zero_()
    assert load_prefix_weights(tuner, source) == 4
    for k, v in tuner.state_dict().items():
        assert torch.equal(v, before[k]), k


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_prefix_attention_dropout_half_forward(dtype):
    """FIX-004 on the prefix path: the rectangular prefix mask feeds the
    same primitive. The complete tuner is built first and converted as
    a whole (allocation placement is FIX-003, not under test here); a
    train-mode forward with nonzero attention dropout is finite in the
    layer dtype, and a cached decode step with dropout active still
    keeps real-token K/V only in the cache."""
    set_seed(0)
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
        attn_dropout=0.1,
    )
    model = TransformerNN(params)
    tuner = PrefixTuner(model, n_prefix=3).to(dtype)
    ids = torch.randint(0, 100, (2, 5))

    tuner.train()
    out = tuner(ids)
    assert out.dtype == dtype and out.shape == (2, 5, 100) and torch.isfinite(out).all()
    out.float().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in tuner.trainable_parameters())

    attn = model.blocks[0].attn
    x = torch.randn(2, 4, 32).to(dtype)
    _, kv = attn(x, use_cache=True)
    assert kv is not None and kv[0].shape[-2] == 4  # prefix slots are not cached
    step, kv2 = attn(torch.randn(2, 1, 32).to(dtype), past_kv=kv, use_cache=True)
    assert step.dtype == dtype and torch.isfinite(step).all()
    assert kv2 is not None and kv2[0].shape[-2] == 5


def test_prefix_tuner_float64_matches_float32_past_sdpa_vector_width():
    """FIX-026: a double prefix-tuned TransformerNN attends correctly at 24
    tokens (past the CPU SDPA vector width, where its FP32 prefix/causal
    mask used to corrupt FP64 attention): its logits match an FP32 copy to
    FP32 precision, and incremental cached decoding matches the full
    forward to FP64 precision."""
    import copy

    set_seed(0)
    net = _tiny_transformer()
    tuner = PrefixTuner(net, n_prefix=3)
    with torch.no_grad():
        for param in tuner.parameters():
            if param.requires_grad:
                param.normal_(std=0.5)
    reference = copy.deepcopy(tuner)
    tuner.double().eval()
    reference.eval()

    seq = torch.randint(0, 100, (2, 24))
    with torch.no_grad():
        logits = tuner(seq)
        expected = reference(seq)
        _, past = net.forward_with_cache(seq[:, :4], past_kvs=None)
        steps = []
        for i in range(4, seq.shape[1]):
            step, past = net.forward_with_cache(seq[:, i : i + 1], past_kvs=past)
            steps.append(step[:, -1])
    assert logits.dtype == torch.float64
    torch.testing.assert_close(logits.float(), expected, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(torch.stack(steps, dim=1), logits[:, 4:], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("field", ["n_prefix", "n_layers"])
@pytest.mark.parametrize("bad", [2.0, True])
def test_prefix_sizes_must_be_integers_checked_before_freezing(field, bad):
    model = _tiny_transformer()
    with pytest.raises(ValueError, match=f"requires {field} to be an integer"):
        PrefixTuner(model, **{"n_prefix": 4, field: bad})
    assert all(p.requires_grad for p in model.parameters())


def test_a_refused_prefix_load_leaves_the_tuner_untouched():
    tuner = PrefixTuner(_tiny_transformer(), n_prefix=4)
    before = {k: v.clone() for k, v in tuner.state_dict().items()}
    source = {"prefix_keys.0": torch.full((4, 4, 8), 7.0), "prefix_keys.1": torch.zeros(3, 4, 8)}
    with pytest.raises(RuntimeError, match="nothing was loaded"):
        load_prefix_weights(tuner, source)
    assert all(torch.equal(v, before[k]) for k, v in tuner.state_dict().items())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("factorized", [False, True])
@pytest.mark.parametrize("quantizer", ["rtn", "qat"])
def test_prefix_over_a_quantized_projection_takes_the_net_dtype(quantizer, factorized, dtype):
    """The layer's float32 scales gave float32 prefixes, and every forward of a half net failed."""
    model = _tiny_transformer().to(dtype).eval()
    attn = model.blocks[0].attn
    if factorized:
        attn.w_qkv = torch.nn.Sequential(
            torch.nn.Linear(32, 32, bias=False, dtype=dtype), torch.nn.Linear(32, 96, bias=False, dtype=dtype)
        )
    if quantizer == "rtn":
        from nnx.quantize import quantize

        model = quantize(model, "*w_qkv*", method="rtn", group_size=32)
    else:
        pytest.importorskip("torchao")
        from nnx.quantize import QATLifecycleCallback
        from nnx.quantize.qat import _quantize, _to_plain_buffers

        for step in ("prepare", "convert"):
            _quantize(attn, QATLifecycleCallback().base_config, step)
        _to_plain_buffers(attn, 32)
    assert not list(model.blocks[0].attn.w_qkv.parameters())
    tuner = PrefixTuner(model, n_prefix=2)
    assert {p.dtype for p in tuner.trainable_parameters()} == {dtype}
    assert tuner(torch.randint(0, 100, (2, 5))).dtype == dtype
