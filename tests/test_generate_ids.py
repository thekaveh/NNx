"""FEAT-163: GenerativeNNModel hosts registered nets; generate_ids decodes token ids with generate's loop."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from nnx import (
    Checkpoints,
    Devices,
    GenerativeNNModel,
    Losses,
    ModelSpec,
    Nets,
    NNCheckpoint,
    NNModelParams,
    NNOptimParams,
    NNTrainParams,
    NNTransformerParams,
    RuntimeModule,
    TemperatureScaling,
    TopKFilter,
    TransformerNN,
    register_model_factory,
    set_seed,
    unregister_model_factory,
)
from nnx.generation.logits_processors import apply_chain
from nnx.generation.sampling import sample_next_token

LM_CONFIG = {"vocab": 40, "layers": 2, "heads": 2, "d_model": 16, "window": 24}


@pytest.fixture(autouse=True)
def _isolated_runs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")


def _transformer_params(config) -> NNTransformerParams:
    v = config["vocab"]
    return NNTransformerParams(
        input_dim=v,
        output_dim=v,
        vocab_size=v,
        dropout_prob=0.0,
        n_layers=config["layers"],
        n_heads=config["heads"],
        d_model=config["d_model"],
        ffn_mult=2,
        max_seq_len=config["window"],
    )


def _tiny_lm(config) -> nn.Module:
    return TransformerNN(_transformer_params(config))


class NoCacheLM(nn.Module):
    """A registered net with no ``forward_with_cache``."""

    max_seq_len = 8

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(10, 10)

    def forward(self, tokens):
        return self.embed(tokens)


class NoWindowLM(NoCacheLM):
    """A registered net with ``forward_with_cache`` but no context window."""

    max_seq_len = None

    def forward_with_cache(self, tokens, past_kvs=None):
        return self.embed(tokens), None


@pytest.fixture
def lm_spec():
    register_model_factory("tests.tiny_lm", 1, _tiny_lm)
    register_model_factory("tests.no_cache_lm", 1, lambda config: NoCacheLM())
    register_model_factory("tests.no_window_lm", 1, lambda config: NoWindowLM())
    try:
        yield ModelSpec("tests.tiny_lm", 1, LM_CONFIG, seed=3)
    finally:
        for model_id in ("tests.tiny_lm", "tests.no_cache_lm", "tests.no_window_lm"):
            unregister_model_factory(model_id, 1)


def _builtin(window: int = 24, vocab: int = 40) -> GenerativeNNModel:
    set_seed(0)
    config = dict(LM_CONFIG, window=window, vocab=vocab)
    return GenerativeNNModel(
        net_params=_transformer_params(config),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _hand_loop(net, prompt, *, n, processors, seed=None):
    """The reference decode: a prefill, then one cached step per token, as generate's loop does."""
    gen = None if seed is None else torch.Generator().manual_seed(seed)
    out = list(prompt)
    net.eval()
    with torch.no_grad():
        logits, kv = net.forward_with_cache(torch.tensor([out]), past_kvs=None)
        out.append(
            sample_next_token(apply_chain(logits[:, -1, :], token_history=out, processors=processors), generator=gen)
        )
        for _ in range(n - 1):
            logits, kv = net.forward_with_cache(torch.tensor([[out[-1]]]), past_kvs=kv)
            out.append(
                sample_next_token(
                    apply_chain(logits[:, -1, :], token_history=out, processors=processors), generator=gen
                )
            )
    return out[len(prompt) :]


def test_a_registered_net_with_forward_with_cache_generates_ids(lm_spec):
    set_seed(0)
    model = GenerativeNNModel(params=NNModelParams(net=lm_spec, loss=Losses.CROSS_ENTROPY))
    assert model.net_params is None
    assert model.tokenizer is None
    prompt = [3, 7, 1, 9]
    greedy = model.generate_ids(prompt, max_new_tokens=12, temperature=0.0)
    assert greedy == _hand_loop(model.net, prompt, n=12, processors=[TemperatureScaling(0.0)])
    assert model.generate_ids(torch.tensor(prompt), max_new_tokens=12, temperature=0.0, use_cache=False) == greedy
    sampled = model.generate_ids(prompt, max_new_tokens=12, top_k=5, seed=7)
    assert sampled == _hand_loop(model.net, prompt, n=12, processors=[TopKFilter(5), TemperatureScaling(1.0)], seed=7)


def test_registered_nets_the_loop_cannot_drive_are_refused(lm_spec):
    with pytest.raises(TypeError, match=r"NoCacheLM has no forward_with_cache\(tokens, past_kvs=None\) method"):
        GenerativeNNModel(params=NNModelParams(net=ModelSpec("tests.no_cache_lm", 1), loss=Losses.CROSS_ENTROPY))
    with pytest.raises(TypeError, match=r"NoWindowLM needs an integer max_seq_len >= 1, got None"):
        GenerativeNNModel(params=NNModelParams(net=ModelSpec("tests.no_window_lm", 1), loss=Losses.CROSS_ENTROPY))
    with pytest.raises(TypeError, match=r"hosts a built-in Nets.TRANSFORMER or a registered ModelSpec net"):
        GenerativeNNModel(params=NNModelParams(net=RuntimeModule.of(nn.Linear(2, 2)), loss=Losses.MEAN_SQUARED_ERROR))


def test_generate_ids_matches_generate_on_token_ids():
    tokenizers = pytest.importorskip("tokenizers")  # noqa: F841 - the BPE trainer needs it
    from nnx import NNTokenizerParams, train_bpe

    trained = train_bpe(texts=["the cat sat on the mat", "the dog sat on the log"], vocab_size=64)
    tokenizer = NNTokenizerParams.of(trained, "tokenizer.json")
    model = GenerativeNNModel(
        net_params=_transformer_params(dict(LM_CONFIG, vocab=trained.get_vocab_size(), window=8)),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        tokenizer=tokenizer,
    )
    for seed in range(5):
        seen: list[int] = []
        model.generate("the cat", max_new_tokens=20, seed=seed, top_p=0.9, on_token=seen.append)
        expected = model.generate_ids(tokenizer.encode("the cat"), max_new_tokens=20, seed=seed, top_p=0.9)
        assert seen == expected


def test_generate_ids_stops_after_a_stop_id():
    model = _builtin()
    free = model.generate_ids([1, 2, 3], max_new_tokens=10, temperature=0.0)
    stopped = model.generate_ids([1, 2, 3], max_new_tokens=10, temperature=0.0, stop_token_ids=[free[3]])
    assert stopped == free[: free.index(free[3]) + 1]


@pytest.mark.parametrize(
    ("prompt", "message"),
    [
        ([], "needs at least one prompt token id"),
        ("abc", "takes one prompt as a sequence of token ids"),
        ([1, -2], r"requires prompt_ids\[1\] >= 0, got -2"),
        ([1, 2.0], r"requires prompt_ids\[1\] to be an integer >= 0"),
        (torch.tensor([[1, 2]]), r"a 1-D integer tensor, got a 2-D torch.int64 tensor"),
        ([1, 40], r"requires prompt_ids\[1\] >= 0 and < vocab_size=40, got 40"),
    ],
)
def test_generate_ids_refuses_bad_prompts(prompt, message):
    with pytest.raises(ValueError, match=message):
        _builtin().generate_ids(prompt, max_new_tokens=2)


def test_a_registered_lm_reloads_from_its_checkpoint_and_generates(lm_spec):
    # Imported here: another test reloads nnx.lm_tasks, which would make a module-level class stale.
    from nnx.lm_tasks import CausalLMTask

    set_seed(0)
    trained = GenerativeNNModel(params=NNModelParams(net=lm_spec, loss=Losses.CROSS_ENTROPY))
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randint(0, 40, (8, 8), generator=generator)
    targets = torch.randint(0, 40, (8, 8), generator=generator)
    loader = [(inputs[i * 4 : (i + 1) * 4], targets[i * 4 : (i + 1) * 4]) for i in range(2)]
    run = trained.train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=loader,
            optim=NNOptimParams.builder().sgd(max_lr=0.05).build(),
            save_phase_checkpoints=False,
            overwrite_existing=True,
        ),
        objective=CausalLMTask(vocab_size=40, alignment="pre_shifted").objective(),
    )
    reloaded = GenerativeNNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    assert isinstance(reloaded.net, TransformerNN)
    assert reloaded.generate_ids([1, 2, 3], max_new_tokens=8, temperature=0.0) == trained.generate_ids(
        [1, 2, 3], max_new_tokens=8, temperature=0.0
    )
