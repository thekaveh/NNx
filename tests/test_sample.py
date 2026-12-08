"""FEAT-166: GenerativeNNModel.sample decodes a batch of prompts, several completions each, in one forward pass per step."""

from __future__ import annotations

import time

import pytest
import torch
from torch import nn

from nnx import (
    Devices,
    GenerativeNNModel,
    Losses,
    ModelSpec,
    Nets,
    NNModelParams,
    NNTransformerParams,
    SampleBatch,
    TransformerNN,
    register_model_factory,
    set_seed,
    unregister_model_factory,
)

PROMPTS = [[5, 9, 2], [7, 1, 3, 3, 8, 4, 6], [11, 12, 13, 14, 15]]
FILTERS = [{}, {"top_k": 8}, {"top_p": 0.9}, {"top_k": 8, "top_p": 0.8, "temperature": 0.7}]


def _model(window: int = 64, seed: int = 0) -> GenerativeNNModel:
    set_seed(seed)
    return GenerativeNNModel(
        net_params=NNTransformerParams(
            input_dim=48,
            output_dim=48,
            vocab_size=48,
            dropout_prob=0.0,
            n_layers=2,
            n_heads=2,
            d_model=16,
            ffn_mult=2,
            max_seq_len=window,
        ),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


@pytest.mark.parametrize("filters", FILTERS, ids=["plain", "top_k", "top_p", "top_k+top_p+T"])
def test_one_row_equals_generate_ids_for_thirty_seeds(filters):
    model = _model()
    for seed in range(30):
        prompt = PROMPTS[seed % 3]
        batch = model.sample([prompt], max_new_tokens=16, seed=seed, **filters)
        assert batch.completion_ids[0].tolist() == model.generate_ids(prompt, max_new_tokens=16, seed=seed, **filters)


def test_the_batch_has_the_documented_fields():
    model = _model()
    batch = model.sample(PROMPTS, num_generations=4, max_new_tokens=6, seed=1)
    assert isinstance(batch, SampleBatch)
    n, p, c = 12, 7, 6
    assert batch.prompt_ids.dtype == torch.long and batch.prompt_ids.shape == (n, p)
    assert batch.prompt_mask.dtype == torch.bool and batch.prompt_mask.shape == (n, p)
    assert batch.completion_ids.dtype == torch.long and batch.completion_ids.shape == (n, c)
    assert batch.completion_mask.dtype == torch.bool and batch.completion_mask.shape == (n, c)
    assert batch.logprobs.dtype == torch.float32 and batch.logprobs.shape == (n, c)
    assert batch.group_index.dtype == torch.long and batch.group_index.shape == (n,)
    assert batch.finished.dtype == torch.bool and batch.finished.shape == (n,)
    for tensor in (
        batch.prompt_ids,
        batch.prompt_mask,
        batch.completion_ids,
        batch.completion_mask,
        batch.logprobs,
        batch.group_index,
        batch.finished,
    ):
        assert tensor.device == model.device
    assert batch.group_index.tolist() == [0] * 4 + [1] * 4 + [2] * 4
    assert batch.prompt_mask.sum(-1).tolist() == [3] * 4 + [7] * 4 + [5] * 4
    assert batch.prompt_ids[0].tolist() == [0, 0, 0, 0, 5, 9, 2]
    assert not batch.finished.any()
    assert batch.completion_mask.all()


def test_each_padded_row_matches_its_prompt_decoded_alone():
    model = _model()
    batch = model.sample(PROMPTS, max_new_tokens=8, temperature=0.0)
    rows = batch.completions()
    for r, prompt in enumerate(PROMPTS):
        assert rows[r] == model.generate_ids(prompt, max_new_tokens=8, temperature=0.0)


def test_logprobs_match_a_full_forward_of_each_row():
    model = _model()
    batch = model.sample(PROMPTS, num_generations=2, max_new_tokens=10, temperature=0.8, top_k=6, seed=4)
    completions = batch.completions()
    for r, completion in enumerate(completions):
        prompt = PROMPTS[r // 2]
        full = torch.tensor([prompt + completion])
        with torch.no_grad():
            logits = model.net(full)[0]
        scores = torch.log_softmax(logits[len(prompt) - 1 : -1].float() / 0.8, dim=-1)
        expected = scores.gather(-1, torch.tensor(completion).unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(batch.logprobs[r], expected, atol=1e-5, rtol=1e-5)


def test_a_row_stops_after_its_stop_id_and_is_padded():
    model = _model()
    free = model.sample(PROMPTS, max_new_tokens=12, temperature=0.0)
    stop = int(free.completion_ids[1, 2])
    batch = model.sample(PROMPTS, max_new_tokens=12, temperature=0.0, stop_token_ids=[stop], pad_token_id=47)
    free_rows = free.completions()
    for r, row in enumerate(batch.completions()):
        if stop in free_rows[r]:
            cut = free_rows[r][: free_rows[r].index(stop) + 1]
            assert row == cut
            assert bool(batch.finished[r])
            k = len(cut)
            assert batch.completion_mask[r, :k].all()
            assert not batch.completion_mask[r, k:].any()
            assert (batch.completion_ids[r, k:] == 47).all()
            assert (batch.logprobs[r, k:] == 0.0).all()
        else:
            assert row == free_rows[r]
            assert not bool(batch.finished[r])


def test_decoding_ends_when_every_row_stopped():
    model = _model()
    free = model.sample([PROMPTS[0]], max_new_tokens=12, temperature=0.0).completions()[0]
    batch = model.sample([PROMPTS[0]], max_new_tokens=12, temperature=0.0, stop_token_ids=[free[3]])
    assert batch.completion_ids.size(1) == free.index(free[3]) + 1
    assert bool(batch.finished.all())


def test_the_same_seed_gives_the_same_batch_and_training_mode_is_restored():
    model = _model()
    first = model.sample(PROMPTS, num_generations=2, max_new_tokens=6, seed=11)
    second = model.sample(PROMPTS, num_generations=2, max_new_tokens=6, seed=11)
    assert torch.equal(first.completion_ids, second.completion_ids)
    assert torch.equal(first.logprobs, second.logprobs)
    model.net.train()
    model.sample([PROMPTS[0]], max_new_tokens=2, seed=0)
    assert model.net.training


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"prompts_ids": []}, "needs at least one prompt"),
        ({"prompts_ids": [[1, 2], []]}, "needs at least one prompt token id"),
        ({"prompts_ids": [[1, -2]]}, r"requires prompts_ids\[0\]\[1\] >= 0"),
        ({"prompts_ids": [[1, 48]]}, r"requires prompts_ids\[0\]\[1\] >= 0 and < vocab_size=48, got 48"),
        ({"prompts_ids": torch.tensor([1, 2])}, "a 2-D integer tensor, got a 1-D tensor"),
        ({"prompts_ids": "abc"}, "prompts_ids must be a sequence of prompts"),
        ({"prompts_ids": [[1, 2]], "num_generations": 0}, "num_generations >= 1"),
        ({"prompts_ids": [[1, 2]], "max_new_tokens": 0}, "max_new_tokens >= 1"),
        ({"prompts_ids": [[1, 2]], "pad_token_id": 48}, r"requires pad_token_id >= 0 and <= 47, got 48"),
        (
            {"prompts_ids": [[1] * 60], "max_new_tokens": 5},
            r"longest prompt \(60 tokens\) plus max_new_tokens \(5\)",
        ),
    ],
)
def test_sample_refuses_bad_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _model().sample(**kwargs)


class FixedLengthLM(nn.Module):
    """A registered net that takes no attention mask, so prompts of one length only."""

    max_seq_len = 16

    def __init__(self) -> None:
        super().__init__()
        self.inner = TransformerNN(
            NNTransformerParams(
                input_dim=48,
                output_dim=48,
                vocab_size=48,
                dropout_prob=0.0,
                n_layers=1,
                n_heads=2,
                d_model=16,
                ffn_mult=2,
                max_seq_len=16,
            )
        )

    def forward(self, tokens):
        return self.inner(tokens)

    def forward_with_cache(self, tokens, past_kvs=None):
        return self.inner.forward_with_cache(tokens, past_kvs=past_kvs)


def test_ragged_prompts_need_a_net_that_takes_attention_mask():
    register_model_factory("tests.fixed_length_lm", 1, lambda config: FixedLengthLM())
    try:
        model = GenerativeNNModel(
            params=NNModelParams(net=ModelSpec("tests.fixed_length_lm", 1), loss=Losses.CROSS_ENTROPY)
        )
        with pytest.raises(ValueError, match="FixedLengthLM.forward_with_cache takes no attention_mask"):
            model.sample([[1, 2], [3, 4, 5]], max_new_tokens=3)
        batch = model.sample([[1, 2], [3, 4]], num_generations=2, max_new_tokens=3)
        assert batch.completion_ids.shape == (4, 3)
    finally:
        unregister_model_factory("tests.fixed_length_lm", 1)


def test_a_batch_of_thirty_two_is_faster_than_thirty_two_generate_ids_calls():
    model = _model(window=128)
    prompt = list(range(1, 9))
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        loop_times: list[float] = []
        batch_times: list[float] = []
        for _ in range(3):
            start = time.process_time()
            for seed in range(32):
                model.generate_ids(prompt, max_new_tokens=32, seed=seed)
            loop_times.append(time.process_time() - start)
            start = time.process_time()
            model.sample([prompt], num_generations=32, max_new_tokens=32, seed=0)
            batch_times.append(time.process_time() - start)
        assert min(loop_times) >= 3 * min(batch_times)
    finally:
        torch.set_num_threads(previous)
