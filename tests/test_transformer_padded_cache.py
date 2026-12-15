"""FEAT-165: TransformerNN.forward_with_cache runs left-padded batches; each row matches its unpadded run."""

from __future__ import annotations

import pytest
import torch

from nnx.nn.net.transformer_layers import multi_head_causal_attention, padded_causal_mask
from nnx.nn.net.transformer_nn import TransformerNN
from nnx.nn.params.nn_transformer_params import NNTransformerParams
from nnx.peft.prefix import PrefixTuner

PROMPTS = [[5, 9, 2], [7, 1, 3, 3, 8, 4, 6], [11, 12, 13, 14, 15]]
STEPS = [[20, 21, 22], [30, 31, 32], [40, 41, 42], [1, 2, 3]]


def _net(seed: int = 0, max_seq_len: int = 24) -> TransformerNN:
    torch.manual_seed(seed)
    net = TransformerNN(
        NNTransformerParams(
            input_dim=50,
            output_dim=50,
            vocab_size=50,
            dropout_prob=0.0,
            n_layers=2,
            n_heads=4,
            d_model=32,
            ffn_mult=2,
            max_seq_len=max_seq_len,
        )
    )
    return net.eval()


def _left_pad(prompts, width: int, pad: int):
    tokens = torch.tensor([[pad] * (width - len(p)) + p for p in prompts])
    mask = torch.tensor([[False] * (width - len(p)) + [True] * len(p) for p in prompts])
    return tokens, mask


@pytest.mark.parametrize("pad", [0, 49])
def test_each_padded_row_equals_its_unpadded_run(pad):
    net = _net()
    width = max(len(p) for p in PROMPTS)
    tokens, mask = _left_pad(PROMPTS, width, pad)
    with torch.no_grad():
        logits, kvs = net.forward_with_cache(tokens, attention_mask=mask)
        refs = []
        for r, prompt in enumerate(PROMPTS):
            ref_logits, ref_kvs = net.forward_with_cache(torch.tensor([prompt]))
            torch.testing.assert_close(logits[r, width - len(prompt) :], ref_logits[0], atol=1e-5, rtol=0)
            refs.append(ref_kvs)
        for step in STEPS:
            mask = torch.cat([mask, torch.ones(len(PROMPTS), 1, dtype=torch.bool)], dim=1)
            step_logits, kvs = net.forward_with_cache(
                torch.tensor([[t] for t in step]), past_kvs=kvs, attention_mask=mask
            )
            for r in range(len(PROMPTS)):
                ref_step, refs[r] = net.forward_with_cache(torch.tensor([[step[r]]]), past_kvs=refs[r])
                torch.testing.assert_close(step_logits[r, -1], ref_step[0, -1], atol=1e-5, rtol=0)


def test_a_chunked_prefill_with_padding_matches_one_prefill():
    net = _net()
    width = max(len(p) for p in PROMPTS)
    tokens, mask = _left_pad(PROMPTS, width, 0)
    with torch.no_grad():
        whole, _ = net.forward_with_cache(tokens, attention_mask=mask)
        first, kvs = net.forward_with_cache(tokens[:, :4], attention_mask=mask[:, :4])
        second, _ = net.forward_with_cache(tokens[:, 4:], past_kvs=kvs, attention_mask=mask)
    chunked = torch.cat([first, second], dim=1)
    torch.testing.assert_close(chunked[mask], whole[mask], atol=1e-5, rtol=0)


def test_an_all_true_mask_matches_no_mask():
    net = _net()
    tokens = torch.randint(0, 50, (3, 6), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        plain, kvs = net.forward_with_cache(tokens)
        masked, kvs_masked = net.forward_with_cache(tokens, attention_mask=torch.ones(3, 6, dtype=torch.bool))
        torch.testing.assert_close(masked, plain, atol=1e-6, rtol=0)
        step = torch.tensor([[7], [8], [9]])
        plain_step, _ = net.forward_with_cache(step, past_kvs=kvs)
        masked_step, _ = net.forward_with_cache(
            step, past_kvs=kvs_masked, attention_mask=torch.ones(3, 7, dtype=torch.bool)
        )
    torch.testing.assert_close(masked_step, plain_step, atol=1e-6, rtol=0)


def test_explicit_position_ids_shift_rope():
    net = _net()
    with torch.no_grad():
        _, kvs = net.forward_with_cache(torch.tensor([[5, 9]]))
        default, _ = net.forward_with_cache(torch.tensor([[1, 2, 3]]), past_kvs=kvs)
        explicit, _ = net.forward_with_cache(
            torch.tensor([[1, 2, 3]]), past_kvs=kvs, position_ids=torch.tensor([[2, 3, 4]])
        )
    torch.testing.assert_close(explicit, default, atol=1e-6, rtol=0)


def test_padded_causal_mask_blocks_padding_keys_and_the_future():
    ninf = float("-inf")
    mask = padded_causal_mask(torch.tensor([[False, True, True], [True, True, True]]), q_len=2)
    assert mask.dtype == torch.float32
    assert mask.shape == (2, 1, 2, 3)
    assert mask[0, 0].tolist() == [[ninf, 0.0, ninf], [ninf, 0.0, 0.0]]
    assert mask[1, 0].tolist() == [[0.0, 0.0, ninf], [0.0, 0.0, 0.0]]
    single = padded_causal_mask(torch.tensor([[False, False, True]]), q_len=3)
    assert single[0, 0, 0].tolist() == [0.0, ninf, ninf]


def test_the_manual_attention_path_applies_the_padded_mask():
    for dtype in (torch.float32, torch.float64):
        torch.manual_seed(0)
        q = torch.randn(2, 2, 3, 8, dtype=dtype)
        k = torch.randn(2, 2, 5, 8, dtype=dtype)
        v = torch.randn(2, 2, 5, 8, dtype=dtype)
        attention_mask = torch.tensor([[True, True, True, True, True], [False, False, True, True, True]])
        mask = padded_causal_mask(attention_mask, q_len=3)
        sdpa = multi_head_causal_attention(q, k, v, mask)
        manual = multi_head_causal_attention(q, k, v, mask, dropout_p=1e-12)
        torch.testing.assert_close(manual, sdpa, atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"attention_mask": torch.ones(2, 3)},
            "attention_mask must be a bool tensor",
        ),
        (
            {"attention_mask": torch.ones(2, 4, dtype=torch.bool)},
            r"attention_mask must have shape \(batch, cached_len \+ new tokens\) = \(2, 3\), got \(2, 4\)",
        ),
        (
            {"attention_mask": torch.tensor([[True, True, True], [True, False, True]])},
            "must be left-padded: row 1 has padding after a real token",
        ),
        (
            {"position_ids": torch.zeros(1, 3, dtype=torch.long)},
            r"position_ids must have shape \(batch, new tokens\) = \(2, 3\), got \(1, 3\)",
        ),
        (
            {"position_ids": torch.zeros(2, 3)},
            "position_ids must be an integer tensor",
        ),
        (
            {"position_ids": torch.tensor([[0, 1, 24], [0, 0, 0]])},
            r"position_ids must be in \[0, 24\), got values from 0 to 24",
        ),
    ],
)
def test_bad_padding_arguments_are_refused(kwargs, message):
    net = _net()
    with pytest.raises(ValueError, match=message):
        net.forward_with_cache(torch.zeros(2, 3, dtype=torch.long), **kwargs)


def test_a_prefix_tuned_net_refuses_padding_arguments():
    net = _net()
    PrefixTuner(net, n_prefix=2)
    with pytest.raises(ValueError, match="forward is replaced on the instance"):
        net.forward_with_cache(torch.tensor([[1, 2, 3]]), attention_mask=torch.ones(1, 3, dtype=torch.bool))
    logits, _ = net.forward_with_cache(torch.tensor([[1, 2, 3]]))
    assert logits.shape == (1, 3, 50)
