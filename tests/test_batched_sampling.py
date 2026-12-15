"""FEAT-164: sample_next_tokens samples a batch row by row; processors take one token history per row."""

from __future__ import annotations

import pytest
import torch

from nnx.generation.logits_processors import RepetitionPenalty, TemperatureScaling, TopKFilter, TopPFilter, apply_chain
from nnx.generation.sampling import sample_next_token, sample_next_tokens

INF = float("inf")
NAN = float("nan")

EDGE_ROWS = [
    torch.tensor([[0.0, INF, 1.0, INF]]),  # a greedy marker: its first +inf wins
    torch.tensor([[-INF, -INF, -INF, -INF]]),  # nothing finite left: argmax (0)
    torch.tensor([[0.5, NAN, 1.0, 0.0]]),  # NaN logits: argmax (1)
    torch.tensor([[-1e30, -1e30, 3.0, 2.0]], dtype=torch.float16),  # -1e30 casts to -inf in half
    torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
]


@pytest.mark.parametrize("row", EDGE_ROWS, ids=["greedy-marker", "all-minus-inf", "nan", "half-cast", "plain"])
def test_one_row_matches_sample_next_token_and_its_random_stream(row):
    for seed in range(50):
        g1 = torch.Generator().manual_seed(seed)
        g2 = torch.Generator().manual_seed(seed)
        batched = int(sample_next_tokens(row, generator=g1)[0])
        assert batched == sample_next_token(row, generator=g2)
        assert torch.equal(g1.get_state(), g2.get_state())


def test_rows_are_decided_on_their_own():
    batch = torch.cat([row.float() for row in EDGE_ROWS])
    result = sample_next_tokens(batch, generator=torch.Generator().manual_seed(0))
    assert result.dtype == torch.long
    assert result.shape == (5,)
    assert result[:3].tolist() == [1, 0, 1]
    assert int(result[3]) in {2, 3}
    assert 0 <= int(result[4]) < 4


def test_greedy_rows_consume_no_random_numbers():
    generator = torch.Generator().manual_seed(0)
    before = generator.get_state()
    result = sample_next_tokens(torch.tensor([[0.0, INF], [INF, 0.0]]), generator=generator)
    assert result.tolist() == [1, 0]
    assert torch.equal(generator.get_state(), before)


@pytest.mark.parametrize(
    "logits",
    [torch.zeros(4), torch.zeros(0, 4), torch.zeros(2, 0), torch.zeros(1, 2, 3)],
    ids=["1-D", "no-rows", "no-vocab", "3-D"],
)
def test_sample_next_tokens_refuses_bad_shapes(logits):
    with pytest.raises(ValueError, match=r"sample_next_tokens expects shape \(rows, vocab\)"):
        sample_next_tokens(logits)


def test_a_batch_equals_its_rows_processed_one_by_one():
    torch.manual_seed(0)
    logits = torch.randn(4, 12) * 3
    histories = [[1, 5, 5], [], [0, 11], [3]]
    width = max(len(h) for h in histories)
    padded = torch.tensor([[-1] * (width - len(h)) + h for h in histories])
    processors = [RepetitionPenalty(1.7), TopKFilter(6), TopPFilter(0.8), TemperatureScaling(0.7)]
    batch = apply_chain(logits, token_history=padded, processors=processors)
    rows = [
        apply_chain(logits[r : r + 1], token_history=history, processors=processors)
        for r, history in enumerate(histories)
    ]
    assert torch.equal(batch, torch.cat(rows))


def test_padding_never_marks_token_zero_as_seen():
    logits = torch.tensor([[2.0, 1.0, 1.0]])
    result = RepetitionPenalty(2.0)(logits, torch.tensor([[-1, -1, 2]]))
    assert torch.equal(result, torch.tensor([[2.0, 1.0, 0.5]]))


def test_temperature_overflow_marks_only_the_overflowing_row():
    logits = torch.tensor([[1e30, 3e38, -1.0], [1.0, 2.0, 0.5]])
    result = TemperatureScaling(1e-30)(logits, [])
    assert result[0].tolist() == [-INF, INF, -INF]
    assert torch.equal(result[1], logits[1] / 1e-30)


@pytest.mark.parametrize(
    ("history", "message"),
    [
        (torch.tensor([[1, 2]]), "token_history has 1 rows but the logits have 2"),
        (torch.tensor([[1.0], [2.0]]), "must be a 2-D integer tensor"),
        (torch.tensor([1, 2]), "must be a 2-D integer tensor"),
        (torch.tensor([[1], [5]]), "holds a token id >= the vocabulary width 5"),
    ],
)
def test_a_tensor_history_must_match_the_logits(history, message):
    logits = torch.zeros(2, 5)
    with pytest.raises(ValueError, match=message):
        apply_chain(logits, token_history=history, processors=[])
    with pytest.raises(ValueError, match=message):
        RepetitionPenalty(1.5)(logits, history)
