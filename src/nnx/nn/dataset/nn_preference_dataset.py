"""Preference dataset for DPO.

Each example is a ``(prompt, chosen, rejected)`` triple where the
``chosen`` response is preferred over ``rejected`` for the given
``prompt``. The dataset encodes all three through an
:class:`NNTokenizerParams`, optionally truncates/pads to fixed
lengths, and yields ``(prompt_ids, chosen_ids, rejected_ids)`` as
``torch.LongTensor``s — the shape expected by
:func:`nnx.paradigms.dpo.dpo_train_step_factory`.

For DPO experimentation, plug a published HF Hub preference dataset
(Anthropic HH, OpenAssistant, UltraFeedback, …) into the three lists
directly. The NNx scope is honestly "TinyStories-class preference
tuning, end-to-end on a laptop" — see ``docs/dpo.md`` for the
production-RLHF caveats.
"""

from __future__ import annotations

from collections.abc import Sized
from dataclasses import dataclass, field
from typing import Optional, cast

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from ..._validation import require_batch_sizes, require_count
from ..params._pickling import pickle_with_trailing_defaults
from .nn_dataset_base import NNDatasetBase, _loader_options, _loader_state


class _PreferenceCorpus(Dataset):
    """Internal ``torch.utils.data.Dataset`` over encoded preference triples.

    Holds pre-encoded long tensors so ``__getitem__`` is just a slice
    rather than per-call tokenization — DPO's training step already
    pays a 2-forward-passes-per-row cost (policy + reference), and we
    don't want to compound that with re-encoding the same prompt every
    epoch.
    """

    def __init__(
        self,
        prompt_ids: list[list[int]],
        chosen_ids: list[list[int]],
        rejected_ids: list[list[int]],
        max_prompt_len: int,
        max_response_len: int,
        pad_token_id: int,
    ):
        if not (len(prompt_ids) == len(chosen_ids) == len(rejected_ids)):
            raise ValueError(
                "NNPreferenceDataset: prompts, chosen, rejected must align — got "
                f"{len(prompt_ids)} / {len(chosen_ids)} / {len(rejected_ids)}"
            )
        if max_prompt_len <= 0:
            raise ValueError(f"max_prompt_len must be positive, got {max_prompt_len}")
        if max_response_len <= 0:
            raise ValueError(f"max_response_len must be positive, got {max_response_len}")

        # Pre-pad / truncate to fixed lengths so the DataLoader can
        # stack rows without a custom collate_fn. Truncation is right-
        # side (keep the prompt's start, keep the response's start) —
        # the LM cares more about what it conditioned on than the
        # tail of an oversize prompt.
        self._prompt = torch.stack([_pad_or_truncate(p, max_prompt_len, pad_token_id) for p in prompt_ids])
        self._chosen = torch.stack([_pad_or_truncate(c, max_response_len, pad_token_id) for c in chosen_ids])
        self._rejected = torch.stack([_pad_or_truncate(r, max_response_len, pad_token_id) for r in rejected_ids])

    def __len__(self) -> int:
        return self._prompt.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._prompt[idx], self._chosen[idx], self._rejected[idx]


def _tokenizer_vocab(tokenizer: object) -> Optional[int]:
    """The tokenizer's vocabulary size, added tokens included, or ``None``
    when it does not tell."""
    # len() counts added tokens (a Hugging Face tokenizer's vocab_size does not).
    vocab = len(cast(Sized, tokenizer)) if callable(getattr(type(tokenizer), "__len__", None)) else None
    if vocab is None:
        vocab = getattr(tokenizer, "vocab_size", None)
    if vocab is None and callable(getattr(tokenizer, "get_vocab_size", None)):  # a raw tokenizers.Tokenizer
        vocab = tokenizer.get_vocab_size()  # type: ignore[attr-defined]
    return None if vocab is None else int(vocab)


def _pad_or_truncate(ids: list[int], length: int, pad_id: int) -> torch.Tensor:
    """Right-truncate to ``length`` and right-pad with ``pad_id``."""
    truncated = list(ids[:length])
    if len(truncated) < length:
        truncated = truncated + [pad_id] * (length - len(truncated))
    return torch.tensor(truncated, dtype=torch.long)


@dataclass(frozen=True, kw_only=True, slots=True)
class NNPreferenceDataset(NNDatasetBase):
    """Wrap parallel lists of (prompt, chosen, rejected) strings as DPO loaders.

    Tokenizes every triple through ``tokenizer.encode`` once at
    construction, pads/truncates to fixed lengths, then splits into
    train / val / test ``DataLoader``s with the same shape as the
    rest of :class:`NNDatasetBase` (so callbacks and the standard
    training loop work unchanged).

    Each batch yielded is ``(prompt_ids, chosen_ids, rejected_ids)``
    where each entry is ``(B, T_*)`` ``torch.LongTensor``.

    ``pad_token_id`` defaults to ``0``. Under :func:`train_bpe`'s default
    special tokens, id 0 is ``"<unk>"`` and ``"<pad>"`` is id 1: pass the
    tokenizer's pad id (``tokenizer.token_to_id("<pad>")``), or the DPO
    step's padding mask would also hide every real ``<unk>`` token.

    ``batch_sizes`` is a ``(train, val, test)`` tuple. ``None`` (the
    default for every slot) means *one batch holding the complete split* —
    one DPO step per epoch for the default train loader; pass an explicit
    train size such as ``batch_sizes=(8, None, None)`` for mini-batches. A
    positive integer is kept verbatim (larger than the split → one smaller
    batch); NumPy integers are normalized to ``int``. Zero, ``False``,
    negatives, floats, strings and anything but a 3-tuple are rejected with
    the ``batch_sizes[i] (split)`` slot named before ``tokenizer.encode``
    is called. Zero never disables a split: `val_proportion=0.0` /
    `test_proportion=0.0` do (that loader is then ``None``; its resolved
    ``batch_sizes`` slot is a placeholder ``1`` when requested as ``None``,
    and an explicit size is kept).

    ``n_workers``, ``pin_memory`` and ``persistent_workers`` go to all
    three ``DataLoader``s (FEAT-148). The defaults (``0``, ``False``,
    ``False``) load in the training process, unpinned, as before;
    ``persistent_workers=True`` needs ``n_workers > 0``. Workers are seeded
    with :func:`nnx.seeding.dataloader_worker_init_fn`. ``state()`` records
    an option only when it differs from its default.
    """

    prompts: list[str]
    chosen: list[str]
    rejected: list[str]
    tokenizer: object  # NNTokenizerParams — typed `object` to keep the lm extra optional

    max_prompt_len: int = 64
    max_response_len: int = 64
    pad_token_id: int = 0

    batch_sizes: tuple[Optional[int], Optional[int], Optional[int]] = (None, None, None)
    val_proportion: float = 0.1
    test_proportion: float = 0.1
    name_override: Optional[str] = None
    seed: Optional[int] = field(default=None)
    # FEAT-148: DataLoader workers, pinned host memory and persistent
    # workers for all three loaders. The defaults build today's loaders
    # (in-process, unpinned); state() records only a non-default value.
    n_workers: int = 0
    pin_memory: bool = False
    persistent_workers: bool = False

    def __post_init__(self):
        # Counts and the pad id before a single tokenizer call: a bool, float
        # or negative value was accepted, then failed late (or padded with -1).
        for name, minimum in (("max_prompt_len", 1), ("max_response_len", 1), ("pad_token_id", 0)):
            object.__setattr__(
                self, name, require_count(getattr(self, name), name, owner="NNPreferenceDataset", minimum=minimum)
            )
        if self.seed is not None:  # the split generator's seed domain
            object.__setattr__(
                self,
                "seed",
                require_count(self.seed, "seed", owner="NNPreferenceDataset", minimum=0, maximum=2**32 - 1),
            )
        if not 0.0 <= self.val_proportion < 1.0:
            raise ValueError(f"val_proportion must be in [0, 1), got {self.val_proportion}")
        if not 0.0 <= self.test_proportion < 1.0:
            raise ValueError(f"test_proportion must be in [0, 1), got {self.test_proportion}")
        if self.val_proportion + self.test_proportion >= 1.0:
            raise ValueError(
                f"val_proportion + test_proportion must be < 1, got {self.val_proportion + self.test_proportion}"
            )
        if not (len(self.prompts) == len(self.chosen) == len(self.rejected)):
            raise ValueError(
                "NNPreferenceDataset: prompts, chosen, rejected must align — got "
                f"{len(self.prompts)} / {len(self.chosen)} / {len(self.rejected)}"
            )
        if len(self.prompts) == 0:
            raise ValueError("NNPreferenceDataset requires non-empty input lists")
        # Validate the batch-size request before a single tokenizer call
        # (FIX-022): `None` is the only full-split sentinel.
        requested = require_batch_sizes(self.batch_sizes, owner="NNPreferenceDataset")
        options = _loader_options(self, "NNPreferenceDataset")

        vocab = _tokenizer_vocab(self.tokenizer)
        if vocab is not None and self.pad_token_id >= int(vocab):  # the embedding lookup would fail mid-step
            raise ValueError(
                f"NNPreferenceDataset pad_token_id={self.pad_token_id} is outside the vocabulary ({vocab})"
            )
        # Encode everything via the tokenizer up-front.
        encode = self.tokenizer.encode  # type: ignore[attr-defined]
        p_ids = [encode(p) for p in self.prompts]
        c_ids = [encode(c) for c in self.chosen]
        r_ids = [encode(r) for r in self.rejected]

        full = _PreferenceCorpus(
            prompt_ids=p_ids,
            chosen_ids=c_ids,
            rejected_ids=r_ids,
            max_prompt_len=self.max_prompt_len,
            max_response_len=self.max_response_len,
            pad_token_id=self.pad_token_id,
        )

        n_total = len(full)
        n_val = int(n_total * self.val_proportion)
        n_test = int(n_total * self.test_proportion)
        n_train = n_total - n_val - n_test
        if n_train <= 0:
            raise ValueError(
                f"NNPreferenceDataset: not enough rows ({n_total}) for the requested "
                f"val/test split ({self.val_proportion}, {self.test_proportion})"
            )

        # Deterministic split when seed is given — matches NNTabularDataset's
        # implicit contract that the same inputs round-trip to the same
        # train/val/test ids when seeded externally.
        # seed=None must genuinely fall back to the global torch RNG: a
        # fresh torch.Generator() always carries the same fixed default
        # seed, which would make unseeded splits bit-identical across
        # runs and deaf to torch.manual_seed.
        gen = torch.Generator().manual_seed(int(self.seed)) if self.seed is not None else torch.default_generator
        train_ds, val_ds, test_ds = random_split(full, [n_train, n_val, n_test], generator=gen)

        object.__setattr__(self, "name", self.name_override or "NNPreferenceDataset")

        # `None` → one batch holding the complete split (placeholder 1 for
        # an empty optional split); an explicit positive size is kept
        # verbatim — an `is None` test, not truthiness (FIX-022).
        train_batch_size = n_train if requested[0] is None else requested[0]
        val_batch_size = max(1, n_val) if requested[1] is None else requested[1]
        test_batch_size = max(1, n_test) if requested[2] is None else requested[2]
        object.__setattr__(self, "batch_sizes", (train_batch_size, val_batch_size, test_batch_size))

        object.__setattr__(
            self,
            "train_loader",
            DataLoader(train_ds, batch_size=train_batch_size, shuffle=True, **options),
        )
        object.__setattr__(
            self,
            "val_loader",
            DataLoader(val_ds, batch_size=val_batch_size, shuffle=False, **options) if n_val > 0 else None,
        )
        object.__setattr__(
            self,
            "test_loader",
            DataLoader(test_ds, batch_size=test_batch_size, shuffle=False, **options) if n_test > 0 else None,
        )

        # input_dim / output_dim: there's no "feature dimension" for a
        # raw text-pair dataset — report the tokenizer's vocab size so
        # downstream sizing checks have a number to look at.
        # The full length (added tokens included), so an embedding sized from it covers the pad id.
        vocab_size = int(vocab) if vocab is not None else int(self.tokenizer.vocab_size)  # type: ignore[attr-defined]
        object.__setattr__(self, "input_dim", vocab_size)
        object.__setattr__(self, "output_dim", vocab_size)

        object.__setattr__(
            self,
            "_state",
            dict(
                name=self.name,
                vocab_size=vocab_size,
                n_train=n_train,
                n_val=n_val,
                n_test=n_test,
                max_prompt_len=self.max_prompt_len,
                max_response_len=self.max_response_len,
                pad_token_id=self.pad_token_id,
                **_loader_state(self),
            ),
        )


class _UnpairedCorpus(Dataset):
    """Internal ``Dataset`` over encoded ``(prompt, completion, label)`` rows."""

    def __init__(
        self,
        prompt_ids: list[list[int]],
        completion_ids: list[list[int]],
        labels: list[bool],
        max_prompt_len: int,
        max_completion_len: int,
        pad_token_id: int,
    ):
        self._prompt = torch.stack([_pad_or_truncate(p, max_prompt_len, pad_token_id) for p in prompt_ids])
        self._completion = torch.stack([_pad_or_truncate(c, max_completion_len, pad_token_id) for c in completion_ids])
        self._label = torch.tensor(labels, dtype=torch.bool)

    def __len__(self) -> int:
        return self._prompt.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._prompt[idx], self._completion[idx], self._label[idx]


@dataclass(frozen=True, kw_only=True, slots=True)
class NNUnpairedPreferenceDataset(NNDatasetBase):
    """Wrap parallel lists of (prompt, completion, label) rows as KTO loaders.

    Unpaired binary feedback: each completion is labelled desirable
    (``True``) or undesirable (``False``) on its own, with no paired
    alternative. Tokenizes every row through ``tokenizer.encode`` once,
    pads/truncates to fixed lengths (right side, with ``pad_token_id``)
    and splits into train / val / test ``DataLoader``s, as
    :class:`NNPreferenceDataset` does. Each batch is
    ``(prompt_ids, completion_ids, labels)``: ``(B, max_prompt_len)`` and
    ``(B, max_completion_len)`` ``torch.long`` tensors and a ``(B,)``
    ``torch.bool`` tensor, the shape :func:`nnx.paradigms.kto_objective`
    trains on.

    ``kto_objective`` pairs each row with another row's completion of the
    same batch, so a training batch of one row cannot train: a train
    batching that leaves one is refused. ``n_desirable`` /
    ``n_undesirable`` count the training split's labels, for choosing
    ``kto_objective``'s ``desirable_weight`` / ``undesirable_weight``.

    The other fields are :class:`NNPreferenceDataset`'s, with
    ``max_completion_len`` for its ``max_response_len``, but not its loader
    options (``n_workers``, ``pin_memory``, ``persistent_workers``): the
    loaders run in the training process.
    """

    prompts: list[str]
    completions: list[str]
    labels: list[bool]
    tokenizer: object  # NNTokenizerParams — typed `object` to keep the lm extra optional

    max_prompt_len: int = 64
    max_completion_len: int = 64
    pad_token_id: int = 0

    batch_sizes: tuple[Optional[int], Optional[int], Optional[int]] = (None, None, None)
    val_proportion: float = 0.1
    test_proportion: float = 0.1
    name_override: Optional[str] = None
    seed: Optional[int] = field(default=None)

    n_desirable: int = field(init=False)
    n_undesirable: int = field(init=False)

    def __post_init__(self):
        owner = "NNUnpairedPreferenceDataset"
        for name, minimum in (("max_prompt_len", 1), ("max_completion_len", 1), ("pad_token_id", 0)):
            object.__setattr__(self, name, require_count(getattr(self, name), name, owner=owner, minimum=minimum))
        if self.seed is not None:
            object.__setattr__(
                self, "seed", require_count(self.seed, "seed", owner=owner, minimum=0, maximum=2**32 - 1)
            )
        if not 0.0 <= self.val_proportion < 1.0:
            raise ValueError(f"val_proportion must be in [0, 1), got {self.val_proportion}")
        if not 0.0 <= self.test_proportion < 1.0:
            raise ValueError(f"test_proportion must be in [0, 1), got {self.test_proportion}")
        if self.val_proportion + self.test_proportion >= 1.0:
            raise ValueError(
                f"val_proportion + test_proportion must be < 1, got {self.val_proportion + self.test_proportion}"
            )
        if not (len(self.prompts) == len(self.completions) == len(self.labels)):
            raise ValueError(
                f"{owner}: prompts, completions, labels must align — got "
                f"{len(self.prompts)} / {len(self.completions)} / {len(self.labels)}"
            )
        if len(self.prompts) == 0:
            raise ValueError(f"{owner} requires non-empty input lists")
        for index, label in enumerate(self.labels):
            if not isinstance(label, (bool, np.bool_)):
                raise ValueError(
                    f"{owner} labels must be bools (True = desirable), got {label!r} of type "
                    f"{type(label).__name__} at index {index}"
                )
        requested = require_batch_sizes(self.batch_sizes, owner=owner)
        vocab = _tokenizer_vocab(self.tokenizer)
        if vocab is not None and self.pad_token_id >= vocab:
            raise ValueError(f"{owner} pad_token_id={self.pad_token_id} is outside the vocabulary ({vocab})")

        n_total = len(self.prompts)
        n_val = int(n_total * self.val_proportion)
        n_test = int(n_total * self.test_proportion)
        n_train = n_total - n_val - n_test
        if n_train <= 0:
            raise ValueError(
                f"{owner}: not enough rows ({n_total}) for the requested "
                f"val/test split ({self.val_proportion}, {self.test_proportion})"
            )
        train_batch_size = n_train if requested[0] is None else requested[0]
        if n_train == 1 or train_batch_size == 1 or n_train % train_batch_size == 1:
            raise ValueError(
                f"{owner}: the training split of {n_train} rows in batches of {train_batch_size} leaves a batch "
                "of one row, which kto_objective cannot train (each row's KL reference pairs it with another "
                "row's completion): choose a train batch size that leaves no one-row batch"
            )

        encode = self.tokenizer.encode  # type: ignore[attr-defined]
        full = _UnpairedCorpus(
            prompt_ids=[encode(p) for p in self.prompts],
            completion_ids=[encode(c) for c in self.completions],
            labels=[bool(label) for label in self.labels],
            max_prompt_len=self.max_prompt_len,
            max_completion_len=self.max_completion_len,
            pad_token_id=self.pad_token_id,
        )
        gen = torch.Generator().manual_seed(int(self.seed)) if self.seed is not None else torch.default_generator
        train_ds, val_ds, test_ds = random_split(full, [n_train, n_val, n_test], generator=gen)

        object.__setattr__(self, "name", self.name_override or owner)
        val_batch_size = max(1, n_val) if requested[1] is None else requested[1]
        test_batch_size = max(1, n_test) if requested[2] is None else requested[2]
        object.__setattr__(self, "batch_sizes", (train_batch_size, val_batch_size, test_batch_size))
        object.__setattr__(self, "train_loader", DataLoader(train_ds, batch_size=train_batch_size, shuffle=True))
        object.__setattr__(
            self, "val_loader", DataLoader(val_ds, batch_size=val_batch_size, shuffle=False) if n_val > 0 else None
        )
        object.__setattr__(
            self,
            "test_loader",
            DataLoader(test_ds, batch_size=test_batch_size, shuffle=False) if n_test > 0 else None,
        )
        n_desirable = int(full._label[list(train_ds.indices)].sum())
        object.__setattr__(self, "n_desirable", n_desirable)
        object.__setattr__(self, "n_undesirable", n_train - n_desirable)

        vocab_size = vocab if vocab is not None else int(self.tokenizer.vocab_size)  # type: ignore[attr-defined]
        object.__setattr__(self, "input_dim", vocab_size)
        object.__setattr__(self, "output_dim", vocab_size)
        object.__setattr__(
            self,
            "_state",
            dict(
                name=self.name,
                vocab_size=vocab_size,
                n_train=n_train,
                n_val=n_val,
                n_test=n_test,
                max_prompt_len=self.max_prompt_len,
                max_completion_len=self.max_completion_len,
                pad_token_id=self.pad_token_id,
            ),
        )


# A pickle stores the fields by position: one written before n_workers, pin_memory
# and persistent_workers existed (NNx 0.5.0) restores them with their defaults (FIX-222).
pickle_with_trailing_defaults(NNPreferenceDataset)
