---
id: FEAT-166
title: "[FEAT-166] Add GenerativeNNModel.sample returning completion ids, masks and log-probs"
labels: ["enhancement", "area: inference", "priority: P2", "roadmap: 2026-12-03"]
sources: ["PA Q12 P-GEN G4", "PA code/post_a/01_grpo.py", "PB Q14 P-GEN"]
depends_on: ["FEAT-163", "FEAT-164", "FEAT-165"]
related_issues: [1000, 84, 964]
status: READY
---

**Category:** Inference · **Priority:** P2 · **Size:** L · **Evidence:** read at `747ac31` (develop); measured in the roadmap study at `5235014`

## Summary

FEAT-166: NNx can decode only one sequence per call, so an RL rollout of B prompts × G samples costs B·G sequential `generate` calls and returns text without log-probabilities. This ticket adds `GenerativeNNModel.sample(prompts_ids, *, num_generations, max_new_tokens, temperature, top_k, top_p, stop_token_ids, seed, pad_token_id) -> SampleBatch`. It decodes every row in one batched forward pass per step on the model's device and returns a frozen `SampleBatch(prompt_ids, prompt_mask, completion_ids, completion_mask, logprobs, group_index, finished)` of tensors. With one prompt and `num_generations=1`, the completion equals `generate_ids` with the same seed (tested for 30 seeds). FEAT-186 (GRPO) consumes this interface.

## Context

**What happens today.** `generate` takes one text prompt and returns one string (`src/nnx/nn/generative_nn_model.py` L89–L104):

```python
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        stop: Optional[list[str]] = None,
        seed: Optional[int] = None,
        use_cache: bool = True,
        logits_chain: Optional[LogitsChain] = None,
        on_token: Optional[Callable[[int], None]] = None,
        logits_pipeline: Optional[OrderedLogitsPipeline] = None,
    ) -> str:
```

Its cached loop feeds a `(1, 1)` tensor per step and samples one row (L401–L406):

```python
            else:
                ctx = torch.tensor([[generated[-1]]], dtype=torch.long, device=self.device)
                logits, past_kvs = cached_net.forward_with_cache(ctx, past_kvs=past_kvs)
            next_logits = logits[:, -1, :]
            adjusted = apply_chain(next_logits, token_history=generated, processors=processors)
            next_id = sample_next_token(adjusted, generator=gen)
```

After FEAT-163, `generate_ids` does the same on token ids. After FEAT-164 and FEAT-165, the primitives for a batch exist (`sample_next_tokens`, a padded `forward_with_cache`), but nothing decodes a batch.

**Why it matters.** The roadmap study (reports/NNx research and ecosystem roadmap.md, [permalink](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) ran GRPO on NNx in [`code/post_a/01_grpo.py`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/01_grpo.py). `GRPOObjective.rollout` calls `generate` once per prompt and sample; the script's `batched_rollout` decodes all rows at once over `forward_with_cache`. Its [output](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/01_grpo.out) lines 12–13: "per-step CPU ms (min of 5): NNx objective 61.7 | raw loop 11.7 | ratio 5.3x", "of which rollout of 32 samples: NNx generate() x32 51.0 ms vs raw batched 3.8 ms". [`nnx_mapping_posttraining_b.md`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md) Q12 built the same sampler ([`code/post_b/17_tts.py`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/17_tts.py), `batched_sample`): "[batched sampler, n=1] identical to NNx generate(seed=s) for 30/30 (problem, seed) pairs" and "8 samples x 16 tokens … batched sampler 12.7 ms (10079 tok/s, 6.4x)". GRPO also needs the per-token log-probabilities of the sampled tokens (the behaviour policy) and per-row masks; text output loses both. A prototype of this ticket's code measured 32 rows × 32 new tokens in one `sample` call at 20.4x less CPU time than 32 `generate_ids` calls (one thread, 2-layer `d_model=16` toy).

**History.**
- No board issue covers batched sampling or `SampleBatch`.
- #84 added `on_token`; `sample` returns tensors and takes no callback.
- #964 (FEAT-115) set `require_count` for generation counts; `sample` validates `num_generations`, `max_new_tokens`, `seed` and `pad_token_id` with it.
- #1000 (DEC-024, open) decides the future of `LogitsChain` and `OrderedLogitsPipeline`. `sample` takes neither: it builds the processors from its keyword arguments, so neither option changes it. Pipeline support in `sample` is out of scope until #1000 is decided.

**Background for the worker.**
- GRPO, Group Relative Policy Optimization (Shao et al. 2024, "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models", arXiv 2402.03300): an RL method that samples G completions per prompt, scores them, and uses each completion's reward relative to its group's mean as the advantage. It needs the completions as token ids, a mask of the real completion tokens, the group of each row, and the log-probability of each sampled token under the sampling policy.
- TRL's `GRPOTrainer` (Hugging Face TRL library, `trl/trainer/grpo_trainer.py`) orders the rows of a group consecutively, prompt `i`'s G completions at rows `i*G … i*G+G-1` (`repeat_interleave` order), and computes a token's log-probability as `log_softmax(logits / temperature)` gathered at the token, before any top-k or top-p filtering. `SampleBatch.logprobs` follows the same definition, so FEAT-186's first-iteration importance ratio is exactly 1.
- Log-probability of a sampled token: `log p(token | prefix)` under the model's distribution at that step.
- Left padding and `attention_mask`: FEAT-165. Prompts of different lengths are right-aligned and filled on the left with `pad_token_id`; `forward_with_cache(..., attention_mask=mask)` ignores padding keys and gives each row its unpadded positions. `mask` grows by one True column per decoded token.
- `forward_with_cache(tokens, past_kvs=None)`: the KV-cache seam (FEAT-163). The first call prefills the prompts; each later call feeds one new token per row with the returned cache.
- `sample_next_tokens(logits, *, generator=None)` (FEAT-164): one token per row, with the greedy marker and argmax fallback of `sample_next_token`, from one `torch.multinomial` call.
- Processor chain: `TopKFilter`, `TopPFilter`, then `TemperatureScaling` (NNx's canonical order; `temperature=0` is greedy and comes last).
- `_capture_training_modes` / `_restore_training_modes` (`src/nnx/utils.py`): snapshot every module's `training` flag and restore it; `generate` uses them so a call leaves the net's mode as it found it.
- `require_count` (`src/nnx/_validation.py` L140): NNx's integer validator; out-of-range message "`{owner} requires {field} >= 1, got 0`", and with both bounds "`{owner} requires {field} >= 0 and <= 47, got 48`".
- `torch.isin(elements, test_elements)` (torch ≥ 1.10): element-wise membership; every torch API in this ticket exists at the torch floor (2.4).

**Proposal.** The code below is written on top of FEAT-163, FEAT-164 and FEAT-165.

1. New file `src/nnx/generation/sample_batch.py`:

   ```python
   """SampleBatch — the token ids, masks and log-probabilities that
   ``GenerativeNNModel.sample`` returns."""

   from __future__ import annotations

   from dataclasses import dataclass

   import torch

   __all__ = ["SampleBatch"]


   @dataclass(frozen=True, eq=False)
   class SampleBatch:
       """Completions sampled for a batch of prompts, as tensors on the model's device.

       The batch has ``N = len(prompts) * num_generations`` rows, grouped by
       prompt: rows ``i * G`` to ``i * G + G - 1`` hold prompt ``i``'s ``G``
       completions (``repeat_interleave`` order, as TRL's GRPO trainer groups
       them). ``P`` is the longest prompt's length and ``C`` the number of
       decoding steps run (at most ``max_new_tokens``; fewer when every row
       stopped early).

       Attributes:
           prompt_ids: ``(N, P)`` ``torch.long``; each prompt is left-padded
               with ``pad_token_id``.
           prompt_mask: ``(N, P)`` ``torch.bool``; True at real prompt tokens.
           completion_ids: ``(N, C)`` ``torch.long``; the generated ids, then
               ``pad_token_id`` after the row's stop token.
           completion_mask: ``(N, C)`` ``torch.bool``; True at generated tokens,
               up to and including the stop token.
           logprobs: ``(N, C)`` ``torch.float32``; the log-probability of each
               generated token under the model's temperature-scaled
               distribution, ``log_softmax(logits / temperature)`` (temperature
               1 for greedy), before top-k and top-p; ``0.0`` where
               ``completion_mask`` is False.
           group_index: ``(N,)`` ``torch.long``; the index of the prompt each
               row came from.
           finished: ``(N,)`` ``torch.bool``; True for rows that emitted a stop
               token, False for rows cut at ``max_new_tokens``.
       """

       prompt_ids: torch.Tensor
       prompt_mask: torch.Tensor
       completion_ids: torch.Tensor
       completion_mask: torch.Tensor
       logprobs: torch.Tensor
       group_index: torch.Tensor
       finished: torch.Tensor

       def completions(self) -> list[list[int]]:
           """Each row's generated ids as a Python list, padding dropped."""
           rows = self.completion_ids.tolist()
           masks = self.completion_mask.tolist()
           return [
               [token for token, real in zip(row, mask, strict=True) if real]
               for row, mask in zip(rows, masks, strict=True)
           ]
   ```

   The interface FEAT-186 relies on, with `N = len(prompts_ids) * num_generations`, `P` = the longest prompt, `C` = steps run (`1 <= C <= max_new_tokens`), every tensor on `model.device`:

   | Field | dtype | Shape | Content |
   |---|---|---|---|
   | `prompt_ids` | `torch.long` | `(N, P)` | prompts, left-padded with `pad_token_id` |
   | `prompt_mask` | `torch.bool` | `(N, P)` | True at real prompt tokens |
   | `completion_ids` | `torch.long` | `(N, C)` | generated ids; `pad_token_id` after the stop token |
   | `completion_mask` | `torch.bool` | `(N, C)` | True up to and including the stop token |
   | `logprobs` | `torch.float32` | `(N, C)` | `log_softmax(logits.float() / τ)` at the generated token, `τ = temperature` (1 when `temperature == 0`), before top-k/top-p; 0.0 where masked |
   | `group_index` | `torch.long` | `(N,)` | `arange(len(prompts_ids)).repeat_interleave(num_generations)` |
   | `finished` | `torch.bool` | `(N,)` | True if the row emitted a stop id |

2. `src/nnx/generation/__init__.py`: `from .sample_batch import SampleBatch`; add `"SampleBatch"` to `__all__` after `"sample_next_tokens"`; in the module docstring list add "* :class:`SampleBatch` — what ``GenerativeNNModel.sample`` returns: prompt and completion ids, masks, log-probs, group index and finished flags." `src/nnx/__init__.py`: add `SampleBatch` to the `from .generation import (...)` block and `"SampleBatch"` to `__all__` after `"sample_next_tokens"`. `tests/test_public_api_exports.py::test_core_public_exports_are_available_from_top_level`: add `"SampleBatch"`. `scripts/docs/api_reference_catalog.txt` §18.1: add `@api nnx.generation.SampleBatch` after `@api nnx.generation.sample_next_tokens` (added by FEAT-164), followed by a blank line.

3. `src/nnx/nn/generative_nn_model.py`:
   - Imports: `from ..generation.sample_batch import SampleBatch`; `from ..generation.sampling import sample_next_token, sample_next_tokens`.
   - FEAT-163's `_prompt_token_ids`: add a keyword `name: str = "prompt_ids"` and use it in the two places that name the field: `require_count(v, f"{name}[{i}]", ...)` and `f"{owner} requires {name}[{i}] >= 0{limit}, got {token}"`. With the default the messages are unchanged.
   - Add after `_stop_token_ids`:

     ```python
     def _prompt_batch(value: object, *, owner: str, vocab_size: Optional[int]) -> list[list[int]]:
         """Prompts as lists of token ids: a 2-D integer tensor (one row per
         prompt) or a non-empty sequence of prompts, each as
         :func:`_prompt_token_ids` reads it."""
         if isinstance(value, torch.Tensor):
             if value.dim() != 2:
                 raise ValueError(
                     f"{owner} prompts_ids must be a sequence of prompts or a 2-D integer tensor, "
                     f"got a {value.dim()}-D tensor"
                 )
             value = list(value)
         elif isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
             raise ValueError(f"{owner} prompts_ids must be a sequence of prompts, got {value!r}")
         prompts = [
             _prompt_token_ids(row, owner=owner, vocab_size=vocab_size, name=f"prompts_ids[{i}]")
             for i, row in enumerate(cast(Iterable[Any], value))
         ]
         if not prompts:
             raise ValueError(f"{owner} needs at least one prompt")
         return prompts
     ```

   - Add the public method after `generate_ids`. Signature and docstring:

     ```python
         def sample(
             self,
             prompts_ids: Union[Sequence[Sequence[int]], torch.Tensor],
             *,
             num_generations: int = 1,
             max_new_tokens: int = 64,
             temperature: float = 1.0,
             top_k: Optional[int] = None,
             top_p: Optional[float] = None,
             stop_token_ids: Optional[Sequence[int]] = None,
             seed: Optional[int] = None,
             pad_token_id: int = 0,
         ) -> SampleBatch:
             """Sample ``num_generations`` completions per prompt in one batch.

             Every row decodes in the same forward pass. Prompts of different
             lengths are left-padded; the net's ``forward_with_cache`` then
             receives ``attention_mask=`` (a ``(rows, cached + new)`` bool tensor,
             True at real tokens). Rows are ``repeat_interleave``-grouped (all
             completions of prompt 0, then of prompt 1, ...). A row stops after
             it emits a stop id; decoding ends when every row stopped or after
             ``max_new_tokens`` steps. The window never slides: the longest
             prompt plus ``max_new_tokens`` must fit the context window.

             The processors are those ``generate`` builds from the same
             arguments (top-k, top-p, then temperature; ``temperature=0`` is
             greedy), and one seeded ``torch.Generator`` on the model's device
             draws every row. With one prompt and ``num_generations=1`` the
             completion equals ``generate_ids(prompt, ..., seed=seed)``.

             Args:
                 prompts_ids: the prompts' token ids: a sequence of prompts (each a
                     sequence of ints or a 1-D integer tensor) or a 2-D integer
                     tensor with one prompt per row.
                 num_generations: completions per prompt (``>= 1``).
                 max_new_tokens: decoding steps at most (``>= 1``).
                 temperature, top_k, top_p: as for :meth:`generate`.
                 stop_token_ids: ids that end a row (the stop id is kept).
                 seed: seeds the generator; ``None`` uses torch's default RNG.
                 pad_token_id: the id written at padded prompt positions and after
                     a row's stop. The masks, not this value, mark real tokens.

             Returns:
                 A :class:`~nnx.generation.SampleBatch` on the model's device.

             Runs under ``torch.no_grad()`` with the net in eval mode, restoring
             its training modes afterwards, as :meth:`generate` does.
             """
     ```

     Body, in this order:

     ```python
             owner = "GenerativeNNModel.sample"
             num_generations = require_count(num_generations, "num_generations", owner=owner, minimum=1)
             max_new_tokens = require_count(max_new_tokens, "max_new_tokens", owner=owner, minimum=1)
             if seed is not None:
                 seed = require_count(seed, "seed", owner=owner, minimum=0, maximum=2**64 - 1)
             vocab_size = getattr(self.net_params, "vocab_size", None)
             pad_token_id = require_count(
                 pad_token_id, "pad_token_id", owner=owner, minimum=0, maximum=None if vocab_size is None else vocab_size - 1
             )
             stops = _stop_token_ids(stop_token_ids, owner=owner)
             prompts = _prompt_batch(prompts_ids, owner=owner, vocab_size=vocab_size)
             window = self._context_window()
             longest = max(len(prompt) for prompt in prompts)
             if longest + max_new_tokens > window:
                 raise ValueError(
                     f"{owner} needs the longest prompt ({longest} tokens) plus max_new_tokens ({max_new_tokens}) "
                     f"to fit the context window of {window} tokens; sample does not slide the window"
                 )
             if not callable(getattr(self.net, "forward_with_cache", None)):
                 raise ValueError(f"{owner} needs a net with forward_with_cache; {type(self.net).__name__} has none")
             forward_with_cache = cast(Any, self.net).forward_with_cache
             ragged = len({len(prompt) for prompt in prompts}) > 1
             if ragged and "attention_mask" not in inspect.signature(forward_with_cache).parameters:
                 raise ValueError(
                     f"{owner}: prompts of different lengths need padding, and {type(self.net).__name__}.forward_with_cache "
                     "takes no attention_mask; pass prompts of one length"
                 )
             processors: list[LogitsProcessor] = []
             if top_k is not None:
                 processors.append(TopKFilter(top_k=top_k))
             if top_p is not None:
                 processors.append(TopPFilter(top_p=top_p))
             temperature_stage = TemperatureScaling(temperature=temperature)
             processors.append(temperature_stage)
             scale = temperature_stage.temperature if temperature_stage.temperature > 0 else 1.0

             device = self.device
             prompt_ids = torch.full((len(prompts), longest), pad_token_id, dtype=torch.long)
             prompt_mask = torch.zeros((len(prompts), longest), dtype=torch.bool)
             for index, prompt in enumerate(prompts):
                 prompt_ids[index, longest - len(prompt) :] = torch.tensor(prompt, dtype=torch.long)
                 prompt_mask[index, longest - len(prompt) :] = True
             prompt_ids = prompt_ids.repeat_interleave(num_generations, dim=0).to(device)
             prompt_mask = prompt_mask.repeat_interleave(num_generations, dim=0).to(device)
             group_index = torch.arange(len(prompts), device=device).repeat_interleave(num_generations)
             rows = prompt_ids.size(0)
             stop_ids = torch.tensor(sorted(stops), dtype=torch.long, device=device)
             gen = None
             if seed is not None:
                 gen = torch.Generator(device=device)
                 gen.manual_seed(int(seed))

             finished = torch.zeros(rows, dtype=torch.bool, device=device)
             step_ids: list[torch.Tensor] = []
             step_masks: list[torch.Tensor] = []
             step_logprobs: list[torch.Tensor] = []
             attention = prompt_mask if ragged else None
             training_modes = _capture_training_modes(self.net)
             self.net.eval()
             try:
                 with torch.no_grad():
                     padding = {} if attention is None else {"attention_mask": attention}
                     logits, cache = forward_with_cache(prompt_ids, past_kvs=None, **padding)
                     for step in range(max_new_tokens):
                         raw = logits[:, -1, :]
                         chosen = sample_next_tokens(
                             apply_chain(raw, token_history=[], processors=processors), generator=gen
                         )
                         live = ~finished
                         logprob = (
                             torch.log_softmax(raw.float() / scale, dim=-1).gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
                         )
                         step_ids.append(torch.where(live, chosen, torch.full_like(chosen, pad_token_id)))
                         step_masks.append(live)
                         step_logprobs.append(torch.where(live, logprob, torch.zeros_like(logprob)))
                         if stops:
                             finished = finished | (live & torch.isin(chosen, stop_ids))
                         if step == max_new_tokens - 1 or (stops and bool(finished.all())):
                             break
                         if attention is not None:
                             attention = torch.cat([attention, torch.ones(rows, 1, dtype=torch.bool, device=device)], dim=1)
                             padding = {"attention_mask": attention}
                         logits, cache = forward_with_cache(step_ids[-1].unsqueeze(-1), past_kvs=cache, **padding)
             finally:
                 _restore_training_modes(training_modes)
             return SampleBatch(
                 prompt_ids=prompt_ids,
                 prompt_mask=prompt_mask,
                 completion_ids=torch.stack(step_ids, dim=1),
                 completion_mask=torch.stack(step_masks, dim=1),
                 logprobs=torch.stack(step_logprobs, dim=1),
                 group_index=group_index,
                 finished=finished,
             )
     ```

     Notes for the worker:
     - The loop calls the module-level name `apply_chain` (not a local alias): existing tests monkeypatch `nnx.nn.generative_nn_model.apply_chain`.
     - `attention_mask` is passed only when the prompts differ in length, so a batch of equal prompts (and one prompt) runs exactly `generate_ids`'s computation; that is what makes the 30-seed parity exact.
     - The only host reads per step are `bool(finished.all())` when stop ids are set; without stop ids there is none until the end.
     - `repetition_penalty`, `logits_chain`, `logits_pipeline`, `use_cache=False` and `on_token` are not parameters of `sample`.

4. Docs.
   - `docs/lm.md` §1 table, row `nnx.GenerativeNNModel`: append "`sample(prompts_ids, num_generations, ...) -> SampleBatch` decodes a batch (§4.8)." Add a row: "| `nnx.SampleBatch` | Frozen dataclass of tensors returned by `GenerativeNNModel.sample`: `prompt_ids`, `prompt_mask`, `completion_ids`, `completion_mask`, `logprobs`, `group_index`, `finished`; `.completions()` lists the generated ids. |"
   - `docs/lm.md`: add after §4.7 (FEAT-163):

     ````markdown
     ### 4.8. Sample a batch of completions

     `sample` decodes several prompts, and several completions per prompt, in one
     batched forward pass per step, on the model's device:

     ```python
     batch = model.sample(
         [[3, 7, 1], [9, 4, 4, 2, 8]],
         num_generations=4,
         max_new_tokens=32,
         temperature=0.8,
         top_k=50,
         stop_token_ids=[2],
         seed=0,
     )
     batch.completion_ids   # (8, C) long; rows 0-3 answer prompt 0, rows 4-7 prompt 1
     batch.completion_mask  # (8, C) bool; True up to and including the stop id
     batch.logprobs         # (8, C) float32; log_softmax(logits / temperature) at each token
     batch.completions()    # list of generated id lists, padding dropped
     ```

     Prompts of different lengths are left-padded with `pad_token_id`
     (default 0) and masked, so each row decodes as if alone. The window does
     not slide: the longest prompt plus `max_new_tokens` must fit `max_seq_len`.
     One seeded generator draws every row; with one prompt and
     `num_generations=1`, `sample` returns the ids `generate_ids` returns for
     the same seed. `logprobs` are taken before top-k and top-p, the definition
     TRL's GRPO trainer uses for its old log-probabilities.
     ````

5. `CHANGELOG.md`, `[Unreleased]` → `### Added`:

   ```markdown
   - **`GenerativeNNModel.sample` decodes a batch.** `sample(prompts_ids, num_generations=, max_new_tokens=, temperature=, top_k=, top_p=, stop_token_ids=, seed=, pad_token_id=)` samples every row in one forward pass per step and returns a `SampleBatch` of tensors on the model's device: left-padded prompt ids and mask, completion ids and mask, per-token log-probs (`log_softmax(logits / temperature)`), the group index and finished flags. With one prompt and one generation it returns the ids of `generate_ids` with the same seed.
   ```

6. Regenerate the API reference: `uv run python -m scripts.docs.build_api_reference`.

7. Add `tests/test_sample.py` with the tests below. Fixture: `VOCAB = 48`; `_model(window=64, seed=0)` builds, after `torch.manual_seed(seed)`, a `GenerativeNNModel(net_params=NNTransformerParams(input_dim=48, output_dim=48, vocab_size=48, dropout_prob=0.0, n_layers=2, n_heads=2, d_model=16, ffn_mult=2, max_seq_len=window), params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))`. `PROMPTS = [[5, 9, 2], [7, 1, 3, 3, 8, 4, 6], [11, 12, 13, 14, 15]]`.

**Worker setup.** Branch from `develop` after FEAT-163, FEAT-164 and FEAT-165 have merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `tests/test_sample.py::test_one_row_equals_generate_ids_for_thirty_seeds`, parametrized over `{}`, `{"top_k": 8}`, `{"top_p": 0.9}` and `{"top_k": 8, "top_p": 0.8, "temperature": 0.7}`: for seeds 0–29 and prompt `PROMPTS[seed % 3]`, `model.sample([prompt], max_new_tokens=16, seed=seed, **filters).completion_ids[0].tolist() == model.generate_ids(prompt, max_new_tokens=16, seed=seed, **filters)` (30/30 per filter set). Check: `uv run pytest tests/test_sample.py::test_one_row_equals_generate_ids_for_thirty_seeds`
- [ ] `test_the_batch_has_the_documented_fields`: `sample(PROMPTS, num_generations=4, max_new_tokens=6, seed=1)` is a `SampleBatch` whose fields have exactly the dtypes and shapes of the table in step 1 (`N=12`, `P=7`, `C=6`) on `model.device`; `group_index` is `[0]*4 + [1]*4 + [2]*4`; `prompt_mask.sum(-1)` is `[3]*4 + [7]*4 + [5]*4`; row 0's `prompt_ids` is `[0, 0, 0, 0, 5, 9, 2]`; without stop ids no row is finished and the completion mask is all True. Check: `uv run pytest tests/test_sample.py::test_the_batch_has_the_documented_fields`
- [ ] `test_each_padded_row_matches_its_prompt_decoded_alone`: with `temperature=0.0` and `max_new_tokens=8`, row `r` of `sample(PROMPTS, ...)` equals `generate_ids(PROMPTS[r], ...)`. Check: `uv run pytest tests/test_sample.py::test_each_padded_row_matches_its_prompt_decoded_alone`
- [ ] `test_logprobs_match_a_full_forward_of_each_row`: for `sample(PROMPTS, num_generations=2, max_new_tokens=10, temperature=0.8, top_k=6, seed=4)`, each row's masked `logprobs` equal `log_softmax(model.net(prompt + completion)[0, len(prompt) - 1 : -1].float() / 0.8)` gathered at the completion tokens, within `atol=1e-5, rtol=1e-5`. Check: `uv run pytest tests/test_sample.py::test_logprobs_match_a_full_forward_of_each_row`
- [ ] `test_a_row_stops_after_its_stop_id_and_is_padded`: with `free = model.sample(PROMPTS, max_new_tokens=12, temperature=0.0)`, `stop = int(free.completion_ids[1, 2])` and `batch = model.sample(PROMPTS, max_new_tokens=12, temperature=0.0, stop_token_ids=[stop], pad_token_id=47)`, each row's `completions()` is the free run cut after its first `stop`, `finished` is True exactly for rows containing `stop`, `completion_mask` is True up to and including the stop, and after it `completion_ids` is 47 and `logprobs` 0.0. Check: `uv run pytest tests/test_sample.py::test_a_row_stops_after_its_stop_id_and_is_padded`
- [ ] `test_decoding_ends_when_every_row_stopped`: with `free = model.sample([PROMPTS[0]], max_new_tokens=12, temperature=0.0).completions()[0]`, the same call with `stop_token_ids=[free[3]]` returns `C = free.index(free[3]) + 1` columns and `finished.all()`. Check: `uv run pytest tests/test_sample.py::test_decoding_ends_when_every_row_stopped`
- [ ] `test_the_same_seed_gives_the_same_batch_and_training_mode_is_restored`: two calls with `seed=11` give equal `completion_ids` and `logprobs`, and a net in train mode is in train mode afterwards. Check: `uv run pytest tests/test_sample.py::test_the_same_seed_gives_the_same_batch_and_training_mode_is_restored`
- [ ] `test_sample_refuses_bad_arguments`, parametrized, all `ValueError`: `prompts_ids=[]` → "needs at least one prompt"; `[[1, 2], []]` → "needs at least one prompt token id"; `[[1, -2]]` → `requires prompts_ids\[0\]\[1\] >= 0`; `[[1, 48]]` → `requires prompts_ids\[0\]\[1\] >= 0 and < vocab_size=48, got 48`; `torch.tensor([1, 2])` → "a 2-D integer tensor, got a 1-D tensor"; `"abc"` → "prompts_ids must be a sequence of prompts"; `num_generations=0` → "num_generations >= 1"; `max_new_tokens=0` → "max_new_tokens >= 1"; `pad_token_id=48` → "requires pad_token_id >= 0 and <= 47, got 48"; a 60-token prompt with `max_new_tokens=5` → `longest prompt \(60 tokens\) plus max_new_tokens \(5\)`. Check: `uv run pytest tests/test_sample.py::test_sample_refuses_bad_arguments`
- [ ] `test_ragged_prompts_need_a_net_that_takes_attention_mask`: a registered net (`"tests.fixed_length_lm"`, registered and unregistered in the test) of class `FixedLengthLM(nn.Module)`, which wraps a `TransformerNN` (vocab 48, `max_seq_len=16`), exposes `max_seq_len = 16`, and defines `forward(tokens)` and `forward_with_cache(tokens, past_kvs=None)` that call the wrapped net's without an `attention_mask`, refuses `sample([[1, 2], [3, 4, 5]], max_new_tokens=3)` with `ValueError` matching `FixedLengthLM.forward_with_cache takes no attention_mask`, and `sample([[1, 2], [3, 4]], num_generations=2, max_new_tokens=3)` returns `(4, 3)` completion ids. Check: `uv run pytest tests/test_sample.py::test_ragged_prompts_need_a_net_that_takes_attention_mask`
- [ ] `test_a_batch_of_thirty_two_is_faster_than_thirty_two_generate_ids_calls`: with `torch.set_num_threads(1)` (restored in `finally`), a window-128 model, prompt `list(range(1, 9))` and 32 new tokens, the best of 3 interleaved `time.process_time()` measurements of 32 `generate_ids` calls (seeds 0–31) is at least 3x that of one `sample([prompt], num_generations=32, ...)`. Check: `uv run pytest tests/test_sample.py::test_a_batch_of_thirty_two_is_faster_than_thirty_two_generate_ids_calls`
- [ ] Written first: the new tests fail on `develop` plus FEAT-163, FEAT-164 and FEAT-165 (`ImportError: cannot import name 'SampleBatch'`). Check: `uv run pytest tests/test_sample.py -q` on that base with only the test added reports a collection error
- [ ] `generate` and `generate_ids` are unchanged. Check: `uv run pytest tests/test_generative_nn_model.py tests/test_generate_ids.py tests/test_batched_sampling.py tests/test_transformer_padded_cache.py`
- [ ] `tests/test_public_api_exports.py` lists `SampleBatch` and passes, and `tests/test_imports.py` passes. Check: `uv run pytest tests/test_public_api_exports.py tests/test_imports.py`
- [ ] `docs/lm.md` has §4.8 and `docs/api.md` is regenerated; the docs build passes. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The CHANGELOG bullet of step 5 is under `[Unreleased]` → `### Added`. Check: `grep -c "GenerativeNNModel.sample. decodes a batch" CHANGELOG.md` prints 1.

## Evidence

| Location | What it shows |
|---|---|
| [generative_nn_model.py L89-L104](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/generative_nn_model.py#L89-L104) | `generate` takes one text prompt and returns a string. |
| [generative_nn_model.py L338-L415](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/generative_nn_model.py#L338-L415) | The cached loop decodes one row, one token at a time. |
| [generative_nn_model.py L218-L251](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/generative_nn_model.py#L218-L251) | The processor order and the seeded generator on the model's device, which `sample` reproduces. |
| [sampling.py L17-L63](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/generation/sampling.py#L17-L63) | `sample_next_token` takes one row (FEAT-164 adds the batched form). |
| [transformer_nn.py L103-L107](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_nn.py#L103-L107) | `forward_with_cache` (FEAT-165 adds `attention_mask`). |
| [api_reference_catalog.txt L1108-L1148](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L1108-L1148) | The Generation section of the API catalog. |
| [01_grpo.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/01_grpo.py) | `GRPOObjective.rollout` (one `generate` per sample) and `batched_rollout` (the reference batched loop). |
| [01_grpo.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/01_grpo.out) | Lines 12–13: 5.3x step overhead; 51.0 ms vs 3.8 ms for 32 samples. |
| [17_tts.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/17_tts.py) | `batched_sample`: the batched sampler checked against `generate` for 30 seeds. |
| [nnx_mapping_posttraining_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md) | P-GEN G4: `sample` and `SampleBatch(prompt_ids, prompt_mask, completion_ids, completion_mask, logprobs, group_index, finished)`. |
| [nnx_mapping_posttraining_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md) | Q12: 30/30 seed parity, 6.4x for 8 samples; P-GEN API. |
| [Roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The generation gaps the study ranked. |
| #84, #964, #1000 | History above. |

## Scope

**In:** `GenerativeNNModel.sample`; `SampleBatch` and its exports; `_prompt_batch` and the `name` keyword of `_prompt_token_ids`; docs, catalog and CHANGELOG.

**Out:**
- A repetition penalty, `logits_chain` and `logits_pipeline` in `sample`: no ticket (FEAT-164's tensor histories make a penalty possible later; the pipeline waits on #1000).
- A refusal of `temperature=0` with log-probs (proposed in the post-training notes): not adopted; greedy rows report `log_softmax(logits)` at the argmax.
- Text prompts (`Sequence[str]`): no ticket; `sample` takes token ids.
- A sliding window in `sample`: refused instead.
- A preallocated cache in `sample`: FEAT-167.
- The GRPO objective that consumes `SampleBatch`: FEAT-186.
- Speculative decoding: no ticket.

## Dependencies

**Blocked by:** FEAT-163 (`generate_ids`, `_context_window`, `_prompt_token_ids`, `_stop_token_ids`, registered nets), FEAT-164 (`sample_next_tokens`), FEAT-165 (`attention_mask` on `forward_with_cache`).

**Blocks:** FEAT-167, FEAT-186.

**Related:** #1000 (open; `sample` takes no chain or pipeline, so neither option changes it), #84, #964.
