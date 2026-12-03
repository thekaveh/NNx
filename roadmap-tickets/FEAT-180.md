---
id: FEAT-180
title: "[FEAT-180] Make DPO's response log-prob helper public"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["PA Q12 P-PREF-LOSS F1", "PA Q3", "code/post_a/03_dpo_family.py", "code/post_a/05_kto.py"]
depends_on: ["FIX-164"]
related_issues: [888, 981]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-180: Every preference or RL loss built on NNx needs the log-probability of a response given its prompt. The only implementation is the private `_response_logprobs` in `src/nnx/paradigms/dpo.py`, which the roadmap study's DPO, SimPO, ORPO and KTO scripts all import by its private name. This ticket adds the public, validated `nnx.response_logprobs(net, prompt_ids, response_ids, pad_token_id, *, prompt_packing=True, per_token=False)`. With `per_token=True` it returns per-token log-probs and their mask, which RL and on-policy distillation need. The private function stays unchanged under its name. Its forward output is now scored in float32 when the net runs in float16 or bfloat16.

## Context

**What happens today.** `_response_logprobs` (`src/nnx/paradigms/dpo.py` L338-L359) is the single place that turns `(prompt_ids, response_ids)` into summed response log-probs, in the padded or the packed layout:

```python
    if not prompt_packing:
        full_ids = torch.cat([prompt_ids, response_ids], dim=1)
        return _response_logprob(net, full_ids, prompt_ids.shape[1], pad_token_id=pad_token_id)
    packed_ids, prompt_lens = _pack_prompt_first(prompt_ids, response_ids, pad_token_id)
    return _packed_response_logprob(net, packed_ids, prompt_lens, pad_token_id=pad_token_id)
```

It validates nothing (its arguments come from the DPO step), it only returns sums, and its two scorers take `log_softmax` of the raw forward output (`logits = net(full_ids)` at L320, `logits = net(packed_ids)` at L401). Under a bfloat16 autocast that `log_softmax` and the sum run in bfloat16.

The roadmap study imports it by its private name in every preference script, e.g. `code/post_a/03_dpo_family.py` line 23:

```python
from nnx.paradigms.dpo import _response_logprobs   # private (dpo.py:334): summed response log-probs, packed layout
```

**Why it matters.**
- FEAT-181 (`dpo_objective`), FEAT-182 (`kto_objective`) and the RL tickets that follow need this function. Users writing their own preference loss need it too. A private name gives no stability promise and no argument checks: a wrong dtype or row count fails deep inside the forward.
- RL losses (GRPO's clipped ratio, on-policy distillation's reverse KL) work per token, not per sequence. NNx has no per-token form.
- FEAT-181 trains through the objective engine, which allows bfloat16. The log-softmax and the sum must then run in float32, as `KDObjective` already does through `ctx.full_precision`.

**History.**
- The roadmap study (`nnx_mapping_posttraining_a.md` Q12, P-PREF-LOSS F1) proposes exactly this: "promotes `_response_logprobs` (`:334`); `per_token=True` returns `(B,T)` plus a mask for RL and OPD. Tests: equals the private helper; per-token sums equal the summed output."
- The plan asks that "the private name stays as an alias". This ticket keeps `_response_logprobs` as the unchecked core that the DPO step calls on every batch, with its signature unchanged, and puts the checks in the public function only. Code that imports the private name keeps working.
- FIX-164 makes the DPO batch check strict. This ticket uses the same rules (2-D `torch.long`, equal rows) for the public function's arguments.
- #888 (FIX-131, open) documents the no-valid-token refusals; this ticket reuses `_require_prompt_tokens`, whose message #888 documents, and edits none of #888's places.
- #981 (FEAT-132, open) refactors `_require_response_tokens` / `_require_prompt_tokens` behind `_first_empty_row`, which does not exist at `747ac31`. This ticket only calls `_require_prompt_tokens`, whose signature #981 keeps.

**Background for the worker.**
- **Teacher-forcing scoring.** A causal language model maps token ids `(B, T)` to logits `(B, T, vocab)`; the logit at position `t-1` predicts the token at `t`. The log-probability of a response given its prompt is the sum, over the response positions, of `log_softmax(logits)[t-1, token_t]`. DPO (Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model", 2023, arXiv 2305.18290) uses these sums for the chosen and the rejected response.
- **Per-token log-probs and RL.** GRPO (Shao et al., "DeepSeekMath", 2024, arXiv 2402.03300) and on-policy distillation (Agarwal et al., "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes", 2023, arXiv 2306.13649) weight each response token separately, so they need the `(B, T_r)` per-token values and a mask of which positions count.
- **Padded vs packed layout.** `NNPreferenceDataset` right-pads prompts and responses. The padded layout scores `[prompt incl. its pads | response]`, so the prompt's pads sit between prompt and response. The packed layout (`prompt_packing=True`, the DPO default since #1004) builds each row as `[valid prompt | valid response | pads]` with `_pack_prompt_first` (L362-L384), so the trailing pads cannot reach the response under causal attention. A pad id inside a response is dropped by packing, and the next valid token moves up one position.
- **`pad_token_id`.** Positions holding it are not scored. `None` means nothing is padded and every position is scored.
- **`require_count`** (`src/nnx/_validation.py` L140): returns an integral value as a plain `int` or raises `ValueError` naming the owner and the field. `shown(value)` formats a value for an error message.
- **`_require_prompt_tokens`** (L270-L286) raises `ValueError("DPO prompt of batch row {row} has no valid tokens (...)")`. A packed row needs at least one prompt token, because the first response token is scored by the logit before it.
- **`full_precision(tensor)`** (`src/nnx/_dtypes.py` L11-L14, re-exported by `src/nnx/_step_helpers.py` L27 since #1160): a float16 / bfloat16 tensor as float32, anything else unchanged. For the float32 DPO factory it is the identity, so factory results do not change.
- **Exports.** Public names are imported in `src/nnx/paradigms/__init__.py` and in the `from .paradigms import (...)` block of `src/nnx/__init__.py` (L207-L226), and listed in both `__all__`s. `tests/test_public_api_exports.py` checks facades by subset only, so it needs no change.
- **API reference.** `scripts/docs/api_reference_catalog.txt` lists, by hand, the names `docs/api.md` documents. Regenerate `docs/api.md` with `uv run python -m scripts.docs.build_api_reference`; never edit it by hand.

**Proposal.**
1. In `src/nnx/paradigms/dpo.py`:
   1. Change `from typing import Optional` (L33) to `from typing import Optional, Union`.
   2. Change the `_step_helpers` import (L38) to:

      ```python
      from .._step_helpers import finalize_step, freeze_apart, full_precision, imperative_step, pinned_eval
      ```
   3. In `_response_logprob`, replace `    logits = net(full_ids)` (L320) with `    logits = full_precision(net(full_ids))`.
   4. In `_packed_response_logprob`, replace `    logits = net(packed_ids)` (L401) with `    logits = full_precision(net(packed_ids))`.
   5. Insert the following three functions between `_require_prompt_tokens` (ends L286) and `_response_logprob` (L289). `_response_logprobs` (L338-L359) stays exactly as it is.

      ```python
      def response_logprobs(
          net: torch.nn.Module,
          prompt_ids: torch.Tensor,
          response_ids: torch.Tensor,
          pad_token_id: Optional[int],
          *,
          prompt_packing: bool = True,
          per_token: bool = False,
      ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
          """Log-probabilities of each response given its prompt under ``net``, summed or per token.

          Teacher-forcing scoring, exactly as :func:`dpo_train_step_factory`
          scores its chosen and rejected responses: ``net`` maps ``(B, T)``
          token ids to ``(B, T, vocab)`` logits, and the logit before each
          response position scores the token there. Positions holding
          ``pad_token_id`` are not scored (with ``None`` every position is).
          ``net`` runs as it is: in its current mode, with gradients unless the
          caller wraps the call in ``torch.no_grad()``. A float16 or bfloat16
          forward is scored in float32.

          Args:
              net: the language model's network (``model.net``).
              prompt_ids: ``(B, T_p)`` ``torch.long`` prompt ids, right-padded
                  with ``pad_token_id``.
              response_ids: ``(B, T_r)`` ``torch.long`` response ids,
                  right-padded with ``pad_token_id``.
              pad_token_id: the padding id, or ``None`` when nothing is padded.
              prompt_packing: ``True`` (the default, as in
                  :func:`dpo_train_step_factory`) places each response right
                  after its valid prompt tokens and moves all padding to the end
                  of the row; ``False`` scores the response after the padded
                  prompt.
              per_token: ``False`` returns the ``(B,)`` sums; ``True`` returns
                  ``(token_logps, mask)``, both ``(B, T_r)`` and aligned with
                  ``response_ids``'s columns: ``mask`` is ``True`` where a
                  position is scored, and ``token_logps`` is 0 where it is not.

          Returns:
              A ``(B,)`` tensor, or the ``(token_logps, mask)`` pair with
              ``per_token=True``.

          Raises:
              TypeError: if ``net`` is not a ``torch.nn.Module``.
              ValueError: if ``prompt_ids`` or ``response_ids`` is not a 2-D
                  ``torch.long`` tensor, the two hold different numbers of rows,
                  ``prompt_ids`` has no column, ``pad_token_id`` is not ``None``
                  or a non-negative integer, ``prompt_packing`` or ``per_token``
                  is not a ``bool``, or, with ``prompt_packing``, a prompt row
                  has no valid token.
          """
          if not isinstance(net, torch.nn.Module):
              raise TypeError(f"response_logprobs needs a torch.nn.Module net (a model's .net), got {type(net).__name__}")
          for name, ids in (("prompt_ids", prompt_ids), ("response_ids", response_ids)):
              if not torch.is_tensor(ids) or ids.ndim != 2 or ids.dtype != torch.long:
                  raise ValueError(
                      f"response_logprobs requires {name} to be a 2-D torch.long tensor of token ids, got {_described(ids)}"
                  )
          if prompt_ids.shape[0] != response_ids.shape[0]:
              raise ValueError(
                  "response_logprobs requires prompt_ids and response_ids to have the same number of rows, got "
                  f"{prompt_ids.shape[0]} and {response_ids.shape[0]}"
              )
          if prompt_ids.shape[1] == 0:
              raise ValueError(
                  "response_logprobs requires at least one prompt column: the first response token is scored by the logit before it"
              )
          if pad_token_id is not None:
              pad_token_id = require_count(pad_token_id, "pad_token_id", owner="response_logprobs", minimum=0)
          for flag_name, flag in (("prompt_packing", prompt_packing), ("per_token", per_token)):
              if not isinstance(flag, bool):
                  raise ValueError(
                      f"response_logprobs requires {flag_name} to be a bool, got {shown(flag)} of type {type(flag).__name__}"
                  )
          if prompt_packing:
              _require_prompt_tokens(prompt_ids, pad_token_id)
          if per_token:
              return _response_token_logprobs(
                  net, prompt_ids, response_ids, pad_token_id=pad_token_id, prompt_packing=prompt_packing
              )
          return _response_logprobs(net, prompt_ids, response_ids, pad_token_id=pad_token_id, prompt_packing=prompt_packing)


      def _response_token_logprobs(
          net: torch.nn.Module,
          prompt_ids: torch.Tensor,
          response_ids: torch.Tensor,
          *,
          pad_token_id: Optional[int],
          prompt_packing: bool,
      ) -> tuple[torch.Tensor, torch.Tensor]:
          """``(token_logps, mask)``, both ``(B, T_r)`` and aligned with
          ``response_ids``'s columns: the log-prob of each scored response token
          (0 elsewhere) and where a token is scored (not ``pad_token_id``; every
          position without one). Unchecked: :func:`response_logprobs` validates."""
          if pad_token_id is None:
              mask = torch.ones_like(response_ids, dtype=torch.bool)
          else:
              mask = response_ids != pad_token_id
          if not prompt_packing:
              full_ids = torch.cat([prompt_ids, response_ids], dim=1)
              log_probs = F.log_softmax(full_precision(net(full_ids)), dim=-1)
              response_log_probs = log_probs[:, prompt_ids.shape[1] - 1 : -1, :]
              token_logp = response_log_probs.gather(dim=-1, index=response_ids.unsqueeze(-1)).squeeze(-1)
              return token_logp * mask, mask
          packed_ids, prompt_lens = _pack_prompt_first(prompt_ids, response_ids, pad_token_id)
          log_probs = F.log_softmax(full_precision(net(packed_ids)), dim=-1)
          # Column t - 1 scores the packed token at position t.
          packed_logp = log_probs[:, :-1, :].gather(dim=-1, index=packed_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
          # The k-th valid response token (k from 0) sits at packed position prompt_len + k.
          rank = mask.long().cumsum(dim=1) - 1
          column = (prompt_lens.to(packed_ids.device).unsqueeze(1) + rank - 1).clamp(
              min=0, max=max(packed_logp.shape[1] - 1, 0)
          )
          return packed_logp.gather(dim=1, index=column) * mask, mask


      def _described(value: object) -> str:
          """How a refusal names a batch entry: ``a 1-D torch.bool tensor of shape (2,)``."""
          if torch.is_tensor(value):
              return f"a {value.ndim}-D {value.dtype} tensor of shape {tuple(value.shape)}"
          return f"an object of type {type(value).__name__}"
      ```

      How the packed per-token path maps back to response columns: `packed_logp[:, j]` is the log-prob of the packed token at position `j + 1`, scored by the logit at `j`. The `k`-th valid response token of a row (counting from 0, pads skipped) sits at packed position `prompt_len + k`, so its value is `packed_logp[:, prompt_len + k - 1]`. `rank` is that `k` for every column. A pad column gets a clamped, in-range index and is then zeroed by the mask. Every torch call here (`cumsum`, `gather`, `clamp`, `ones_like`) exists at the torch floor 2.4.
2. Exports:
   1. `src/nnx/paradigms/__init__.py`: change `from .dpo import dpo_train_step_factory` to `from .dpo import dpo_train_step_factory, response_logprobs`; add `"response_logprobs",` to `__all__` right after `"dpo_train_step_factory",`; add this bullet to the module docstring, after the `dpo_train_step_factory` bullet:

      ```
        - :func:`response_logprobs` — summed or per-token log-probabilities
          of responses given their prompts, as the DPO step scores them.
      ```
   2. `src/nnx/__init__.py`: in the `from .paradigms import (...)` block (L207-L226) add `response_logprobs,` after `random_block_mask,`; in `__all__` add `"response_logprobs",` right after `"dpo_train_step_factory",`.
3. `scripts/docs/api_reference_catalog.txt` §14.6 (L1031-L1035): after `@api nnx.paradigms.dpo.dpo_train_step_factory` add a blank line and `@api nnx.paradigms.dpo.response_logprobs`. Then run `uv run python -m scripts.docs.build_api_reference`.
4. `docs/dpo.md`: append this section at the end of the file (after §7):

   ````
   ## 8. Scoring responses: `response_logprobs`

   `nnx.response_logprobs` returns the log-probability of each response given
   its prompt, exactly as the DPO step computes it. Use it to write your own
   preference or RL loss, or to inspect a trained policy:

   ```python
   import torch
   from nnx import response_logprobs

   prompt_ids, chosen_ids, rejected_ids = next(iter(preferences.train_loader))  # the dataset of §3
   with torch.no_grad():
       chosen = response_logprobs(policy.net, prompt_ids, chosen_ids, 1)  # (B,); 1 is the dataset's pad id
       token_logps, mask = response_logprobs(
           policy.net, prompt_ids, chosen_ids, 1, per_token=True  # (B, T_r) each
       )
   assert torch.allclose(token_logps.sum(dim=1), chosen, atol=1e-6)
   ```

   - Positions holding `pad_token_id` are not scored; pass `None` when nothing is padded.
   - `prompt_packing=True` (the default) is the DPO step's packed layout; `False` is the padded one.
   - With `per_token=True` the result is `(token_logps, mask)`, aligned with the columns of `response_ids`. `token_logps` is 0 where `mask` is `False`.
   - The net runs in its current mode and with gradients unless you wrap the call in `torch.no_grad()`. A float16 or bfloat16 forward is scored in float32.
   - Malformed ids (not 2-D `torch.long`, different row counts) raise `ValueError` before the forward.
   ````
5. `CHANGELOG.md`, `## [Unreleased]` → `### Added` (L65): add at the end of the list:

   ```
   - **`nnx.response_logprobs` scores responses given their prompts.** `response_logprobs(net, prompt_ids, response_ids, pad_token_id, *, prompt_packing=True, per_token=False)` returns the summed log-probabilities the DPO step uses, or with `per_token=True` the `(B, T_r)` per-token values and their mask. It validates its arguments before the forward. The private `nnx.paradigms.dpo._response_logprobs` is unchanged. DPO response log-probs are now computed in float32 when the net returns float16 or bfloat16 logits.
   ```
6. Append the four tests of the acceptance criteria to `tests/test_paradigms_dpo.py` (after FIX-164's tests). They use the module helpers `_make_tokenizer` and `_make_model` (L35-L75, pad id 1):

   ```python
   # ---------- the public response log-prob helper (FEAT-180) ----------

   # Row 0 has no padding; row 1 a padded prompt and a padded response; row 2 a pad inside its response.
   _LP_PROMPTS = torch.tensor([[5, 6, 7], [5, 1, 1], [8, 9, 10]])
   _LP_RESPONSES = torch.tensor([[11, 12, 13], [14, 1, 1], [15, 1, 16]])


   @pytest.mark.parametrize("prompt_packing", [True, False])
   @pytest.mark.parametrize("pad_token_id", [1, None])
   def test_response_logprobs_equals_the_private_helper(prompt_packing, pad_token_id, tmp_path):
       """FEAT-180: the public helper returns exactly what the DPO step computes."""
       from nnx.paradigms.dpo import _response_logprobs, response_logprobs

       set_seed(0)
       net = _make_model(_make_tokenizer(tmp_path)).net.eval()
       prompts = _LP_PROMPTS if pad_token_id is not None or not prompt_packing else _LP_PROMPTS[:1]
       responses = _LP_RESPONSES[: prompts.shape[0]]
       with torch.no_grad():
           public = response_logprobs(net, prompts, responses, pad_token_id, prompt_packing=prompt_packing)
           private = _response_logprobs(net, prompts, responses, pad_token_id=pad_token_id, prompt_packing=prompt_packing)
       assert public.shape == (prompts.shape[0],)
       assert torch.equal(public, private)


   @pytest.mark.parametrize("prompt_packing", [True, False])
   def test_per_token_response_logprobs_are_masked_and_sum_to_the_summed_ones(prompt_packing, tmp_path):
       """FEAT-180: per_token=True returns (B, T_r) log-probs aligned with the
       response columns, 0 on pads, whose row sums equal the summed output."""
       from nnx.paradigms.dpo import response_logprobs

       set_seed(0)
       net = _make_model(_make_tokenizer(tmp_path)).net.eval()
       with torch.no_grad():
           token_logps, mask = response_logprobs(
               net, _LP_PROMPTS, _LP_RESPONSES, 1, prompt_packing=prompt_packing, per_token=True
           )
           summed = response_logprobs(net, _LP_PROMPTS, _LP_RESPONSES, 1, prompt_packing=prompt_packing)
           # Row 0 is unpadded: score it by hand on [prompt | response].
           log_probs = torch.log_softmax(net(torch.cat([_LP_PROMPTS[:1], _LP_RESPONSES[:1]], dim=1)), dim=-1)
       by_hand = log_probs[0, 2:5].gather(-1, _LP_RESPONSES[0].unsqueeze(-1)).squeeze(-1)

       assert token_logps.shape == mask.shape == _LP_RESPONSES.shape
       assert torch.equal(mask, _LP_RESPONSES != 1)
       assert torch.all(token_logps[~mask] == 0)
       torch.testing.assert_close(token_logps.sum(dim=1), summed, rtol=0.0, atol=1e-6)
       torch.testing.assert_close(token_logps[0], by_hand, rtol=0.0, atol=1e-6)


   @pytest.mark.parametrize(
       ("kwargs", "error", "message"),
       [
           ({"net": torch.nn.Linear(2, 2).weight}, TypeError, r"needs a torch\.nn\.Module net"),
           (
               {"response_ids": torch.tensor([True, False])},
               ValueError,
               r"response_ids to be a 2-D torch\.long tensor of token ids, got a 1-D torch\.bool tensor of shape \(2,\)",
           ),
           (
               {"prompt_ids": torch.tensor([[5.0, 6.0], [5.0, 6.0]])},
               ValueError,
               r"prompt_ids to be a 2-D torch\.long tensor",
           ),
           ({"prompt_ids": torch.tensor([[5, 6]])}, ValueError, r"same number of rows, got 1 and 2"),
           ({"prompt_ids": torch.zeros(2, 0, dtype=torch.long)}, ValueError, r"at least one prompt column"),
           ({"pad_token_id": -1}, ValueError, r"pad_token_id"),
           ({"per_token": 1}, ValueError, r"per_token to be a bool"),
           ({"prompt_packing": "yes"}, ValueError, r"prompt_packing to be a bool"),
           ({"prompt_ids": torch.tensor([[5, 6], [1, 1]])}, ValueError, r"DPO prompt of batch row 1 has no valid tokens"),
       ],
       ids=[
           "net",
           "1d-response",
           "float-prompt",
           "rows",
           "no-prompt-column",
           "pad",
           "per-token",
           "packing",
           "empty-prompt",
       ],
   )
   def test_response_logprobs_refuses_malformed_arguments(kwargs, error, message, tmp_path):
       """FEAT-180: every argument is checked before the forward."""
       from nnx.paradigms.dpo import response_logprobs

       arguments = {
           "net": _make_model(_make_tokenizer(tmp_path)).net,
           "prompt_ids": torch.tensor([[5, 6], [5, 6]]),
           "response_ids": torch.tensor([[7, 8], [9, 1]]),
           "pad_token_id": 1,
           "prompt_packing": True,
           "per_token": False,
       }
       arguments.update(kwargs)
       with pytest.raises(error, match=message):
           response_logprobs(**arguments)


   def test_response_logprobs_is_exported():
       """FEAT-180: one function behind the three import paths."""
       import nnx
       import nnx.paradigms
       from nnx.paradigms.dpo import response_logprobs

       assert nnx.response_logprobs is nnx.paradigms.response_logprobs is response_logprobs
       assert "response_logprobs" in nnx.__all__ and "response_logprobs" in nnx.paradigms.__all__
   ```

**Worker setup.** Branch from `develop` after FIX-164 has merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need (the DPO tests need `tokenizers`).

## Acceptance criteria

- [ ] `test_response_logprobs_equals_the_private_helper` passes for the 4 combinations of `prompt_packing` and `pad_token_id`: the public result is `torch.equal` to `_response_logprobs`. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_response_logprobs_equals_the_private_helper -q`
- [ ] `test_per_token_response_logprobs_are_masked_and_sum_to_the_summed_ones` passes in both layouts: shape `(B, T_r)`, mask equals `response_ids != pad`, zeros on pads, row sums within `1e-6` of the summed output (including a row with a pad inside its response), and an unpadded row equal to hand-computed teacher forcing within `1e-6`. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_per_token_response_logprobs -q`
- [ ] `test_response_logprobs_refuses_malformed_arguments` passes for its 9 cases. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_response_logprobs_refuses_malformed_arguments -q`
- [ ] `test_response_logprobs_is_exported` passes: `nnx.response_logprobs is nnx.paradigms.response_logprobs is nnx.paradigms.dpo.response_logprobs`. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_response_logprobs_is_exported -q`
- [ ] The new tests fail on `develop` before the change (`ImportError: cannot import name 'response_logprobs'`). Check: `uv run pytest tests/test_paradigms_dpo.py -k "response_logprobs" -q`
- [ ] Every DPO test still passes, so the factory's results did not move. Check: `uv run pytest tests/test_paradigms_dpo.py tests/test_public_api_exports.py -q`
- [ ] `_response_logprobs` keeps its signature. Check: `grep -c "^def _response_logprobs(" src/nnx/paradigms/dpo.py` prints `1`
- [ ] The CHANGELOG has the `### Added` bullet. Check: ``grep -c "nnx.response_logprobs\` scores responses given their prompts" CHANGELOG.md`` prints `1`
- [ ] The catalog lists the function and `docs/api.md` is regenerated. Check: `grep -c "@api nnx.paradigms.dpo.response_logprobs" scripts/docs/api_reference_catalog.txt` prints `1` and `uv run python -m scripts.docs.build_api_reference --check` passes
- [ ] `docs/dpo.md` has §8. Check: ``grep -c "^## 8. Scoring responses: \`response_logprobs\`" docs/dpo.md`` prints `1`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The docs build passes. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Location | What it shows |
|---|---|
| [dpo.py L338-L359](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/paradigms/dpo.py#L338-L359) | `_response_logprobs`, the private core: no checks, sums only. |
| [dpo.py L289-L335](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/paradigms/dpo.py#L289-L335) | `_response_logprob`: `logits = net(full_ids)` at L320, log-softmax of the raw output. |
| [dpo.py L387-L409](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/paradigms/dpo.py#L387-L409) | `_packed_response_logprob`: `logits = net(packed_ids)` at L401. |
| [dpo.py L362-L384](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/paradigms/dpo.py#L362-L384) | `_pack_prompt_first`: the packed layout the per-token path maps back to columns. |
| [dpo.py L270-L286](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/paradigms/dpo.py#L270-L286) | `_require_prompt_tokens`, reused for the packed layout. |
| [_dtypes.py L11-L14](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_dtypes.py#L11-L14) | `full_precision`: float16 / bfloat16 to float32, anything else unchanged. `_step_helpers` re-exports it. |
| [nnx/__init__.py L207-L226](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/__init__.py#L207-L226) | The paradigms import block the new name joins. |
| [api_reference_catalog.txt L1031-L1035](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L1031-L1035) | §14.6 DPO, where the catalog entry goes. |
| [03_dpo_family.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/03_dpo_family.py) | Line 23 imports the private `_response_logprobs`; so do `04_simpo_orpo.py` and `05_kto.py`. |
| [nnx_mapping_posttraining_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md) | Q12, P-PREF-LOSS F1: the public signature, `per_token`, and the two tests. |
| [roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The roadmap study: P-PREF-LOSS gains "a public `response_logprobs`". |
| #888 | FIX-131: documents `_require_prompt_tokens`'s refusal. |
| #981 | FEAT-132: refactors the two empty-row checks; their signatures stay. |

## Scope

**In:** `response_logprobs`, `_response_token_logprobs`, `_described`, the float32 scoring in the two private scorers, the exports, the catalog entry, `docs/dpo.md` §8, the CHANGELOG bullet, the four tests.

**Out:**
- `dpo_objective` and its loss types (FEAT-181); `kto_objective` (FEAT-182).
- A reference log-prob cache, sequence packing across rows, or an attention mask for padded prompts.
- Renaming or removing `_response_logprobs`: it stays the DPO step's unchecked core.

## Dependencies

**Blocked by:** FIX-164.

**Blocks:** FEAT-181, FEAT-132 (#981) (it lands later and shares DPO's empty-row lookup).

**Related:** #888, #981.
