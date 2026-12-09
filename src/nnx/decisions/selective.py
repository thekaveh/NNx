"""Apply an abstention policy to a typed decision (``nnx.abstention.decide``).

Lives in ``nnx.decisions`` so this package can import ``nnx.abstention`` at
module level; ``nnx.abstention.decide`` delegates here. Internal; the public
entry point is ``nnx.abstention.decide``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..abstention import AbstentionPolicy, Outcome, SelectiveDecision, _id, _labels, _scores
from .schema import ChoiceResult, ScoreResult


def decide(result: Any, policy: AbstentionPolicy, *, model_id: str) -> SelectiveDecision:
    """See :func:`nnx.abstention.decide`."""
    if not isinstance(result, (ChoiceResult, ScoreResult)):
        raise TypeError(
            f"decide() needs a ChoiceResult or ScoreResult (the answer to a Choice or Score), got {result!r}"
        )
    if not isinstance(policy, AbstentionPolicy):
        raise TypeError(
            f"decide() needs an AbstentionPolicy (a ThresholdSelection's is selection.require()), got {policy!r}"
        )
    distribution = tuple((option_id, float(p)) for option_id, p in result.distribution)
    labels = _labels([option_id for option_id, _ in distribution])
    # A provider's distribution is raw: declared as such, whatever the policy reads.
    policy._check(labels, _id(model_id, "model_id"), "probabilities", None)
    # nnx.decisions already validated the distribution (fsum within its own
    # tolerance); it is scored as is, never re-validated or renormalized.
    prediction, score = _scores(np.array([[p for _, p in distribution]], dtype=np.float64), policy.kind)
    accepted = bool(score[0] >= policy.threshold)
    index = int(prediction[0])
    return SelectiveDecision(
        result=result,
        outcome=Outcome(
            sample_id=None,
            status="accepted" if accepted else "abstained",
            prediction=labels[index],
            prediction_index=index,
            distribution=distribution,
            score=float(score[0]),
            reason=None if accepted else policy.reason,
        ),
        policy_id=policy.id,
        input_field="probabilities",
        calibrator_id=None,
    )
