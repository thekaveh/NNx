"""FEAT-024: deferred decision jobs — batching, continuations, fail-fast,
async cancellation and the effect boundary."""

from __future__ import annotations

import asyncio
import pickle
import random
import time

import numpy as np
import pytest
import torch

from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams, TaskSpec
from nnx.abstention import AbstentionPolicy
from nnx.decisions import (
    Boolean,
    Capabilities,
    Choice,
    DecisionJob,
    FixedHeadProvider,
    Follow,
    InvalidJob,
    JobFailed,
    JobLimitExceeded,
    JobTimeout,
    Limits,
    Score,
    UnsupportedCapability,
    validate_response,
)

Job = DecisionJob


class TextProvider:
    """A deterministic text provider: Choice → mass on the option whose
    description shares a word with the text; Boolean → 0.9 when the prompt's
    last word is in the text. Batches questions when ``batching``."""

    def __init__(self, *, batching: bool = True, max_questions=None, fail_on=None, delay: float = 0.0):
        self.batching = batching
        self.max_questions = max_questions
        self.fail_on = set(fail_on or ())
        self.delay = delay
        self.calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        self.closed = False
        if not batching:
            self.decide_many = None  # type: ignore[assignment]

    def capabilities(self) -> Capabilities:
        return Capabilities(
            primitives=frozenset({"choice", "boolean"}), modalities=frozenset({"text"}), dynamic_labels=True
        )

    def close(self) -> None:  # a job must never call this
        self.closed = True

    def _answer(self, question, texts):
        if question.prompt in self.fail_on:
            raise RuntimeError(f"backend failure on {question.prompt!r}")
        results = []
        for text in texts:
            words = set(text.lower().split())
            if isinstance(question, Boolean):
                p = 0.9 if question.prompt.split()[-1].lower() in words else 0.2
                results.append(validate_response(question, p))
                continue
            weights = [1.0 + 4.0 * bool(words & set(o.description.lower().split())) for o in question.options]
            total = sum(weights)
            results.append(
                validate_response(question, {o.id: w / total for o, w in zip(question.options, weights, strict=True)})
            )
        return results

    def decide(self, question, texts):
        self.calls.append(((question.prompt,), tuple(texts)))
        if self.delay:
            time.sleep(self.delay)
        return self._answer(question, texts)

    def decide_many(self, questions, texts):
        self.calls.append((tuple(q.prompt for q in questions), tuple(texts)))
        if self.delay:
            time.sleep(self.delay)
        return [self._answer(q, texts) for q in questions]


TEXTS = ["the striker scored a goal", "rates rose at the bank"]
TOPIC = Choice("Topic?", (("t-sport", "goal match"), ("t-econ", "rates bank")))


def _questions(n: int) -> dict[str, Job]:
    return {f"q{i}": Job.ask(Boolean(f"Mentions word{i}"), id=f"q{i}") for i in range(n)}


# --- AC1: building is pure; run / arun are the effect boundaries ---------------------------------------------


def test_zero_calls_before_run_one_after():
    provider = TextProvider()
    mapped: list[int] = []
    rng_before = (random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state())
    job = Job.collect({"topic": Job.ask(TOPIC, id="topic"), "goal": Job.ask(Boolean("Mentions goal"), id="goal")})
    job = job.map(lambda answers: mapped.append(1) or answers)
    assert provider.calls == [] and mapped == []
    assert random.getstate() == rng_before[0] and np.array_equal(np.random.get_state()[1], rng_before[1])
    assert torch.equal(torch.get_rng_state(), rng_before[2])
    result = job.run(provider, state=TEXTS)
    assert len(provider.calls) == 1 and result.calls == 1 and mapped == [1]
    assert result.value["topic"][0].top == "t-sport" and result.value["goal"][0].p_true == pytest.approx(0.9)


def test_provider_usable_after_run():
    provider = TextProvider()
    Job.ask(TOPIC, id="topic").run(provider, state=TEXTS)
    with pytest.raises(JobFailed):
        Job.ask(Boolean("boom"), id="boom").run(TextProvider(fail_on={"boom"}), state=TEXTS)
    assert not provider.closed
    assert provider.decide(TOPIC, TEXTS)[1].top == "t-econ"  # still usable directly


# --- AC2: batching ---------------------------------------------------------------------------------------


def test_three_calls_at_cap_two():
    provider = TextProvider()
    result = Job.collect(_questions(5)).run(provider, state=TEXTS, limits=Limits(max_questions=2))
    assert result.calls == 3 == len(provider.calls)  # ceil(5 / 2)
    assert [prompts for prompts, _ in provider.calls] == [
        ("Mentions word0", "Mentions word1"),
        ("Mentions word2", "Mentions word3"),
        ("Mentions word4",),
    ]
    assert list(result.outcomes) == [f"q{i}" for i in range(5)]


def test_five_calls_at_cap_one():
    provider = TextProvider(batching=False)  # answers one question per call
    result = Job.collect(_questions(5)).run(provider, state=TEXTS)
    assert result.calls == 5 and [prompts for prompts, _ in provider.calls] == [
        (f"Mentions word{i}",) for i in range(5)
    ]
    assert Job.collect(_questions(5)).run(TextProvider(max_questions=4), state=TEXTS).calls == 2  # the provider's cap


def test_collect_key_order():
    jobs = {"zeta": Job.ask(TOPIC, id="a"), "alpha": Job.ask(Boolean("Mentions goal"), id="b")}
    result = Job.collect(jobs).run(TextProvider(), state=TEXTS)
    assert list(result.value) == ["zeta", "alpha"] and list(result.outcomes) == ["a", "b"]
    assert Job.collect(jobs).question_ids() == ("a", "b")


def test_duplicate_ids_rejected():
    provider = TextProvider()
    twice = Job.collect({"x": Job.ask(TOPIC, id="same"), "y": Job.ask(Boolean("Mentions goal"), id="same")})
    with pytest.raises(InvalidJob, match="duplicate question id 'same'"):
        twice.run(provider, state=TEXTS)
    with pytest.raises(InvalidJob, match="cannot be served"):  # an unsupported shape (Score)
        Job.ask(Score("Severity?", (("lo", "low"), ("hi", "high"))), id="s").run(provider, state=TEXTS)
    with pytest.raises(InvalidJob, match="cannot be enforced"):  # no count_tokens
        Job.ask(TOPIC, id="t").run(provider, state=TEXTS, limits=Limits(max_tokens=100))
    assert provider.calls == []


def test_a_token_cap_splits_calls_when_the_provider_counts_tokens():
    class Counting(TextProvider):
        def count_tokens(self, questions, texts):
            return 10 * len(questions)

    provider = Counting()
    result = Job.collect(_questions(5)).run(provider, state=TEXTS, limits=Limits(max_tokens=25))
    assert result.calls == 3 and [len(p) for p, _ in provider.calls] == [2, 2, 1]
    with pytest.raises(InvalidJob, match="alone exceeds max_tokens=5"):
        Job.collect(_questions(2)).run(Counting(), state=TEXTS, limits=Limits(max_tokens=5))


class _PerQuestionTokens(TextProvider):
    """Counts 50 tokens for a question that mentions "huge", 1 for any other."""

    def count_tokens(self, questions, texts):
        return sum(50 if q.prompt == "Mentions huge" else 1 for q in questions)


def test_a_question_cap_and_a_token_cap_together_send_every_question_once_in_full_calls():
    job = Job.collect(_questions(5))
    # (max_tokens, max_questions, question numbers per call): the question cap decides, then the token cap.
    for tokens, cap, sizes in ((100, 2, [(0, 1), (2, 3), (4,)]), (2, 4, [(0, 1), (2, 3), (4,)])):
        for runner in ("run", "arun"):
            provider = _PerQuestionTokens()
            limits = Limits(max_tokens=tokens, max_questions=cap)
            result = (
                job.run(provider, state=TEXTS, limits=limits)
                if runner == "run"
                else asyncio.run(job.arun(provider, state=TEXTS, limits=limits))
            )
            assert [prompts for prompts, _ in provider.calls] == [
                tuple(f"Mentions word{i}" for i in call) for call in sizes
            ]
            assert result.calls == 3 and list(result.value) == [f"q{i}" for i in range(5)]


def test_a_later_question_that_alone_exceeds_the_token_cap_is_refused_before_any_call():
    job = Job.collect(
        {"small": Job.ask(TOPIC, id="small"), "huge": Job.ask(Boolean("Mentions huge"), id="huge")},
    )
    provider = _PerQuestionTokens()
    with pytest.raises(InvalidJob, match="question 'huge' alone exceeds max_tokens=10"):
        job.run(provider, state=TEXTS, limits=Limits(max_tokens=10))
    with pytest.raises(InvalidJob, match="question 'huge' alone exceeds max_tokens=10"):
        asyncio.run(job.arun(provider, state=TEXTS, limits=Limits(max_tokens=10)))
    assert provider.calls == []


# --- AC3: dependent continuations ------------------------------------------------------------------------


def test_continuation_carries_answer_state():
    provider = TextProvider()
    ran: list[str] = []

    def route(results):
        ran.append(results[0].top)
        sport = [text for text, result in zip(TEXTS, results, strict=True) if result.top == "t-sport"]
        return Follow(Job.ask(Boolean("Mentions striker"), id="striker"), state=sport)

    job = Job.collect(
        {"topic": Job.ask(TOPIC, id="topic").then(route), "rates": Job.ask(Boolean("Mentions rates"), id="rates")}
    )
    result = job.run(provider, state=TEXTS)
    assert ran == ["t-sport"]  # once, after its prerequisite succeeded
    assert [texts for _, texts in provider.calls] == [tuple(TEXTS), ("the striker scored a goal",)]
    assert provider.calls[0][0] == ("Topic?", "Mentions rates")  # the sibling batched with the prerequisite
    assert [r.p_true for r in result.value["topic"]] == pytest.approx([0.9])
    assert [r.p_true for r in result.value["rates"]] == pytest.approx([0.2, 0.9])  # untouched by the continuation


def test_depth_limit():
    def deeper(level):
        def step(_results):
            return Follow(
                Job.ask(Boolean(f"Mentions level{level}"), id=f"l{level}").then(deeper(level + 1)), state=TEXTS
            )

        return step

    provider = TextProvider()
    with pytest.raises(JobLimitExceeded, match="max_depth=3") as caught:
        Job.ask(TOPIC, id="root").then(deeper(1)).run(provider, state=TEXTS, limits=Limits(max_depth=3))
    assert set(caught.value.completed) == {"root", "l1", "l2", "l3"} and len(provider.calls) == 4
    with pytest.raises(JobLimitExceeded, match="max_requests=2"):
        Job.ask(TOPIC, id="root").then(deeper(1)).run(TextProvider(), state=TEXTS, limits=Limits(max_requests=2))


# --- AC4: fail-fast ---------------------------------------------------------------------------------------


def test_mid_batch_failure_typed_error():
    provider = TextProvider(fail_on={"Mentions word2"})
    with pytest.raises(JobFailed) as caught:
        Job.collect(_questions(5)).run(provider, state=TEXTS, limits=Limits(max_questions=2))
    error = caught.value
    assert set(error.completed) == {"q0", "q1"} and error.failed == ("q2", "q3") and error.skipped == ("q4",)
    assert isinstance(error.__cause__, RuntimeError) and len(provider.calls) == 2  # nothing scheduled after it
    assert all(outcome.kind == "answered" for outcome in error.completed.values())


def test_continuation_skipped_after_failure():
    continued: list[int] = []
    provider = TextProvider(fail_on={"Mentions boom"})
    job = Job.collect(
        {
            "safe": Job.ask(TOPIC, id="safe").then(
                lambda r: continued.append(1) or Follow(Job.ask(TOPIC, id="next"), TEXTS)
            ),
            "boom": Job.ask(Boolean("Mentions boom"), id="boom"),
        }
    )
    with pytest.raises(JobFailed) as caught:
        job.run(provider, state=TEXTS, limits=Limits(max_questions=1))
    assert continued == [] and caught.value.failed == ("boom",) and "safe" in caught.value.completed
    assert [p for p, _ in provider.calls] == [("Topic?",), ("Mentions boom",)]  # "safe" was not re-run


# --- AC5: async, cancellation, outcome kinds, fixed-head semantics ----------------------------------------


class SlowAsyncProvider(TextProvider):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.started = asyncio.Event()
        self.active = 0
        self.peak = 0

    async def adecide_many(self, questions, texts):
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.started.set()
        try:
            await asyncio.sleep(0.05)
            return self.decide_many(questions, texts)
        finally:
            self.active -= 1


def test_async_runs_match_sync_runs_and_bound_concurrency():
    job = Job.collect(_questions(6))
    sync = job.run(TextProvider(), state=TEXTS, limits=Limits(max_questions=2))
    provider = SlowAsyncProvider()
    result = asyncio.run(job.arun(provider, state=TEXTS, limits=Limits(max_questions=2, max_concurrency=2)))
    assert result.value.keys() == sync.value.keys() and result.calls == 3
    assert [r.p_true for r in result.value["q0"]] == [r.p_true for r in sync.value["q0"]]
    assert provider.peak == 2


def test_async_outcomes_keep_scheduling_order_and_sync_providers_run_one_call_at_a_time():
    import threading

    class Uneven(TextProvider):
        async def adecide_many(self, questions, texts):
            await asyncio.sleep(0.05 if questions[0].prompt == "Mentions word0" else 0.0)  # q0 finishes last
            return self.decide_many(questions, texts)

    result = asyncio.run(
        Job.collect(_questions(3)).arun(Uneven(), state=TEXTS, limits=Limits(max_questions=1, max_concurrency=3))
    )
    assert list(result.outcomes) == ["q0", "q1", "q2"] and list(result.value) == ["q0", "q1", "q2"]

    class Guarded(TextProvider):  # synchronous only, and not thread-safe
        def __init__(self):
            super().__init__(batching=False)
            self.lock = threading.Lock()
            self.overlaps = 0

        def decide(self, question, texts):
            if not self.lock.acquire(blocking=False):
                self.overlaps += 1
                raise AssertionError("two worker threads called the provider at once")
            try:
                time.sleep(0.02)
                return super().decide(question, texts)
            finally:
                self.lock.release()

    guarded = Guarded()
    result = asyncio.run(Job.collect(_questions(4)).arun(guarded, state=TEXTS, limits=Limits(max_concurrency=4)))
    assert result.calls == 4 and guarded.overlaps == 0 and list(result.outcomes) == [f"q{i}" for i in range(4)]


def test_async_cancellation():
    async def scenario():
        provider = SlowAsyncProvider()
        cancel = asyncio.Event()
        run = asyncio.ensure_future(
            Job.collect(_questions(4)).arun(provider, state=TEXTS, limits=Limits(max_questions=1), cancel=cancel)
        )
        await provider.started.wait()
        cancel.set()
        result = await run
        assert result.status == "cancelled" and result.value is None
        kinds = {qid: (o.kind, o.sent) for qid, o in result.outcomes.items()}
        assert kinds["q0"] == ("cancelled", True)  # sent, and never presented as rolled back
        assert all(kinds[q] == ("cancelled", False) for q in ("q1", "q2", "q3"))
        # Task cancellation: job-owned tasks are cleaned up and the error propagates.
        before = len(asyncio.all_tasks())
        task = asyncio.ensure_future(
            Job.collect(_questions(3)).arun(provider, state=TEXTS, limits=Limits(max_questions=1))
        )
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        assert len(asyncio.all_tasks()) == before
        assert provider.decide(TOPIC, TEXTS)  # the borrowed provider stays usable

    asyncio.run(scenario())


def test_timeouts_are_explicit():
    with pytest.raises(JobTimeout):
        Job.collect(_questions(3)).run(
            TextProvider(batching=False, delay=0.05), state=TEXTS, limits=Limits(timeout=0.06)
        )

    async def slow():
        await Job.collect(_questions(2)).arun(SlowAsyncProvider(), state=TEXTS, limits=Limits(timeout=0.01))

    with pytest.raises(JobTimeout, match="not rolled back") as caught:
        asyncio.run(slow())
    kinds = {(o.kind, o.sent) for o in caught.value.outcomes.values()}
    assert ("cancelled", True) in kinds  # the call in flight when the timeout elapsed


def test_outcome_kinds():
    policy = AbstentionPolicy(
        "max_probability", 0.7, labels=("t-sport", "t-econ"), model_id="text-v1", tuning_split_id="v"
    )
    abstaining = Job.ask(TOPIC, id="topic", policy=policy, model_id="text-v1")
    result = abstaining.run(TextProvider(), state=["the striker scored a goal", "nothing relevant here"])
    outcome = result.outcomes["topic"]
    assert outcome.kind == "answered" and [row.kind for row in outcome.rows] == ["answered", "abstained"]
    assert outcome.abstained and result.value[1].outcome.status == "abstained"
    with pytest.raises(JobFailed) as caught:
        Job.ask(Boolean("boom"), id="b").run(TextProvider(fail_on={"boom"}), state=TEXTS)
    assert caught.value.failed == ("b",)
    assert caught.value.outcomes["b"].kind == "failed" and caught.value.completed == {}


def _species_head() -> NNModel:
    model = NNModel(
        net_params=NNParams(input_dim=2, output_dim=3, hidden_dims=[], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
            task=TaskSpec.categorical(3, labels=("cat", "dog", "fox")),
        ),
    )
    with torch.no_grad():
        model.net.layers[0].weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 1.0], [-1.0, 1.0]]))
        model.net.layers[0].bias.zero_()
    return model


def test_fixed_head_capability_check():
    provider = FixedHeadProvider(_species_head(), option_map={"sp-cat": "cat", "sp-dog": "dog", "sp-fox": "fox"})
    photos = torch.tensor([[1.5, 0.0], [0.5, 2.0]])
    species = Choice("Which animal?", (("sp-fox", "A fox"), ("sp-cat", "A cat"), ("sp-dog", "A dog")))
    cow = Choice("Which animal?", (("sp-cat", "A cat"), ("sp-dog", "A dog"), ("sp-cow", "A cow")))
    with pytest.raises(InvalidJob, match="cannot be served"):
        Job.collect({"ok": Job.ask(species, id="ok"), "cow": Job.ask(cow, id="cow")}).run(provider, state=photos)
    assert provider.model_calls == 0  # refused before any call
    result = Job.ask(species, id="species").run(provider, state=photos)
    assert [r.top for r in result.value] == ["sp-cat", "sp-dog"] and provider.model_calls == 1  # its label mapping

    def broken(*args, **kwargs):
        raise RuntimeError("head failure")

    provider.model.predict_proba = broken  # type: ignore[method-assign]
    with pytest.raises(JobFailed):
        Job.ask(species, id="again").run(provider, state=photos)
    assert provider.model_calls == 2  # one attempt: the job never retries


# --- AC6: laws and serialisation ----------------------------------------------------------------------------


def test_map_laws():
    job = Job.collect({"topic": Job.ask(TOPIC, id="topic"), "goal": Job.ask(Boolean("Mentions goal"), id="goal")})

    def f(answers):
        return {key: [type(r).__name__ for r in value] for key, value in answers.items()}

    def g(names):
        return sorted(names)

    plain = job.run(TextProvider(), state=TEXTS).value
    assert job.map(lambda x: x).run(TextProvider(), state=TEXTS).value == plain  # identity
    assert (
        job.map(f).map(g).run(TextProvider(), state=TEXTS).value
        == job.map(lambda x: g(f(x))).run(TextProvider(), state=TEXTS).value
    )  # composition


def test_serialisation_rejected():
    pure = Job.collect({"topic": Job.ask(TOPIC, id="topic"), "goal": Job.ask(Boolean("Mentions goal"), id="goal")})
    restored = pickle.loads(pickle.dumps(pure))
    assert restored.state() == pure.state() and restored.question_ids() == ("topic", "goal")
    for runtime in (pure.map(len), pure.then(lambda value: Follow(pure, TEXTS))):
        with pytest.raises(TypeError, match="cannot be serialised"):
            pickle.dumps(runtime)
    with pytest.raises(AttributeError, match="immutable"):
        pure._node = None  # type: ignore[misc]


def test_an_unpickled_job_keeps_its_abstention_policy():
    policy = AbstentionPolicy(
        "max_probability", 0.7, labels=("t-sport", "t-econ"), model_id="text-v1", tuning_split_id="v"
    )
    job = Job.collect({"topic": Job.ask(TOPIC, id="topic", policy=policy, model_id="text-v1")})
    restored = pickle.loads(pickle.dumps(job))
    assert restored.state() == job.state()
    texts = ["the striker scored a goal", "nothing relevant here"]
    for each in (job, restored):
        result = each.run(TextProvider(), state=texts)
        assert [row.kind for row in result.outcomes["topic"].rows] == ["answered", "abstained"]
        assert result.value["topic"][1].outcome.status == "abstained"


def test_logits_chain_is_untouched():
    from nnx.generation import LogitsChain

    assert not hasattr(LogitsChain, "ask") and not hasattr(LogitsChain.builder(), "then")


# --- review hardening -------------------------------------------------------------------------------------------


def test_a_synchronous_provider_gets_no_call_after_a_failure_and_unsent_requests_say_so():
    provider = TextProvider(batching=False, delay=0.02, fail_on={"Mentions word0"})
    with pytest.raises(JobFailed) as caught:
        asyncio.run(Job.collect(_questions(4)).arun(provider, state=TEXTS, limits=Limits(max_concurrency=4)))
    assert [prompts for prompts, _ in provider.calls] == [("Mentions word0",)]  # nothing after the failure
    outcomes = caught.value.outcomes
    assert outcomes["q0"].kind == "failed" and outcomes["q0"].sent
    assert all((outcomes[q].kind, outcomes[q].sent) == ("skipped", False) for q in ("q1", "q2", "q3"))

    async def cancelled_mid_call():
        cancel = asyncio.Event()
        slow = TextProvider(batching=False, delay=0.1)
        run = asyncio.ensure_future(
            Job.collect(_questions(3)).arun(slow, state=TEXTS, limits=Limits(max_concurrency=3), cancel=cancel)
        )
        await asyncio.sleep(0.03)
        cancel.set()
        return await run, slow

    result, slow = asyncio.run(cancelled_mid_call())
    assert result.calls == 1 == len(slow.calls)
    assert [(o.kind, o.sent) for o in result.outcomes.values()] == [
        ("cancelled", True),
        ("cancelled", False),
        ("cancelled", False),
    ]


def test_cancelling_the_task_while_a_thread_runs_is_delivered_after_the_thread():
    async def scenario():
        provider = TextProvider(batching=False, delay=0.3)
        provider.finished = 0

        original = provider.decide

        def decide(question, texts):
            try:
                return original(question, texts)
            finally:
                provider.finished += 1

        provider.decide = decide
        cancel = asyncio.Event()
        task = asyncio.ensure_future(Job.ask(TOPIC, id="t").arun(provider, state=TEXTS, cancel=cancel))
        await asyncio.sleep(0.02)
        cancel.set()
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert provider.finished == 1  # the borrowed provider is no longer in use
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(Job.ask(TOPIC, id="t").arun(provider, state=TEXTS), timeout=0.05)
        assert provider.finished == 2

    asyncio.run(scenario())


def test_task_cancellation_cleans_up_the_cancel_event_waiter():
    async def scenario():
        before = len(asyncio.all_tasks())
        task = asyncio.ensure_future(
            Job.collect(_questions(2)).arun(
                SlowAsyncProvider(), state=TEXTS, limits=Limits(max_questions=1), cancel=asyncio.Event()
            )
        )
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        assert len(asyncio.all_tasks()) == before

    asyncio.run(scenario())


def test_a_success_finishing_with_a_failure_is_kept():
    class Together(TextProvider):
        """Both calls are in flight before either answers: on a loaded
        runner a fixed sleep let q0 fail before q1 was dispatched."""

        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            self.in_flight = 0
            self.both: asyncio.Event | None = None

        async def adecide_many(self, questions, texts):
            if self.both is None:
                self.both = asyncio.Event()
            self.in_flight += 1
            if self.in_flight == 2:
                self.both.set()
            await asyncio.wait_for(self.both.wait(), timeout=30)
            return self.decide_many(questions, texts)

    provider = Together(fail_on={"Mentions word0"})
    with pytest.raises(JobFailed) as caught:
        asyncio.run(
            Job.collect(_questions(2)).arun(provider, state=TEXTS, limits=Limits(max_questions=1, max_concurrency=2))
        )
    assert caught.value.failed == ("q0",) and set(caught.value.completed) == {"q1"}


def test_a_limit_lets_calls_in_flight_finish_and_reports_every_outcome():
    provider = SlowAsyncProvider()
    with pytest.raises(JobLimitExceeded, match="max_requests=3") as caught:
        asyncio.run(
            Job.collect(_questions(4)).arun(
                provider, state=TEXTS, limits=Limits(max_questions=1, max_concurrency=2, max_requests=3)
            )
        )
    kinds = {q: (o.kind, o.sent) for q, o in caught.value.outcomes.items()}
    assert kinds == {
        "q0": ("answered", True),
        "q1": ("answered", True),
        "q2": ("answered", True),
        "q3": ("skipped", False),
    }
    assert len(provider.calls) == 3


def test_a_limit_between_calls_of_run_reports_the_questions_never_sent_as_skipped(monkeypatch):
    from types import SimpleNamespace

    from nnx.decisions import jobs

    clock = [0.0]
    monkeypatch.setattr(jobs, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    class Slow(TextProvider):  # its first call outlasts the timeout, by the run's own clock
        def decide_many(self, questions, texts):
            clock[0] += 10.0
            return super().decide_many(questions, texts)

    for error, provider, limits in (
        (JobLimitExceeded, TextProvider(), Limits(max_questions=1, max_requests=1)),
        (JobTimeout, Slow(), Limits(max_questions=1, timeout=5.0)),
    ):
        with pytest.raises(error) as caught:
            Job.collect(_questions(3)).run(provider, state=TEXTS, limits=limits)
        assert {q: (o.kind, o.sent) for q, o in caught.value.outcomes.items()} == {
            "q0": ("answered", True),
            "q1": ("skipped", False),
            "q2": ("skipped", False),
        }
        assert set(caught.value.completed) == {"q0"} and len(provider.calls) == 1


def test_an_abstention_policy_that_does_not_fit_its_question_is_refused_at_ask():
    policy = AbstentionPolicy(
        "max_probability", 0.7, labels=("t-sport", "t-econ"), model_id="text-v1", tuning_split_id="v"
    )
    with pytest.raises(InvalidJob, match="model_id"):
        Job.ask(TOPIC, id="t", policy=policy, model_id="other-model")
    reordered = Choice("Topic?", (("t-econ", "rates bank"), ("t-sport", "goal match")))
    with pytest.raises(InvalidJob, match="labels"):
        Job.ask(reordered, id="t", policy=policy, model_id="text-v1")


def test_continuations_returning_the_same_state_object_batch_together():
    shared = ["the keeper saved it", "rates and the bank"]
    provider = TextProvider()
    job = Job.collect(
        {
            "a": Job.ask(Boolean("Mentions goal"), id="a").then(
                lambda _: Follow(Job.ask(Boolean("Mentions keeper"), id="a2"), state=shared)
            ),
            "b": Job.ask(Boolean("Mentions bank"), id="b").then(
                lambda _: Follow(Job.ask(Boolean("Mentions rates"), id="b2"), state=shared)
            ),
        }
    )
    result = job.run(provider, state=TEXTS)
    assert result.calls == 2 and provider.calls[1] == (("Mentions keeper", "Mentions rates"), tuple(shared))


def test_an_answer_count_mismatch_is_a_typed_failure_with_skips():
    class Short(TextProvider):
        def decide_many(self, questions, texts):
            return super().decide_many(questions, texts)[:1]

    with pytest.raises(JobFailed) as caught:
        Job.collect(_questions(4)).run(Short(), state=TEXTS, limits=Limits(max_questions=2))
    error = caught.value
    assert error.failed == ("q0", "q1") and error.skipped == ("q2", "q3")
    assert error.outcomes["q0"].kind == "failed" and error.outcomes["q2"].kind == "skipped"
    assert type(error.__cause__).__name__ == "InvalidDecisionResponse"


def test_job_errors_pickle_with_their_outcomes_and_concurrency_is_required():
    with pytest.raises(JobFailed) as caught:
        Job.collect(_questions(3)).run(
            TextProvider(fail_on={"Mentions word1"}), state=TEXTS, limits=Limits(max_questions=1)
        )
    restored = pickle.loads(pickle.dumps(caught.value))
    assert type(restored) is JobFailed and str(restored) == str(caught.value)
    assert restored.failed == ("q1",) and restored.skipped == ("q2",) and set(restored.completed) == {"q0"}
    with pytest.raises(InvalidJob, match="max_concurrency"):
        Limits(max_concurrency=None)  # type: ignore[arg-type]


def test_answers_are_checked_against_their_questions():
    happy = Choice("Mood?", (("happy", "glad"), ("sad", "down"), ("meh", "flat")))

    class Reversed(TextProvider):
        def decide_many(self, questions, texts):
            return list(reversed(super().decide_many(questions, texts)))

    class ShortRows(TextProvider):
        def decide_many(self, questions, texts):
            return [rows[:1] for rows in super().decide_many(questions, texts)]

    class Flat(TextProvider):
        def decide_many(self, questions, texts):
            return [rows[0] for rows in super().decide_many(questions, texts)]

    job = Job.collect({"a": Job.ask(TOPIC, id="a"), "b": Job.ask(happy, id="b")})
    for provider, match in (
        (Reversed(), "do not answer it"),
        (ShortRows(), "1 results for 2 input rows"),
        (Flat(), "sequence of results"),
    ):
        with pytest.raises(JobFailed) as caught:
            job.run(provider, state=TEXTS)
        assert type(caught.value.__cause__).__name__ == "InvalidDecisionResponse" and match in str(
            caught.value.__cause__
        )
        assert caught.value.failed == ("a", "b")
        with pytest.raises(JobFailed):
            asyncio.run(job.arun(provider, state=TEXTS))


def test_a_provider_raised_cancellation_is_a_failure_not_a_cancelled_job():
    class Interrupted(TextProvider):
        async def adecide_many(self, questions, texts):
            raise asyncio.CancelledError()

    with pytest.raises(JobFailed) as caught:
        asyncio.run(Job.ask(TOPIC, id="t").arun(Interrupted(), state=TEXTS))
    assert type(caught.value.__cause__).__name__ == "ProviderFailure"


def test_a_mid_round_limit_reports_ready_questions_as_skipped():
    def follow(qid, then=None):
        def step(_):
            job = Job.ask(Boolean(f"Mentions {qid}"), id=qid)
            return Follow(job.then(then) if then else job, state=TEXTS)

        return step

    job = Job.collect(
        {
            "p": Job.ask(TOPIC, id="a").then(follow("c")).then(follow("e")),
            "q": Job.ask(Boolean("Mentions goal"), id="b").then(follow("d", follow("x"))),
        }
    )
    with pytest.raises(JobLimitExceeded) as caught:
        job.run(TextProvider(), state=TEXTS, limits=Limits(max_depth=1))
    kinds = {qid: o.kind for qid, o in caught.value.outcomes.items()}
    assert kinds["e"] == "skipped" and {kinds[q] for q in ("a", "b", "c", "d")} == {"answered"}


def test_cancel_events_are_asyncio_events_and_a_set_is_never_missed():
    import threading

    with pytest.raises(InvalidJob, match="asyncio.Event"):
        asyncio.run(Job.ask(TOPIC, id="t").arun(TextProvider(), state=TEXTS, cancel=threading.Event()))  # type: ignore[arg-type]

    async def set_then_clear():
        cancel = asyncio.Event()
        ran = []
        job = Job.ask(TOPIC, id="t").then(lambda _: ran.append(1) or Follow(Job.ask(TOPIC, id="u"), TEXTS))
        task = asyncio.ensure_future(job.arun(SlowAsyncProvider(), state=TEXTS, cancel=cancel))
        await asyncio.sleep(0.01)
        cancel.set()
        await asyncio.sleep(0)
        cancel.clear()
        result = await task
        return result, ran

    result, ran = asyncio.run(set_then_clear())
    assert result.status == "cancelled" and ran == []  # the continuation never ran
    assert {q: (o.kind, o.sent) for q, o in result.outcomes.items()} == {"t": ("cancelled", True)}


def test_a_failing_provider_hook_is_a_typed_failure_that_keeps_answers():
    class FlakyCounter(TextProvider):
        def __init__(self):
            super().__init__()
            self.counts = 0

        def count_tokens(self, questions, texts):
            self.counts += 1
            if self.counts > 2:  # the second round's count fails
                raise ConnectionError("token endpoint down")
            return len(questions)

    def job():
        return Job.collect(
            {
                "x": Job.ask(TOPIC, id="a").then(lambda _: Follow(Job.ask(Boolean("Mentions goal"), id="c"), TEXTS)),
                "y": Job.ask(Boolean("Mentions bank"), id="b"),
            }
        )

    for runner in ("run", "arun"):
        provider = FlakyCounter()
        with pytest.raises(JobFailed) as caught:
            if runner == "run":
                job().run(provider, state=TEXTS, limits=Limits(max_tokens=50))
            else:
                asyncio.run(job().arun(provider, state=TEXTS, limits=Limits(max_tokens=50)))
        error = caught.value
        assert isinstance(error.__cause__, ConnectionError) and set(error.completed) == {"a", "b"}
        assert error.skipped == ("c",) and error.outcomes["c"].kind == "skipped"

    class BrokenCheck(TextProvider):
        def check(self, question, inputs):
            raise RuntimeError("capability service down")

    with pytest.raises(JobFailed, match="pre-call check failed"):
        Job.ask(TOPIC, id="t").run(BrokenCheck(), state=TEXTS)


def test_a_continuation_over_the_token_cap_reports_ready_questions_as_skipped():
    class Counting(TextProvider):
        def count_tokens(self, questions, texts):
            return sum(100 if q.prompt == "Mentions huge" else 1 for q in questions)

    job = Job.ask(TOPIC, id="a").then(
        lambda _: Follow(
            Job.collect({"c": Job.ask(Boolean("Mentions huge"), id="c"), "d": Job.ask(Boolean("Mentions d"), id="d")}),
            TEXTS,
        )
    )
    with pytest.raises(InvalidJob, match="alone exceeds max_tokens=5") as caught:
        job.run(Counting(), state=TEXTS, limits=Limits(max_tokens=5))
    kinds = {q: o.kind for q, o in caught.value.outcomes.items()}
    assert kinds == {"a": "answered", "c": "skipped", "d": "skipped"}


def test_a_cancel_event_bound_to_another_loop_is_an_error_not_a_cancellation():
    event = asyncio.Event()
    job = Job.ask(TOPIC, id="t")
    first = asyncio.run(job.arun(SlowAsyncProvider(), state=TEXTS, cancel=event))
    assert first.status == "completed"
    with pytest.raises(InvalidJob, match="cannot be awaited in this event loop"):
        asyncio.run(job.arun(SlowAsyncProvider(), state=TEXTS, cancel=event))


def test_pickled_job_errors_keep_their_cause():
    with pytest.raises(JobFailed) as caught:
        Job.ask(Boolean("boom"), id="b").run(TextProvider(fail_on={"boom"}), state=TEXTS)
    restored = pickle.loads(pickle.dumps(caught.value))
    assert isinstance(restored.__cause__, RuntimeError) and str(restored.__cause__) == str(caught.value.__cause__)


class _LockedError(RuntimeError):
    """A provider error that cannot be pickled (it holds a lock)."""

    def __init__(self, message):
        import threading

        super().__init__(message)
        self.lock = threading.Lock()


class _KeywordOnlyError(RuntimeError):
    """Pickles, but cannot be unpickled (like httpx.HTTPStatusError)."""

    def __init__(self, message, *, status):
        super().__init__(message)
        self.status = status


def test_job_errors_cross_a_process_boundary_whatever_the_provider_raised():
    from concurrent.futures import ProcessPoolExecutor

    from nnx.decisions import ProviderFailure

    for error, name in (
        (_LockedError("socket closed"), "_LockedError"),
        (_KeywordOnlyError("503", status=503), "_KeywordOnlyError"),
    ):

        class Raising(TextProvider):
            def decide_many(self, questions, texts, error=error):
                raise error

        with pytest.raises(JobFailed) as caught:
            Job.collect(_questions(2)).run(Raising(), state=TEXTS)
        restored = pickle.loads(pickle.dumps(caught.value))
        assert type(restored) is JobFailed and restored.failed == ("q0", "q1")
        assert isinstance(restored.__cause__, ProviderFailure) and name in str(restored.__cause__)
        assert all(isinstance(restored.outcomes[q].error, ProviderFailure) for q in ("q0", "q1"))
        assert caught.value.outcomes["q0"].error is error  # the live error is untouched
    with ProcessPoolExecutor(max_workers=1) as pool:
        with pytest.raises(JobFailed) as remote:
            pool.submit(_fail_in_a_worker).result(timeout=120)
    assert "_LockedError: socket closed" in str(remote.value.__cause__)


def _fail_in_a_worker():
    class Raising(TextProvider):
        def decide_many(self, questions, texts):
            raise _LockedError("socket closed")

    Job.collect(_questions(2)).run(Raising(), state=TEXTS)


def test_an_event_bound_to_another_loop_is_refused_before_any_call():
    event = asyncio.Event()

    async def bind():
        waiter = asyncio.ensure_future(event.wait())
        await asyncio.sleep(0)
        event.set()
        await waiter
        event.clear()

    asyncio.run(bind())
    for provider in (SlowAsyncProvider(), TextProvider()):
        with pytest.raises(InvalidJob, match="cannot be awaited in this event loop") as caught:
            asyncio.run(
                Job.collect(_questions(3)).arun(
                    provider, state=TEXTS, cancel=event, limits=Limits(max_concurrency=3, max_questions=1)
                )
            )
        assert provider.calls == [] and caught.value.outcomes == {}


def test_refusals_and_hook_failures_report_skipped_questions_one_way():
    class CheckFails(TextProvider):
        def __init__(self, bad):
            super().__init__()
            self.bad = bad

        def check(self, question, inputs):
            if question.prompt == self.bad:
                raise RuntimeError("capability service down")

    # Refused before any call: no outcomes, nothing skipped.
    with pytest.raises(JobFailed) as caught:
        Job.collect(_questions(4)).run(CheckFails("Mentions word1"), state=TEXTS)
    assert caught.value.outcomes == {} and caught.value.skipped == () and caught.value.failed == ()

    class Counting(TextProvider):
        def count_tokens(self, questions, texts):
            return 100 * len(questions)

    with pytest.raises(InvalidJob, match="alone exceeds") as refused:
        Job.collect(_questions(2)).run(Counting(), state=TEXTS, limits=Limits(max_tokens=5))
    assert refused.value.outcomes == {} and refused.value.completed == {}
    # After a call: a continuation whose question the check refuses is reported skipped.
    job = Job.collect(
        {
            "x": Job.ask(TOPIC, id="a").then(lambda _: Follow(Job.ask(Boolean("Mentions y"), id="y"), TEXTS)),
            "b": Job.ask(Boolean("Mentions bank"), id="b"),
        }
    )
    with pytest.raises(JobFailed) as mid:
        job.run(CheckFails("Mentions y"), state=TEXTS)
    assert mid.value.skipped == ("y",) and mid.value.outcomes["y"].kind == "skipped"
    assert set(mid.value.completed) == {"a", "b"}


def test_a_token_count_that_is_not_a_number_is_a_typed_failure():
    for bad in (None, "3", float("nan"), -1, True):

        class Bad(TextProvider):
            def count_tokens(self, questions, texts, bad=bad):
                return bad

        with pytest.raises(JobFailed, match="count_tokens") as caught:
            Job.collect(_questions(2)).run(Bad(), state=TEXTS, limits=Limits(max_tokens=5))
        assert type(caught.value.__cause__).__name__ == "InvalidDecisionResponse"


def test_a_token_count_too_large_for_a_float_exceeds_any_cap():
    class Huge(TextProvider):
        def count_tokens(self, questions, texts):
            return 10**400

    with pytest.raises(InvalidJob, match="alone exceeds max_tokens=5 \\(inf tokens\\)"):
        Job.collect(_questions(2)).run(Huge(), state=TEXTS, limits=Limits(max_tokens=5))


def test_a_slow_hook_overruns_the_timeout_by_at_most_one_call():
    class SlowCount(TextProvider):
        counts = 0

        def count_tokens(self, questions, texts):
            SlowCount.counts += 1
            time.sleep(0.3)
            return len(questions)

    for runner in ("run", "arun"):
        SlowCount.counts = 0
        job = Job.collect(_questions(6))
        with pytest.raises(JobTimeout):
            if runner == "run":
                job.run(SlowCount(), state=TEXTS, limits=Limits(max_tokens=100, timeout=0.4, max_questions=1))
            else:
                asyncio.run(
                    job.arun(SlowCount(), state=TEXTS, limits=Limits(max_tokens=100, timeout=0.4, max_questions=1))
                )
        assert SlowCount.counts <= 2  # never all six


def test_answers_must_be_of_the_question_kind_and_its_options_in_order():
    from nnx.decisions import BooleanResult, ChoiceResult

    def wrong(question):
        digest = question.digest()
        return (
            BooleanResult(digest, 0.4),
            ChoiceResult(digest, (("x", 0.5), ("y", 0.5))),
            ChoiceResult(digest, tuple(reversed(tuple((o, 0.5) for o in question.option_ids)))),
        )

    for index in range(3):

        class Wrong(TextProvider):
            def decide(self, question, texts, index=index):
                return [wrong(question)[index] for _ in texts]

        with pytest.raises(JobFailed) as caught:
            Job.ask(TOPIC, id="t").run(Wrong(batching=False), state=TEXTS)
        assert type(caught.value.__cause__).__name__ == "InvalidDecisionResponse"


def test_answers_to_another_question_with_the_same_options_are_refused():
    """Only the digest tells them apart: kind, options and row count all fit."""
    other = Choice("Main topic?", tuple((o.id, o.description) for o in TOPIC.options))
    job = Job.collect({"a": Job.ask(TOPIC, id="a"), "b": Job.ask(other, id="b")})

    class Swapped(TextProvider):
        def decide_many(self, questions, texts):
            return list(reversed(super().decide_many(questions, texts)))

    for runner in ("run", "arun"):
        with pytest.raises(JobFailed) as caught:
            if runner == "run":
                job.run(Swapped(), state=TEXTS)
            else:
                asyncio.run(job.arun(Swapped(), state=TEXTS))
        assert type(caught.value.__cause__).__name__ == "InvalidDecisionResponse"
        assert "do not answer it" in str(caught.value.__cause__) and caught.value.failed == ("a", "b")


def test_an_unpicklable_raw_answer_is_dropped_when_the_error_pickles():
    import dataclasses
    import threading

    class Raw(TextProvider):
        def decide_many(self, questions, texts):
            if any(q.prompt == "Mentions word1" for q in questions):
                raise RuntimeError("backend down")
            answers = super().decide_many(questions, texts)
            return [[dataclasses.replace(r, raw={"lock": threading.Lock()}) for r in rows] for rows in answers]

    with pytest.raises(JobFailed) as caught:
        Job.collect(_questions(2)).run(Raw(), state=TEXTS, limits=Limits(max_questions=1))
    restored = pickle.loads(pickle.dumps(caught.value))
    assert restored.outcomes["q0"].kind == "answered" and restored.outcomes["q0"].rows[0].result.raw is None
    assert caught.value.outcomes["q0"].rows[0].result.raw is not None  # the live error keeps it


def test_cancelling_at_the_first_await_leaves_no_task_behind():
    async def scenario():
        event = asyncio.Event()
        task = asyncio.ensure_future(Job.ask(TOPIC, id="t").arun(SlowAsyncProvider(), state=TEXTS, cancel=event))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]

    assert asyncio.run(scenario()) == []


def test_token_counts_never_cover_a_call_over_the_question_cap():
    class Recording(TextProvider):
        def __init__(self):
            super().__init__()
            self.sizes = []

        def count_tokens(self, questions, texts):
            self.sizes.append(len(questions))
            return len(questions)

    provider = Recording()
    Job.collect(_questions(4)).run(provider, state=TEXTS, limits=Limits(max_tokens=100, max_questions=2))
    assert max(provider.sizes) <= 2


def test_a_refused_continuation_question_reports_its_siblings_too():
    class Refuses(TextProvider):
        def check(self, question, inputs):
            if question.prompt == "Mentions d":
                raise UnsupportedCapability("no d")

    for keys in (("d", "c"), ("c", "d")):
        follow = Job.collect({k: Job.ask(Boolean(f"Mentions {k}"), id=k) for k in keys})
        job = Job.ask(TOPIC, id="a").then(lambda _, follow=follow: Follow(follow, TEXTS))
        with pytest.raises(InvalidJob) as caught:
            job.run(Refuses(), state=TEXTS)
        kinds = {q: o.kind for q, o in caught.value.outcomes.items()}
        assert kinds == {"a": "answered", "c": "skipped", "d": "skipped"}


def test_round_six_edges():
    class SlowCount(TextProvider):
        calls = []

        def count_tokens(self, questions, texts):
            SlowCount.calls.append(time.monotonic())
            time.sleep(0.3)
            return 10 * len(questions)

    SlowCount.calls = []
    with pytest.raises(JobTimeout):
        Job.collect(_questions(4)).run(SlowCount(), state=TEXTS, limits=Limits(max_tokens=15, timeout=0.4))
    assert len(SlowCount.calls) <= 2  # never a third call past the deadline

    class Refuses(TextProvider):
        def check(self, question, inputs):
            if question.prompt == "Mentions boom":
                raise RuntimeError("capability service down")

    job = Job.ask(TOPIC, id="a").then(
        lambda _: Follow(Job.collect({k: Job.ask(Boolean(f"Mentions {k}"), id=k) for k in ("b", "boom", "c")}), TEXTS)
    )
    with pytest.raises(JobFailed, match="checking question 'boom'") as caught:
        job.run(Refuses(), state=TEXTS)
    assert set(caught.value.skipped) == {"b", "boom", "c"}
    dup = Job.ask(TOPIC, id="a").then(
        lambda _: Follow(
            Job.collect(
                {
                    "b": Job.ask(Boolean("Mentions b"), id="b"),
                    "x": Job.ask(TOPIC, id="a"),
                    "c": Job.ask(Boolean("Mentions c"), id="c"),
                }
            ),
            TEXTS,
        )
    )
    with pytest.raises(InvalidJob, match="duplicate question id 'a'") as refused:
        dup.run(TextProvider(), state=TEXTS)
    assert {q: o.kind for q, o in refused.value.outcomes.items()} == {"a": "answered", "b": "skipped", "c": "skipped"}


def _gap_head() -> NNModel:
    """A float32 two-class head whose logits are ``[0, x]``: the input is the gap."""
    model = NNModel(
        net_params=NNParams(input_dim=1, output_dim=2, hidden_dims=[], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
            task=TaskSpec.categorical(2, labels=("a", "b")),
        ),
    )
    with torch.no_grad():
        model.net.layers[0].weight.copy_(torch.tensor([[0.0], [1.0]]))
        model.net.layers[0].bias.zero_()
    return model


@pytest.mark.parametrize("kind", ["max_probability", "margin"])
def test_a_job_decides_saturating_float32_logits_as_the_policy_applied_to_predict_proba(kind):
    """#514: tuned on float32 ``predict_proba``, where every gap above 16.6 is
    a top probability of exactly 1, a policy's float32 threshold accepted
    nothing a job scored from ``FixedHeadProvider``'s float64 rows. Both now
    score the same float64 probabilities of the same logits."""
    from nnx.abstention import select_threshold

    model = _gap_head()
    question = Choice("Which class?", (("a", "class a"), ("b", "class b")))
    rng = np.random.default_rng(0)
    column = lambda gaps: torch.tensor(gaps, dtype=torch.float32).unsqueeze(1)  # noqa: E731
    x_val = column(np.concatenate([rng.uniform(17, 30, 40), rng.uniform(4, 9, 10)]))  # 40 right, 10 wrong
    y_val = np.array([1] * 40 + [0] * 10)
    selection = select_threshold(
        model.predict_proba(x_val), y_val, kind=kind, risk_ceiling=0.0, split_id="v", model_id="m", test_split_id="test"
    )
    policy = selection.require()
    x_new = column(rng.uniform(17, 30, 20))
    expected = policy.apply(model.predict_proba(x_new), model_id="m").accepted
    assert expected.all()
    rows = (
        Job.ask(question, id="q", policy=policy, model_id="m")
        .run(FixedHeadProvider(model), state=x_new)
        .outcomes["q"]
        .rows
    )
    assert [row.kind == "answered" for row in rows] == expected.tolist()


# --- #557: inputs NNx cannot classify, and the run's limits --------------------------------------------------


class ImageProvider:
    """The protocol only (capabilities() + decide()), no check(): it reads its own image rows."""

    def __init__(self):
        self.calls = 0

    def capabilities(self) -> Capabilities:
        return Capabilities(primitives={"choice"}, modalities={"image"}, dynamic_labels=True)

    def decide(self, question, inputs):
        self.calls += 1
        return [validate_response(question, {"t-sport": 0.7, "t-econ": 0.3}) for _ in inputs]


class PairProvider(TextProvider):
    """Several text inputs per row (premises, hypotheses), no check(): one result per premise."""

    def __init__(self):
        super().__init__(batching=False)

    def decide(self, question, inputs):
        premises, hypotheses = inputs
        self.calls.append(((question.prompt,), tuple(premises)))
        return self._answer(question, [f"{p} {h}" for p, h in zip(premises, hypotheses, strict=True)])


IMAGES = [{"pixels": [1, 2]}, {"pixels": [3, 4]}]
PAIRS = (["the striker scored", "rates rose"], ["a goal", "at the bank"])


def _both(job, provider, **kwargs):
    """The run's result through ``run`` and through ``arun``."""
    return job.run(provider, **kwargs), asyncio.run(job.arun(provider, **kwargs))


def test_a_provider_without_check_answers_inputs_nnx_cannot_classify():
    """#557: without check(), the job refused any state but texts or a tensor, and a tuple of text lists,
    though collect() and decide_result serve them: a modality NNx cannot tell is the provider's to judge."""
    for result in _both(Job.ask(TOPIC, id="kind"), ImageProvider(), state=IMAGES):
        assert result.outcomes["kind"].kind == "answered" and len(result.value) == 2
    provider = PairProvider()
    for result in _both(Job.ask(TOPIC, id="nli"), provider, state=PAIRS):
        assert result.outcomes["nli"].kind == "answered" and [r.top for r in result.value] == ["t-sport", "t-econ"]
    assert provider.calls[0] == (("Topic?",), tuple(PAIRS[0]))
    # A continuation's state is checked the same way.
    follow = Job.ask(TOPIC, id="first").then(
        lambda _: Follow(Job.ask(TOPIC, id="next"), state=[dict(r) for r in IMAGES])
    )
    for result in _both(follow, ImageProvider(), state=IMAGES):
        assert [o.kind for o in result.outcomes.values()] == ["answered", "answered"] and result.calls == 2


def test_an_empty_batch_is_the_providers_to_judge_and_answered_with_no_results():
    """An empty list or tuple holds no row to tell its modality by, as in collect(): it was refused as text to a
    provider without check(), such as a continuation re-asking the rows that match and finding none. It has no
    rows, though, so it is answered with no results."""

    def matching(results):  # the rows answered "t-econ": none are
        return [row for row, result in zip(IMAGES, results, strict=True) if result.top == "t-econ"]

    recheck = Job.ask(TOPIC, id="first").then(lambda rs: Follow(Job.ask(TOPIC, id="recheck"), state=matching(rs)))
    for result in _both(recheck, ImageProvider(), state=IMAGES):
        assert [o.kind for o in result.outcomes.values()] == ["answered", "answered"] and list(result.value) == []

    class ImagePairs(ImageProvider):  # several image inputs per row: one result per row of the first
        def decide(self, question, inputs):
            return super().decide(question, inputs[0])

    for state, providers in (
        ([], (ImageProvider(), TextProvider())),
        ((), (ImageProvider(), TextProvider())),
        (([], []), (ImagePairs(), PairProvider())),
    ):
        for provider in providers:
            for result in _both(Job.ask(TOPIC, id="k"), provider, state=state):
                assert result.outcomes["k"].kind == "answered" and list(result.value) == []

    class Spurious(ImageProvider):  # answers a row the batch does not hold
        def decide(self, question, inputs):
            return [validate_response(question, {"t-sport": 0.7, "t-econ": 0.3})]

    for state in ([], ([], [])):
        with pytest.raises(JobFailed) as caught:
            Job.ask(TOPIC, id="k").run(Spurious(), state=state)
        assert "1 results for 0 input rows" in str(caught.value.__cause__)


def test_the_rows_of_several_text_inputs_are_the_first_parts_rows():
    class Short(PairProvider):
        def decide(self, question, inputs):
            return super().decide(question, inputs)[:1]

    with pytest.raises(JobFailed) as caught:
        Job.ask(TOPIC, id="nli").run(Short(), state=PAIRS)
    assert "1 results for 2 input rows" in str(caught.value.__cause__)


def test_a_provider_without_check_is_refused_a_modality_nnx_can_tell_it_does_not_read():
    for state in (TEXTS, (TEXTS, ["b", "c"]), torch.zeros(2, 3)):
        provider = ImageProvider()
        for runner in ("run", "arun"):
            job = Job.ask(TOPIC, id="kind")
            with pytest.raises(InvalidJob, match="cannot be served: this provider reads \\['image'\\] inputs"):
                if runner == "run":
                    job.run(provider, state=state)
                else:
                    asyncio.run(job.arun(provider, state=state))
        assert provider.calls == 0  # refused before any call
    provider = ImageProvider()
    job = Job.ask(TOPIC, id="first").then(lambda _: Follow(Job.ask(TOPIC, id="next"), state=TEXTS))
    with pytest.raises(InvalidJob, match="question 'next' cannot be served"):
        job.run(provider, state=IMAGES)
    assert provider.calls == 1  # the continuation's question was never sent
    # One text is no batch of rows (each character would be one): still refused, never the provider's to judge.
    text_provider = TextProvider()
    with pytest.raises(InvalidJob, match="a batch of inputs \\(a list of texts\\), not one str"):
        Job.ask(TOPIC, id="t").run(text_provider, state=TEXTS[0])
    assert text_provider.calls == []


def test_a_provider_without_check_is_refused_one_0d_tensor_or_array():
    """A 0-d tensor or array is a tensor NNx can tell, but, like one str, one value has no rows: refused before
    any call, alone or as a tuple's first part, even by a provider that reads tensors."""

    class TensorProvider(ImageProvider):
        def capabilities(self) -> Capabilities:
            return Capabilities(primitives={"choice"}, modalities={"tensor"}, dynamic_labels=True)

    scalars = (torch.tensor(1.0), np.array(1.0), (torch.tensor(1.0), ["a"]), (np.array(1.0), ["a"]))
    for state in scalars:
        name = type(state[0] if isinstance(state, tuple) else state).__name__
        for provider in (ImageProvider(), TensorProvider()):
            for runner in ("run", "arun"):
                job = Job.ask(TOPIC, id="k")
                with pytest.raises(InvalidJob, match=f"with a batch dimension\\), not a 0-d {name}$"):
                    if runner == "run":
                        job.run(provider, state=state)
                    else:
                        asyncio.run(job.arun(provider, state=state))
            assert provider.calls == 0  # refused before any call
    provider = TensorProvider()
    job = Job.ask(TOPIC, id="first").then(lambda _: Follow(Job.ask(TOPIC, id="next"), state=torch.tensor(1.0)))
    with pytest.raises(InvalidJob, match="question 'next' cannot be served: .* not a 0-d Tensor"):
        job.run(provider, state=torch.zeros(2))
    assert provider.calls == 1  # the continuation's question was never sent
    for result in _both(Job.ask(TOPIC, id="k"), TensorProvider(), state=torch.zeros(2)):  # a batch of two rows
        assert result.outcomes["k"].kind == "answered" and len(result.value) == 2

    class Checked(TensorProvider):  # a provider's own check() still judges any state itself
        def check(self, question, inputs):
            pass

        def decide(self, question, inputs):
            self.calls += 1
            return [validate_response(question, {"t-sport": 0.7, "t-econ": 0.3})]

    checked = Checked()
    assert Job.ask(TOPIC, id="k").run(checked, state=torch.tensor(1.0)).outcomes["k"].kind == "answered"
    assert checked.calls == 1


def test_a_timeout_too_large_for_a_float_is_refused_and_an_infinite_one_never_expires():
    from fractions import Fraction

    for timeout in (10**400, Fraction(10**400, 3)):
        with pytest.raises(InvalidJob, match="timeout must be a positive number of seconds or None, got one too large"):
            Limits(timeout=timeout)
    # Pinned (#557): float("inf") is accepted, as before, and means no deadline in run and arun.
    limits = Limits(timeout=float("inf"))
    for result in _both(Job.ask(TOPIC, id="t"), TextProvider(), state=TEXTS, limits=limits):
        assert result.outcomes["t"].kind == "answered"
    for result in _both(Job.ask(TOPIC, id="t"), TextProvider(), state=TEXTS, limits=Limits(timeout=10**3)):
        assert result.outcomes["t"].kind == "answered"


@pytest.mark.parametrize("limits", [{"max_requests": 1}, {}, 0, Limits])
def test_limits_that_are_not_a_limits_are_refused_before_any_call(limits):
    provider = TextProvider()
    job = Job.ask(TOPIC, id="t")
    with pytest.raises(InvalidJob, match="limits must be a Limits or None"):
        job.run(provider, state=TEXTS, limits=limits)
    with pytest.raises(InvalidJob, match="limits must be a Limits or None"):
        asyncio.run(job.arun(provider, state=TEXTS, limits=limits))
    assert provider.calls == []


def test_no_limits_are_the_default_limits():
    def deeper(level):
        return lambda _: Follow(Job.ask(TOPIC, id=f"l{level}").then(deeper(level + 1)), state=TEXTS)

    for result in _both(Job.ask(TOPIC, id="t"), TextProvider(), state=TEXTS, limits=None):
        assert result.outcomes["t"].kind == "answered"
    with pytest.raises(JobLimitExceeded, match=f"max_depth={Limits().max_depth}"):
        Job.ask(TOPIC, id="root").then(deeper(1)).run(TextProvider(), state=TEXTS, limits=None)


def test_a_tuple_of_texts_is_the_providers_to_judge():
    for result in _both(Job.ask(TOPIC, id="k"), ImageProvider(), state=tuple(TEXTS)):
        assert result.outcomes["k"].kind == "answered" and len(result.value) == 2


class _UnsizedTensorLike:
    """A tensor-like handle with ``detach`` and ``dtype`` (what the shared modality rule reads as a tensor) and
    no ``__len__``: a lazy or remote batch whose rows only its provider can count."""

    dtype = "float32"

    def detach(self):
        return self


class _SizedTensorLike(_UnsizedTensorLike):
    def __len__(self):
        return 3


class _OneRowProvider:
    """The protocol only (capabilities() + decide()), no check(): reads its own rows and answers one."""

    def __init__(self):
        self.calls = 0

    def capabilities(self) -> Capabilities:
        return Capabilities(primitives={"choice"}, modalities={"lazy"}, dynamic_labels=True)

    def decide(self, question, inputs):
        self.calls += 1
        return [validate_response(question, {"t-sport": 0.7, "t-econ": 0.3})]


def test_an_unsized_tensor_like_state_is_the_providers_to_judge():
    """FIX-188: a tensor-like state without a length has no rows NNx can count, so it is the provider's to
    judge, as before DEC-025, instead of a TypeError blamed on the provider's check."""
    from nnx.decisions import jobs
    from nnx.result import Ok, decide_result

    state = _UnsizedTensorLike()
    assert jobs._modality(state) is None and jobs.input_rows(state) is None
    assert jobs._modality((state, ["a hypothesis"])) is None
    assert jobs._modality(_SizedTensorLike()) == ("tensor", 3)  # DEC-025: a sized one is still checked as a tensor
    provider = _OneRowProvider()
    for result in _both(Job.ask(TOPIC, id="k"), provider, state=state):
        assert result.outcomes["k"].kind == "answered" and [r.top for r in result.value] == ["t-sport"]
    answered = decide_result(provider, TOPIC, state)
    assert isinstance(answered, Ok) and [r.top for r in answered.value] == ["t-sport"]
    assert provider.calls == 3
