import asyncio

import pytest

pytest.importorskip(
    "pipecat",
    reason="voice dependencies not installed (pip install -r voice/requirements-voice.txt)",
)

from voice.brain import BrainReply  # noqa: E402
from voice.config import VoiceSettings  # noqa: E402
from voice.pipeline import (  # noqa: E402
    MAX_TTS_CHUNK_CHARS,
    build_user_turn_params,
    build_voice_pipeline,
    extract_last_user_text,
    split_for_tts,
)


def test_split_for_tts_merges_short_sentences() -> None:
    text = "I can help with that. Please confirm the order number. Thanks."
    chunks = split_for_tts(text)
    assert chunks == ["I can help with that. Please confirm the order number. Thanks."]


def test_split_for_tts_splits_long_sentence() -> None:
    long_sentence = "word " * 80  # ~400 chars
    chunks = split_for_tts(long_sentence.strip() + ".")
    assert len(chunks) >= 2
    assert all(len(chunk) <= MAX_TTS_CHUNK_CHARS for chunk in chunks)
    assert " ".join(chunks).split() == (long_sentence.strip() + ".").split()


def test_split_for_tts_empty() -> None:
    assert split_for_tts("   ") == []


def test_extract_last_user_text_handles_string_and_blocks() -> None:
    from pipecat.processors.aggregators.llm_context import LLMContext

    ctx = LLMContext(
        [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second question"},
        ]
    )
    assert extract_last_user_text(ctx) == "second question"

    blocks_ctx = LLMContext(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "text", "text": "blocks"},
                ],
            }
        ]
    )
    assert extract_last_user_text(blocks_ctx) == "hello blocks"
    assert extract_last_user_text(object()) == ""


class _FakeBrain:
    def __init__(self, text="Hello from SupportOS.", status="complete", delay=0.0):
        self.text = text
        self.status = status
        self.delay = delay
        self.calls = []

    async def respond(self, ticket_id, message):
        self.calls.append((ticket_id, message))
        if self.delay:
            await asyncio.sleep(self.delay)
        return BrainReply(self.text, self.status)

    async def aclose(self):
        return None


def _down_frames_from_run(processor, frames):
    from pipecat.tests.utils import run_test

    async def run():
        down, _up = await run_test(
            processor,
            frames_to_send=frames,
            send_end_frame=True,
            ignore_start=True,
        )
        return down

    return asyncio.run(run())


def test_brain_processor_streams_text_frames_for_a_turn() -> None:
    from pipecat.frames.frames import (
        LLMContextFrame,
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
        LLMTextFrame,
    )
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.tests.utils import SleepFrame

    from voice.pipeline import SupportOSBrainProcessor

    brain = _FakeBrain("First sentence. Second sentence.")
    proc = SupportOSBrainProcessor(brain, "ticket-1")
    ctx = LLMContext([{"role": "user", "content": "hello"}])
    frames = _down_frames_from_run(
        proc, [LLMContextFrame(context=ctx), SleepFrame(sleep=0.15)]
    )

    assert brain.calls == [("ticket-1", "hello")]
    assert any(isinstance(f, LLMFullResponseStartFrame) for f in frames)
    text = " ".join(f.text for f in frames if isinstance(f, LLMTextFrame))
    assert text == "First sentence. Second sentence."
    assert any(isinstance(f, LLMFullResponseEndFrame) for f in frames)


def test_brain_processor_drops_stale_answer_after_interruption() -> None:
    from pipecat.frames.frames import (
        InterruptionFrame,
        LLMContextFrame,
        LLMFullResponseStartFrame,
        LLMTextFrame,
    )
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.tests.utils import SleepFrame

    from voice.pipeline import SupportOSBrainProcessor

    # Delay the brain answer so the interruption lands mid-call.
    brain = _FakeBrain("Stale answer should not be spoken.", delay=0.2)
    proc = SupportOSBrainProcessor(brain, "ticket-1")
    ctx = LLMContext([{"role": "user", "content": "hello"}])
    frames = _down_frames_from_run(
        proc,
        [
            LLMContextFrame(context=ctx),
            SleepFrame(sleep=0.05),  # let the brain call start before barging in
            InterruptionFrame(),
            SleepFrame(sleep=0.35),
        ],
    )

    assert any(isinstance(f, InterruptionFrame) for f in frames)
    assert not any(isinstance(f, LLMTextFrame) for f in frames)
    assert not any(isinstance(f, LLMFullResponseStartFrame) for f in frames)


def test_user_turn_params_only_start_turns_from_vad() -> None:
    from pipecat.turns.user_start import (
        TranscriptionUserTurnStartStrategy,
        VADUserTurnStartStrategy,
    )

    from voice.config import VoiceSettings

    params = build_user_turn_params(VoiceSettings(use_turn_detector=True))
    starts = params.user_turn_strategies.start

    assert any(isinstance(strategy, VADUserTurnStartStrategy) for strategy in starts)
    assert not any(
        isinstance(strategy, TranscriptionUserTurnStartStrategy) for strategy in starts
    )


def test_brain_processor_cancels_previous_turn_before_accepting_a_new_one() -> None:
    from pipecat.frames.frames import LLMContextFrame, LLMTextFrame
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.tests.utils import SleepFrame

    from voice.pipeline import SupportOSBrainProcessor

    class _CancelTrackingBrain:
        def __init__(self):
            self.cancelled = False
            self.observed_cancelled_at_second = None

        async def respond(self, ticket_id, message):
            if message == "first":
                try:
                    await asyncio.sleep(1.0)
                except asyncio.CancelledError:
                    self.cancelled = True
                    raise
            else:
                self.observed_cancelled_at_second = self.cancelled
                return BrainReply("Second answer.", "complete")
            return BrainReply("First answer.", "complete")

        async def aclose(self):
            return None

    brain = _CancelTrackingBrain()
    proc = SupportOSBrainProcessor(brain, "ticket-1")
    first = LLMContext([{"role": "user", "content": "first"}])
    second = LLMContext([{"role": "user", "content": "second"}])
    frames = _down_frames_from_run(
        proc,
        [
            LLMContextFrame(context=first),
            SleepFrame(sleep=0.05),
            LLMContextFrame(context=second),
            SleepFrame(sleep=0.25),
        ],
    )

    assert brain.observed_cancelled_at_second is True
    text = " ".join(f.text for f in frames if isinstance(f, LLMTextFrame))
    assert text == "Second answer."


def test_brain_processor_drops_echo_turn_while_bot_speaking() -> None:
    from pipecat.frames.frames import BotStartedSpeakingFrame, LLMContextFrame, LLMTextFrame
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.tests.utils import SleepFrame

    from voice.pipeline import SupportOSBrainProcessor

    brain = _FakeBrain("Should not be called for echo.")
    proc = SupportOSBrainProcessor(
        brain,
        "ticket-1",
        greeting=(
            "I'm sorry to hear that the item you purchased last week "
            "is not working."
        ),
    )
    echo_ctx = LLMContext(
        [{"role": "user", "content": "I'm sorry. That's we purchased last week is not"}]
    )
    frames = _down_frames_from_run(
        proc,
        [
            BotStartedSpeakingFrame(),
            LLMContextFrame(context=echo_ctx),
            SleepFrame(sleep=0.2),
        ],
    )

    assert brain.calls == []
    assert not any(isinstance(f, LLMTextFrame) for f in frames)


def test_is_probably_echo_matches_garbled_bot_playback_only() -> None:
    from voice.pipeline import is_probably_echo

    bot = [
        "I'm sorry to hear that the item you purchased last week is not working. "
        "According to our refund and replacement policy..."
    ]
    assert is_probably_echo(
        "I'm sorry. That's we purchased last week is not", bot
    ) is True
    assert is_probably_echo("Yeah.", bot) is False
    assert is_probably_echo("I want to replace it", bot) is False
    assert is_probably_echo("Where is my latest order?", bot) is False
    assert is_probably_echo("anything at all here", []) is False


def test_build_voice_pipeline_wires_components_without_network(monkeypatch) -> None:
    from pipecat.processors.frame_processor import FrameProcessor

    import voice.pipeline as pipeline_mod

    class Dummy(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)

    class FakeTransport:
        def __init__(self):
            self._in = Dummy()
            self._out = Dummy()

        def input(self):
            return self._in

        def output(self):
            return self._out

    # Avoid loading the smart-turn model inside the unit test.
    monkeypatch.setattr(
        pipeline_mod,
        "build_user_turn_params",
        lambda settings: pipeline_mod.LLMUserAggregatorParams(),
    )
    settings = VoiceSettings()
    brain = _FakeBrain()
    parts = build_voice_pipeline(
        FakeTransport(), settings, "ticket-abc", brain=brain, stt=Dummy(), tts=Dummy()
    )
    assert parts["worker"] is not None
    assert parts["brain"] is brain
    assert parts["ticket_id"] == "ticket-abc"
    assert parts["brain_processor"]._ticket_id == "ticket-abc"
