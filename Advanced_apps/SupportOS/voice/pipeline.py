"""Pipecat voice pipeline: WebRTC audio -> STT -> SupportOS brain -> TTS.

Topology (per Pipecat docs):

    transport.input() -> stt -> user_aggregator -> brain_processor
        -> tts -> transport.output() -> assistant_aggregator

The "LLM slot" is our SupportOSBrainProcessor: it receives the finalized
``LLMContextFrame`` from the user aggregator, calls the existing SupportOS
API, and streams the answer back as ``LLMTextFrame``s for TTS. User speech
during playback interrupts TTS (Pipecat interruption broadcast); the brain
processor drops any in-flight answer whose generation is stale, so a barge-in
never speaks an old reply on top of the new turn.
"""

from __future__ import annotations

import logging
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner

from .brain import BRAIN_UNAVAILABLE_TEXT, BrainReply, SupportOSBrain
from .config import VoiceSettings
from .providers import build_stt, build_tts, resolve_stt, resolve_tts

logger = logging.getLogger(__name__)

MAX_TTS_CHUNK_CHARS = 220


def split_for_tts(text: str) -> list[str]:
    """Split an answer into sentence-ish chunks so TTS can start early."""

    clean = " ".join(text.split())
    if not clean:
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences or [clean]:
        if len(sentence) > MAX_TTS_CHUNK_CHARS:
            if current:
                chunks.append(current)
                current = ""
            for start in range(0, len(sentence), MAX_TTS_CHUNK_CHARS):
                piece = sentence[start : start + MAX_TTS_CHUNK_CHARS].strip()
                if piece:
                    chunks.append(piece)
            continue
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= MAX_TTS_CHUNK_CHARS:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


_ECHO_STOPWORDS = {
    "the", "and", "that", "this", "with", "your", "you", "are", "was", "were",
    "have", "has", "for", "from", "they", "them", "then", "than", "what",
    "when", "thats", "its", "were", "will", "would", "can", "could",
}

# Seconds after the bot stops speaking during which a transcript that mostly
# repeats the bot's own words is still treated as loudspeaker echo.
ECHO_WINDOW_SECONDS = 3.0


def _echo_content_words(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9']+", text.lower().replace("'", ""))
    return [w for w in words if len(w) > 3 and w not in _ECHO_STOPWORDS]


def is_probably_echo(text: str, bot_texts: Any) -> bool:
    """True when a transcript mostly repeats recent bot speech (mic heard speakers).

    Conservative by design: needs at least 4 matched content words and >=55%
    of the transcript's content words present in recent bot text. Short
    backchannels ("Yeah.") and new questions never match.
    """

    words = _echo_content_words(text)
    if len(words) < 4:
        return False
    bot_words: set[str] = set()
    for bot_text in bot_texts or []:
        bot_words.update(_echo_content_words(str(bot_text)))
    if not bot_words:
        return False
    matched = [w for w in words if w in bot_words]
    return len(matched) >= 4 and len(matched) / len(words) >= 0.55


def extract_last_user_text(context: Any) -> str:
    """Return the text of the newest user message in an LLMContext."""

    try:
        messages = context.get_messages()
    except Exception:  # noqa: BLE001 - defensive: never crash the pipeline on a bad context
        return ""
    for message in reversed(messages or []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            return " ".join(part for part in parts if part).strip()
    return ""


class SupportOSBrainProcessor(FrameProcessor):
    """Pipecat processor standing in for the LLM service, backed by SupportOS."""

    def __init__(
        self,
        brain: SupportOSBrain,
        ticket_id: str,
        greeting: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._brain = brain
        self._ticket_id = ticket_id
        self._generation = 0
        self._pending_task: Any = None
        self._bot_speaking = False
        self._bot_stopped_at = 0.0
        self._recent_bot_texts: deque[str] = deque(maxlen=3)
        if greeting:
            self._recent_bot_texts.append(greeting)

    def _is_recent_bot_echo(self, text: str) -> bool:
        recent = self._bot_speaking or (
            time.monotonic() - self._bot_stopped_at <= ECHO_WINDOW_SECONDS
        )
        return recent and is_probably_echo(text, self._recent_bot_texts)

    async def _cancel_pending_turn(self, reason: str) -> None:
        task = self._pending_task
        self._pending_task = None
        if task is not None and not task.done():
            logger.debug(
                "Cancelling in-flight brain turn ticket=%s (%s)",
                self._ticket_id[:8],
                reason,
            )
            await self.cancel_task(task)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            self._bot_stopped_at = time.monotonic()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InterruptionFrame):
            # User barged in (or pipeline interrupted): invalidate and abort the
            # in-flight HTTP request so it does not block the next ticket turn
            # behind the API's per-ticket execution lock.
            self._generation += 1
            await self._cancel_pending_turn("interruption")
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMContextFrame):
            text = extract_last_user_text(frame.context)
            if text:
                if self._is_recent_bot_echo(text):
                    logger.warning(
                        "Dropping probable echo turn ticket=%s text=%r",
                        self._ticket_id[:8],
                        text,
                    )
                    return
                await self._cancel_pending_turn("new turn")
                generation = self._generation
                logger.info(
                    "Voice transcript ticket=%s text=%r",
                    self._ticket_id[:8],
                    text,
                )
                self._pending_task = self.create_task(
                    self._respond(text, generation),
                    name="supportos-brain-turn",
                )
            return

        await self.push_frame(frame, direction)

    async def _respond(self, text: str, generation: int) -> None:
        try:
            reply = await self._brain.respond(self._ticket_id, text)
        except Exception:  # noqa: BLE001 - voice channel must degrade gracefully
            logger.exception("SupportOS brain turn failed ticket=%s", self._ticket_id[:8])
            reply = BrainReply(BRAIN_UNAVAILABLE_TEXT, "error")

        if generation != self._generation:
            logger.debug("Dropping stale answer after interruption")
            return
        if not reply.text.strip():
            reply = BrainReply(BRAIN_UNAVAILABLE_TEXT, "error")
        logger.info(
            "Voice reply ticket=%s status=%s text=%r",
            self._ticket_id[:8],
            reply.status,
            reply.text[:240],
        )
        self._recent_bot_texts.append(reply.text)

        await self.push_frame(LLMFullResponseStartFrame())
        for chunk in split_for_tts(reply.text):
            if generation != self._generation:
                logger.debug("Stopping stale answer mid-stream after interruption")
                return
            await self.push_frame(LLMTextFrame(chunk))
        await self.push_frame(LLMFullResponseEndFrame())

    async def cleanup(self) -> None:
        task = self._pending_task
        self._pending_task = None
        if task is not None and not task.done():
            await self.cancel_task(task)
        await super().cleanup()


def build_user_turn_params(settings: VoiceSettings) -> LLMUserAggregatorParams:
    """Turn detection config: Smart-Turn when available, VAD default otherwise."""

    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.turns.user_start import VADUserTurnStartStrategy
    from pipecat.turns.user_turn_strategies import UserTurnStrategies

    # VAD is the only turn starter. Pipecat's default start list also includes
    # TranscriptionUserTurnStartStrategy (which reacts to late interim/final
    # transcription frames), and with streaming Deepgram a transcript arrives
    # just after end-of-turn -> phantom second turn -> 409 ticket_run_in_progress
    # and the first answer is dropped. VAD reliably starts every real utterance.
    start_strategies = [VADUserTurnStartStrategy()]
    kwargs: dict[str, Any] = {"vad_analyzer": SileroVADAnalyzer()}
    if settings.use_turn_detector:
        try:
            from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import (
                LocalSmartTurnAnalyzerV3,
            )
            from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy

            kwargs["user_turn_strategies"] = UserTurnStrategies(
                start=start_strategies,
                stop=[
                    TurnAnalyzerUserTurnStopStrategy(
                        turn_analyzer=LocalSmartTurnAnalyzerV3()
                    )
                ],
            )
        except Exception as exc:  # noqa: BLE001 - fall back to transcription endpointing
            logger.warning("Smart-Turn unavailable (%s); using default turn detection", exc)
            kwargs["user_turn_strategies"] = UserTurnStrategies(start=start_strategies)
    else:
        kwargs["user_turn_strategies"] = UserTurnStrategies(start=start_strategies)
    return LLMUserAggregatorParams(**kwargs)


def build_voice_pipeline(
    transport: Any,
    settings: VoiceSettings,
    ticket_id: str,
    *,
    brain: SupportOSBrain | None = None,
    stt: Any | None = None,
    tts: Any | None = None,
) -> dict[str, Any]:
    """Assemble the Pipecat pipeline and worker for one call.

    Returns a dict with worker, brain, context, active provider names and
    the brain processor (handy for tests/inspection).
    """

    stt_name = resolve_stt(settings).name
    tts_name = resolve_tts(settings).name
    stt_service = stt if stt is not None else build_stt(settings)[1]
    tts_service = tts if tts is not None else build_tts(settings)[1]
    brain_client = brain or SupportOSBrain(settings.brain_url)

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=build_user_turn_params(settings),
    )
    brain_processor = SupportOSBrainProcessor(
        brain_client, ticket_id, greeting=settings.greeting
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt_service,
            user_aggregator,
            brain_processor,
            tts_service,
            transport.output(),
            assistant_aggregator,
        ]
    )
    worker = PipelineWorker(pipeline, name=f"voice-{ticket_id[:8]}")
    return {
        "worker": worker,
        "brain": brain_client,
        "context": context,
        "brain_processor": brain_processor,
        "stt": stt_name,
        "tts": tts_name,
        "ticket_id": ticket_id,
    }


def build_smallwebrtc_transport(webrtc_connection: Any, settings: VoiceSettings) -> Any:
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

    return SmallWebRTCTransport(
        webrtc_connection=webrtc_connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_10ms_chunks=settings.audio_out_10ms_chunks,
        ),
    )


async def run_voice_bot(
    webrtc_connection: Any,
    settings: VoiceSettings,
    ticket_id: str,
    *,
    brain_factory: Callable[[], SupportOSBrain] | None = None,
) -> None:
    """Run one browser call end-to-end until the peer disconnects."""

    transport = build_smallwebrtc_transport(webrtc_connection, settings)
    brain = brain_factory() if brain_factory is not None else SupportOSBrain(settings.brain_url)
    parts = build_voice_pipeline(transport, settings, ticket_id, brain=brain)
    worker: PipelineWorker = parts["worker"]
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    logger.info(
        "Voice session ready ticket=%s stt=%s tts=%s",
        ticket_id[:8],
        parts["stt"],
        parts["tts"],
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport: Any, _client: Any) -> None:
        logger.info("Voice client connected ticket=%s", ticket_id[:8])
        if settings.greeting:
            try:
                await worker.queue_frames([TTSSpeakFrame(settings.greeting)])
            except Exception:  # noqa: BLE001
                logger.exception("Failed to queue greeting")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport: Any, _client: Any) -> None:
        logger.info("Voice client disconnected ticket=%s", ticket_id[:8])
        await runner.cancel()

    try:
        await runner.run()
    finally:
        await brain.aclose()
