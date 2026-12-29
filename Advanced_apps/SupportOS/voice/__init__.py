"""SupportOS voice channel (Phase 3): browser WebRTC -> Pipecat -> SupportOS brain.

Provider choices are recorded in spikes/voice-vendor-spike/results/decision-record.md:
- STT chain: Deepgram Nova-3 -> Groq Whisper large-v3-turbo -> local faster-whisper
- TTS chain: ElevenLabs Flash v2.5 -> Cartesia Sonic -> local Kokoro (ONNX)
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
