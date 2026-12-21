"use client";

import { Mic, PhoneOff } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { VOICE_API_URL, VoiceCall, type VoiceState } from "@/lib/voice";

interface VoiceCallButtonProps {
  ticketId: string | null;
  disabled?: boolean;
  onCallEnded?: () => void;
}

const IDLE_COPY = "Start a voice call on this ticket using your microphone.";
const LIVE_COPY = "Speak naturally — the agent replies, and you can interrupt any time.";

export function VoiceCallButton({ ticketId, disabled = false, onCallEnded }: VoiceCallButtonProps) {
  const callRef = useRef<VoiceCall | null>(null);
  const [state, setState] = useState<VoiceState>("idle");
  const [detail, setDetail] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      callRef.current?.stop();
      callRef.current = null;
    };
  }, []);

  const active = state === "connecting" || state === "live";

  const toggle = useCallback(async () => {
    if (active) {
      callRef.current?.stop();
      return;
    }
    if (!ticketId) {
      return;
    }
    setDetail(null);
    const call = new VoiceCall({
      ticketId,
      onStateChange: (next, nextDetail) => {
        setState(next);
        setDetail(nextDetail ?? null);
        if (next === "ended") {
          onCallEnded?.();
        }
      },
    });
    callRef.current = call;
    await call.start();
  }, [active, ticketId, onCallEnded]);

  const heading = active
    ? state === "connecting"
      ? "Connecting your call…"
      : "Voice call live"
    : state === "ended"
      ? "Call ended"
      : state === "error"
        ? "Voice call failed"
        : "Prefer to talk?";

  const copy = detail ?? (active ? LIVE_COPY : IDLE_COPY);

  return (
    <div className={`voice-call-bar${active ? " voice-call-bar-active" : ""}`}>
      <div className="voice-call-copy" aria-live="polite">
        <strong>{heading}</strong>
        <span>{copy}</span>
        {state === "error" && (
          <span className="voice-call-hint">
            Check microphone permission and that the voice service ({VOICE_API_URL}) is running.
          </span>
        )}
      </div>
      <button
        className={`voice-button${active ? " voice-button-end" : ""}`}
        type="button"
        onClick={() => void toggle()}
        disabled={disabled || (!ticketId && !active)}
      >
        {active ? <PhoneOff aria-hidden="true" /> : <Mic aria-hidden="true" />}
        {active ? "End call" : "Start voice call"}
      </button>
    </div>
  );
}
