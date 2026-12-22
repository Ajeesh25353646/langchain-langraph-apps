"use client";

import { Mic, MicOff, PhoneOff } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { VOICE_API_URL, VoiceCall, type VoiceState } from "@/lib/voice";

interface VoiceCallPanelProps {
  ticketId: string | null;
  startDisabled?: boolean;
  onCallEnded?: () => void;
  onActiveChange?: (active: boolean) => void;
}

function formatElapsed(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function friendlyError(detail: string | null): string {
  if (!detail) {
    return "The call could not connect. Check microphone permission and try again.";
  }
  if (/permission|denied|notallowed/i.test(detail)) {
    return "Microphone access was blocked. Allow microphone access in your browser and try again.";
  }
  if (/not found|no device|devices not found/i.test(detail)) {
    return "No microphone was found. Connect a microphone, then try again.";
  }
  return detail;
}

export function VoiceCallPanel({
  ticketId,
  startDisabled = false,
  onCallEnded,
  onActiveChange,
}: VoiceCallPanelProps) {
  const callRef = useRef<VoiceCall | null>(null);
  const mountedRef = useRef(true);
  const [state, setState] = useState<VoiceState>("idle");
  const [detail, setDetail] = useState<string | null>(null);
  const [muted, setMuted] = useState(false);
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      callRef.current?.stop();
      callRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (state !== "live") {
      return;
    }
    const timer = setInterval(() => setElapsed((value) => value + 1), 1000);
    return () => clearInterval(timer);
  }, [state]);

  const handleStateChange = useCallback(
    (next: VoiceState, nextDetail?: string) => {
      if (!mountedRef.current) {
        return;
      }
      setState(next);
      setDetail(nextDetail ?? null);
      onActiveChange?.(next === "connecting" || next === "live");
      if (next === "ended") {
        callRef.current = null;
        setMuted(false);
        onCallEnded?.();
      }
    },
    [onActiveChange, onCallEnded],
  );

  const startCall = useCallback(async () => {
    if (!ticketId || startDisabled) {
      return;
    }
    setDetail(null);
    setState("connecting");
    setMuted(false);
    setElapsed(0);
    const call = new VoiceCall({ ticketId, onStateChange: handleStateChange });
    callRef.current = call;
    await call.start();
  }, [handleStateChange, startDisabled, ticketId]);

  const stopCall = useCallback(() => {
    callRef.current?.stop();
  }, []);

  const toggleMute = useCallback(() => {
    setMuted((current) => {
      const next = !current;
      callRef.current?.setMuted(next);
      return next;
    });
  }, []);

  const active = state === "connecting" || state === "live";

  if (state === "connecting") {
    return (
      <div className="voice-stage voice-stage-connecting" aria-live="polite">
        <div className="voice-stage-icon voice-pulse" aria-hidden="true">
          <Mic />
        </div>
        <div className="voice-stage-copy">
          <strong>Connecting your call…</strong>
          <span>Allow microphone access if your browser asks.</span>
        </div>
        <button className="voice-ghost" type="button" onClick={stopCall}>
          Cancel
        </button>
      </div>
    );
  }

  if (state === "live") {
    return (
      <div className="voice-stage voice-stage-live" aria-live="polite">
        <div className="voice-live-status">
          <span className="voice-live-dot" aria-hidden="true" />
          <div className="voice-stage-copy">
            <strong>
              On call <span className="voice-timer">{formatElapsed(elapsed)}</span>
            </strong>
            <span>Speak naturally — you can interrupt the agent at any time.</span>
          </div>
        </div>
        <div className="voice-wave" aria-hidden="true">
          <i />
          <i />
          <i />
          <i />
          <i />
        </div>
        <div className="voice-controls">
          <button
            className="voice-icon-button"
            type="button"
            aria-label={muted ? "Unmute microphone" : "Mute microphone"}
            aria-pressed={muted}
            onClick={toggleMute}
          >
            {muted ? <MicOff aria-hidden="true" /> : <Mic aria-hidden="true" />}
          </button>
          <button className="voice-end-button" type="button" onClick={stopCall}>
            <PhoneOff aria-hidden="true" />
            End call
          </button>
        </div>
      </div>
    );
  }

  if (state === "error") {
    return (
      <div className="voice-stage voice-stage-error" role="alert">
        <div className="voice-stage-icon voice-stage-icon-error" aria-hidden="true">
          <PhoneOff />
        </div>
        <div className="voice-stage-copy">
          <strong>Voice call failed</strong>
          <span>{friendlyError(detail)}</span>
          <small>Voice service: {VOICE_API_URL}</small>
        </div>
        <div className="voice-stage-actions">
          <button className="voice-start-button" type="button" onClick={() => void startCall()}>
            <Mic aria-hidden="true" />
            Try again
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="voice-stage">
      <div className="voice-stage-icon" aria-hidden="true">
        <Mic />
      </div>
      <div className="voice-stage-copy">
        <strong>Talk to SupportOS</strong>
        <span>
          Start a browser call on this ticket. Your speech joins the conversation transcript and the
          reply is spoken back — no phone number needed.
        </span>
      </div>
      <button
        className="voice-start-button"
        type="button"
        onClick={() => void startCall()}
        disabled={startDisabled || !ticketId || active}
      >
        <Mic aria-hidden="true" />
        Start voice call
      </button>
    </div>
  );
}
