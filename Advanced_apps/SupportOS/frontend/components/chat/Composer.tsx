"use client";

import { LockKeyhole, MessageSquare, Mic, Send } from "lucide-react";
import type { FormEvent, KeyboardEvent } from "react";
import { useCallback, useState } from "react";

import { VoiceCallPanel } from "./VoiceCallPanel";

interface ComposerProps {
  draft: string;
  onDraftChange: (value: string) => void;
  onSend: () => void;
  onRetry: () => void;
  canRetry: boolean;
  running: boolean;
  hasMessages: boolean;
  error: string | null;
  disabled?: boolean;
  ticketId?: string | null;
  onCallEnded?: () => void;
}

type Channel = "message" | "voice";

export function Composer({
  draft,
  onDraftChange,
  onSend,
  onRetry,
  canRetry,
  running,
  hasMessages,
  error,
  disabled = false,
  ticketId = null,
  onCallEnded,
}: ComposerProps) {
  const [channel, setChannel] = useState<Channel>("message");
  const [voiceActive, setVoiceActive] = useState(false);
  const label = hasMessages ? "Add more detail" : "Tell us what happened";
  const voiceUnavailable = disabled || running || !ticketId;

  function submit(event: FormEvent) {
    event.preventDefault();
    onSend();
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      onSend();
    }
  }

  const selectChannel = useCallback(
    (next: Channel) => {
      if (voiceActive) {
        return;
      }
      if (next === "voice" && voiceUnavailable) {
        return;
      }
      setChannel(next);
    },
    [voiceActive, voiceUnavailable],
  );

  const handleCallEnded = useCallback(() => {
    setVoiceActive(false);
    setChannel("message");
    onCallEnded?.();
  }, [onCallEnded]);

  return (
    <div className="composer">
      {error && (
        <div className="inline-error" role="alert">
          <p>{error}</p>
          {canRetry && (
            <button className="retry-button" type="button" onClick={onRetry} disabled={disabled}>
              Try again
            </button>
          )}
        </div>
      )}
      <div className="composer-box">
        <div className="composer-channels" role="tablist" aria-label="Contact channel">
          <button
            className={`channel-tab${channel === "message" ? " active" : ""}`}
            type="button"
            role="tab"
            aria-selected={channel === "message"}
            aria-disabled={voiceActive || undefined}
            onClick={() => selectChannel("message")}
          >
            <MessageSquare aria-hidden="true" />
            Message
          </button>
          <button
            className={`channel-tab${channel === "voice" ? " active" : ""}`}
            type="button"
            role="tab"
            aria-selected={channel === "voice"}
            aria-disabled={voiceUnavailable && channel !== "voice" ? true : undefined}
            disabled={voiceUnavailable && channel !== "voice"}
            onClick={() => selectChannel("voice")}
          >
            <Mic aria-hidden="true" />
            Voice
          </button>
          {voiceActive && <span className="channel-status">Call in progress</span>}
        </div>

        {channel === "voice" ? (
          <VoiceCallPanel
            ticketId={ticketId}
            startDisabled={voiceUnavailable}
            onCallEnded={handleCallEnded}
            onActiveChange={setVoiceActive}
          />
        ) : (
          <form className="composer-form" onSubmit={submit}>
            <label className="sr-only" htmlFor="support-message">
              {label}
            </label>
            <textarea
              id="support-message"
              aria-label={label}
              value={draft}
              onChange={(event) => onDraftChange(event.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={hasMessages
                ? "Share an error code or any steps you’ve tried…"
                : "Type your question here…"}
              disabled={running || disabled}
            />
            <div className="composer-footer">
              <span className="privacy-note">
                <LockKeyhole aria-hidden="true" />
                {hasMessages ? "Protected conversation" : "Personal details are masked before AI processing"}
              </span>
              <button
                className="send-button"
                type="submit"
                disabled={running || disabled || !draft.trim()}
              >
                Send <Send aria-hidden="true" />
              </button>
            </div>
          </form>
        )}
      </div>
      {channel === "message" && (
        <p className="composer-meta">Enter to send · Shift + Enter for a new line</p>
      )}
    </div>
  );
}
