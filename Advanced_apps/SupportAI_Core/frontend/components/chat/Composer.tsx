"use client";

import { LockKeyhole, Send } from "lucide-react";
import type { FormEvent, KeyboardEvent } from "react";

interface ComposerProps {
  draft: string;
  onDraftChange: (value: string) => void;
  onSend: () => void;
  running: boolean;
  hasMessages: boolean;
  error: string | null;
}

export function Composer({
  draft,
  onDraftChange,
  onSend,
  running,
  hasMessages,
  error,
}: ComposerProps) {
  const label = hasMessages ? "Add more detail" : "Tell us what happened";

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

  return (
    <div className="composer">
      {error && (
        <div className="inline-error" role="alert">
          <p>{error}</p>
          <button className="retry-button" type="button" onClick={onSend}>
            Try again
          </button>
        </div>
      )}
      <form className="composer-box" onSubmit={submit}>
        <label htmlFor="support-message">{label}</label>
        <textarea
          id="support-message"
          aria-label={label}
          value={draft}
          onChange={(event) => onDraftChange(event.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={hasMessages
            ? "Share an error code or any steps you’ve tried…"
            : "Type your question here…"}
          disabled={running}
        />
        <div className="composer-footer">
          <span className="privacy-note">
            <LockKeyhole aria-hidden="true" />
            {hasMessages ? "Protected conversation" : "Personal details are masked before AI processing"}
          </span>
          <button
            className="send-button"
            type="submit"
            disabled={running || !draft.trim()}
          >
            Send <Send aria-hidden="true" />
          </button>
        </div>
      </form>
      <p className="composer-meta">Enter to send · Shift + Enter for a new line</p>
    </div>
  );
}
