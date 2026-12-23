"use client";

import { UserRound } from "lucide-react";
import { useState } from "react";

interface ReviewPanelProps {
  reason: string | null;
  onReview: (approved: boolean, comment: string) => Promise<void>;
  disabled?: boolean;
  accessVersion?: number;
}

export function ReviewPanel({
  reason,
  onReview,
  disabled = false,
  accessVersion = 0,
}: ReviewPanelProps) {
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<{ message: string; version: number } | null>(null);

  async function decide(approved: boolean) {
    setBusy(true);
    setError(null);
    try {
      await onReview(approved, comment.trim());
    } catch (reason) {
      const message = reason instanceof Error ? reason.message : "Review could not be saved.";
      setError({
        message: message.toLowerCase().includes("authorization")
          ? `${message} Use the demo token in the Supervisor access card.`
          : message,
        version: accessVersion,
      });
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="approval-panel" aria-labelledby="approval-title">
      <span className="approval-icon"><UserRound aria-hidden="true" /></span>
      <h2 id="approval-title">Your decision is needed</h2>
      <p>The AI has paused this ticket. Review the context before releasing the refund.</p>
      <div className="approval-reason">
        <strong>Why this needs you</strong><br />
        {reason ?? "Manual authorization is required."}
      </div>
      {error && error.version === accessVersion && (
        <div className="inline-error" role="alert">{error.message}</div>
      )}
      <label htmlFor="decision-note">Decision note</label>
      <input
        id="decision-note"
        aria-label="Decision note"
        value={comment}
        onChange={(event) => setComment(event.target.value)}
        placeholder="Verified against the original payment."
        disabled={busy || disabled}
      />
      <div className="approval-actions">
        <button
          className="approve-button"
          type="button"
          disabled={busy || disabled}
          onClick={() => void decide(true)}
        >
          Approve refund
        </button>
        <button
          className="reject-button"
          type="button"
          disabled={busy || disabled}
          onClick={() => void decide(false)}
        >
          Reject
        </button>
      </div>
    </section>
  );
}
