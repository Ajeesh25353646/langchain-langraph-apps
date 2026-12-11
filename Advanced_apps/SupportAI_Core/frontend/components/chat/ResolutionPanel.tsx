"use client";

import { Check, CheckCircle2 } from "lucide-react";
import { useState, type FormEvent } from "react";

import type { FeedbackRating } from "@/lib/ticket";

interface ResolutionPanelProps {
  feedbackSubmitted: boolean;
  onFeedback: (rating: FeedbackRating, comment?: string) => Promise<void>;
  disabled?: boolean;
}

export function ResolutionPanel({ feedbackSubmitted, onFeedback, disabled = false }: ResolutionPanelProps) {
  const [negative, setNegative] = useState(false);
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submitRating(rating: FeedbackRating) {
    setBusy(true);
    setError(null);
    try {
      await onFeedback(rating);
    } catch {
      setError("Feedback could not be sent. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  async function submitComment(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await onFeedback("thumbs_down", comment.trim() || undefined);
    } catch {
      setError("Feedback could not be sent. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="resolution-card" aria-labelledby="resolution-title">
      <span className="resolution-icon"><CheckCircle2 aria-hidden="true" /></span>
      <h1 id="resolution-title">This conversation is resolved</h1>
      <p>Your ticket is closed. A quick rating helps improve future support.</p>
      {error && !feedbackSubmitted && <p className="inline-error" role="alert">{error}</p>}
      {feedbackSubmitted ? (
        <div className="feedback-success" role="status">
          <Check aria-hidden="true" /> Feedback recorded. Thank you.
        </div>
      ) : (
        <>
          <div className="feedback-actions">
            <button
              className="feedback-button"
              type="button"
              disabled={busy || disabled}
              onClick={() => void submitRating("thumbs_up")}
            >
              Satisfied
            </button>
            <button
              className="feedback-button"
              type="button"
              disabled={busy || disabled}
              onClick={() => setNegative(true)}
            >
              Not satisfied
            </button>
          </div>
          {negative && (
            <form className="feedback-form" onSubmit={submitComment}>
              <label htmlFor="negative-feedback">What went wrong?</label>
              <textarea
                id="negative-feedback"
                value={comment}
                onChange={(event) => setComment(event.target.value)}
                placeholder="Share what could have been better"
              />
              <button className="send-button" type="submit" disabled={busy || disabled}>
                Send feedback
              </button>
            </form>
          )}
        </>
      )}
    </section>
  );
}
