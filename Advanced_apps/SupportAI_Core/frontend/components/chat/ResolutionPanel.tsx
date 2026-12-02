"use client";

import { Check, CheckCircle2 } from "lucide-react";
import { useState, type FormEvent } from "react";

import type { FeedbackRating } from "@/lib/ticket";

interface ResolutionPanelProps {
  feedbackSubmitted: boolean;
  onFeedback: (rating: FeedbackRating, comment?: string) => Promise<void>;
}

export function ResolutionPanel({ feedbackSubmitted, onFeedback }: ResolutionPanelProps) {
  const [negative, setNegative] = useState(false);
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);

  async function submitRating(rating: FeedbackRating) {
    setBusy(true);
    try {
      await onFeedback(rating);
    } finally {
      setBusy(false);
    }
  }

  async function submitComment(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    try {
      await onFeedback("thumbs_down", comment.trim() || undefined);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="resolution-card" aria-labelledby="resolution-title">
      <span className="resolution-icon"><CheckCircle2 aria-hidden="true" /></span>
      <h2 id="resolution-title">This conversation is resolved</h2>
      <p>Your ticket is closed. A quick rating helps improve future support.</p>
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
              disabled={busy}
              onClick={() => void submitRating("thumbs_up")}
            >
              Satisfied
            </button>
            <button
              className="feedback-button"
              type="button"
              disabled={busy}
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
              <button className="send-button" type="submit" disabled={busy}>
                Send feedback
              </button>
            </form>
          )}
        </>
      )}
    </section>
  );
}
