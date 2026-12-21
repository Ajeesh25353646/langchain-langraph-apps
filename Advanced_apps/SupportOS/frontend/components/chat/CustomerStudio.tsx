"use client";

import { ArrowUpRight, Package, RotateCcw, Wrench } from "lucide-react";
import { useRouter } from "next/navigation";
import { useEffect } from "react";

import { AppHeader } from "@/components/brand/AppHeader";
import { AgentRoute } from "@/components/orchestration/AgentRoute";
import { useTicketController } from "@/hooks/useTicketController";

import { Composer } from "./Composer";
import { MessageList } from "./MessageList";
import { ResolutionPanel } from "./ResolutionPanel";
import { VoiceCallButton } from "./VoiceCallButton";

const PROMPTS = [
  {
    title: "Track an order",
    example: "Where is my latest order?",
    prompt: "Where is my latest order?",
    icon: Package,
  },
  {
    title: "Fix a technical issue",
    example: "Checkout fails after payment.",
    prompt: "Checkout fails after payment. Can you help?",
    icon: Wrench,
  },
  {
    title: "Ask about a refund",
    example: "Check the status of my refund.",
    prompt: "I want to check the status of my refund.",
    icon: RotateCcw,
  },
];

export function CustomerStudio({ initialTicketId = null }: { initialTicketId?: string | null }) {
  const router = useRouter();
  const queryTicket = initialTicketId;
  const controller = useTicketController({
    initialTicketId: queryTicket,
    autoCreate: true,
  });
  const {
    ticketId,
    snapshot,
    messages,
    draft,
    setDraft,
    run,
    error,
    loading,
    actionPending,
    canRetry,
    retry,
    create,
    reload,
    sendMessage,
    resolve,
    submitFeedback,
    escalate,
  } = controller;

  useEffect(() => {
    if (ticketId && ticketId !== queryTicket) {
      router.replace(`/?ticket=${encodeURIComponent(ticketId)}`, { scroll: false });
    }
  }, [queryTicket, router, ticketId]);

  const isResolved = snapshot?.ticket.isResolved ?? false;
  const awaitingReview = snapshot?.orchestration.awaitingReview ?? false;
  const showWelcome = messages.length === 0 && !run.draftAnswer && !isResolved;
  const displayError = error ?? run.error;

  useEffect(() => {
    if (!ticketId || !awaitingReview) {
      return;
    }
    const interval = setInterval(() => {
      void reload({ silent: true });
    }, 3000);
    return () => clearInterval(interval);
  }, [awaitingReview, reload, ticketId]);

  return (
    <div className="customer-shell">
      <AppHeader
        view="customer"
        ticketId={ticketId}
        onNewConversation={() => void create().catch(() => undefined)}
      />
      <div className="sr-only" aria-live="polite">
        {displayError ?? run.activeLabel ?? snapshot?.ticket.status ?? "Loading support"}
      </div>
      {loading ? (
        <div className="page-loading" role="status">Loading your support workspace…</div>
      ) : (
        <main className="customer-grid">
          <div className="studio">
            {showWelcome ? (
              <div className="welcome-panel">
                <div className="hero-copy">
                  <h1 className="hero-title">What can we sort out today?</h1>
                  <p className="hero-description">
                    Ask about an order, a refund, or a technical issue. Your request goes to the right support specialist, with a human nearby when needed.
                  </p>
                </div>
                <div className="prompt-section">
                  <div className="section-heading">
                    <h2>Start with something specific</h2>
                    <span>Choose a prompt or write your own</span>
                  </div>
                  <div className="prompt-grid">
                    {PROMPTS.map(({ title, example, prompt, icon: Icon }) => (
                      <button
                        className="prompt-card"
                        type="button"
                        key={title}
                        onClick={() => void sendMessage(prompt)}
                      >
                        <span className="prompt-icon"><Icon aria-hidden="true" /></span>
                        <span className="prompt-arrow"><ArrowUpRight aria-hidden="true" /></span>
                        <strong>{title}</strong>
                        <small>“{example}”</small>
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            ) : isResolved ? (
              <ResolutionPanel
                feedbackSubmitted={snapshot?.ticket.feedbackSubmitted ?? false}
                onFeedback={submitFeedback}
                disabled={actionPending}
              />
            ) : (
              <div className="conversation-panel">
                <div className="conversation-header">
                  <div>
                    <h1>{snapshot?.intelligence.issueDescription ?? "Support conversation"}</h1>
                    <p>Ticket {ticketId?.slice(0, 8).toUpperCase()} · Coordinated support</p>
                  </div>
                  {run.status === "running" && (
                    <span className="live-badge"><span className="status-dot" />Specialist working</span>
                  )}
                </div>
                <MessageList
                  messages={messages}
                  streamingText={run.draftAnswer}
                  activeLabel={run.activeLabel}
                />
              </div>
            )}

            {!isResolved && !awaitingReview && messages.length >= 4 && (
              <div className="ticket-actions">
                <button
                  className="secondary-action"
                  type="button"
                  disabled={actionPending || run.status === "running"}
                  onClick={() => void resolve().catch(() => undefined)}
                >
                  Mark as resolved
                </button>
                {messages.length >= 8 && (
                  <button
                    className="secondary-action"
                    type="button"
                    disabled={actionPending || run.status === "running"}
                    onClick={() => void escalate().catch(() => undefined)}
                  >
                    Talk to a human representative
                  </button>
                )}
              </div>
            )}

            {!isResolved && (
              <VoiceCallButton
                ticketId={ticketId}
                disabled={awaitingReview || actionPending || run.status === "running"}
                onCallEnded={() => void reload({ silent: true })}
              />
            )}

            {!isResolved && (
              <Composer
                draft={draft}
                onDraftChange={setDraft}
                onSend={() => void sendMessage()}
                onRetry={() => void retry().catch(() => undefined)}
                canRetry={canRetry}
                disabled={awaitingReview || actionPending}
                running={run.status === "running"}
                hasMessages={messages.length > 0}
                error={displayError}
              />
            )}
          </div>
          <AgentRoute nodeStates={run.nodeStates} activeLabel={run.activeLabel} />
        </main>
      )}
    </div>
  );
}
