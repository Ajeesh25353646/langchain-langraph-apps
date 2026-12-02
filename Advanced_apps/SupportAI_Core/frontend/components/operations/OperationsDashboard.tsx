"use client";

import { AlertTriangle, MessageSquare } from "lucide-react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";

import { AppHeader } from "@/components/brand/AppHeader";
import { AgentRoute } from "@/components/orchestration/AgentRoute";
import { TicketIntelligence } from "@/components/orchestration/TicketIntelligence";
import { useTicketController } from "@/hooks/useTicketController";

import { NotesPanel } from "./NotesPanel";
import { RawStateDisclosure } from "./RawStateDisclosure";
import { ReviewPanel } from "./ReviewPanel";
import { TranscriptPanel } from "./TranscriptPanel";

export function OperationsDashboard() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const controller = useTicketController({
    initialTicketId: searchParams.get("ticket"),
    autoCreate: false,
  });
  const {
    ticketId,
    snapshot,
    messages,
    run,
    error,
    loading,
    create,
    reload,
    saveNotes,
    review,
  } = controller;

  async function startConversation() {
    const id = await create();
    router.push(`/?ticket=${encodeURIComponent(id)}`);
  }

  return (
    <>
      <AppHeader
        view="operations"
        ticketId={ticketId}
        onNewConversation={() => void startConversation()}
      />
      {loading ? (
        <div className="page-loading" role="status">Loading ticket operations…</div>
      ) : !ticketId ? (
        <main className="empty-operations">
          <div>
            <span className="empty-icon"><MessageSquare aria-hidden="true" /></span>
            <h1>No ticket selected</h1>
            <p>Start a customer conversation first. Its live transcript, agent route, and review state will appear here.</p>
            <Link className="send-button" href="/">Start a conversation</Link>
          </div>
        </main>
      ) : !snapshot ? (
        <main className="empty-operations">
          <div>
            <h1>Ticket unavailable</h1>
            <p>{error ?? "The selected ticket could not be loaded."}</p>
            <button className="secondary-action" type="button" onClick={() => void reload()}>
              Try again
            </button>
          </div>
        </main>
      ) : (
        <main className="operations-view">
          <div className="ops-heading">
            <div>
              <h1>One ticket. Full context.</h1>
              <p>Inspect the AI’s route, then make the next support decision.</p>
            </div>
            {snapshot.orchestration.awaitingReview && (
              <span className="review-flag"><AlertTriangle aria-hidden="true" />Approval needed</span>
            )}
          </div>
          {error && <div className="inline-error" role="alert">{error}</div>}
          <TicketIntelligence intelligence={snapshot.intelligence} />
          <div className="ops-grid">
            <TranscriptPanel
              ticketId={ticketId}
              messages={messages}
              streamingText={run.draftAnswer}
              activeLabel={run.activeLabel}
            >
              <NotesPanel onSave={saveNotes} />
            </TranscriptPanel>
            <div className="ops-side">
              {snapshot.orchestration.awaitingReview && (
                <ReviewPanel
                  reason={snapshot.orchestration.escalationNotes}
                  onReview={review}
                />
              )}
              <AgentRoute nodeStates={run.nodeStates} activeLabel={run.activeLabel} compact />
              <RawStateDisclosure ticketId={ticketId} />
            </div>
          </div>
        </main>
      )}
    </>
  );
}
