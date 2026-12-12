"use client";

import { AlertTriangle, MessageSquare } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";

import { AppHeader } from "@/components/brand/AppHeader";
import { AgentRoute } from "@/components/orchestration/AgentRoute";
import { TicketIntelligence } from "@/components/orchestration/TicketIntelligence";
import { useTicketController } from "@/hooks/useTicketController";
import { getStoredSupervisorToken, storeSupervisorToken } from "@/lib/api";

import { NotesPanel } from "./NotesPanel";
import { RawStateDisclosure } from "./RawStateDisclosure";
import { ReviewPanel } from "./ReviewPanel";
import { TranscriptPanel } from "./TranscriptPanel";

export function OperationsDashboard({ initialTicketId = null }: { initialTicketId?: string | null }) {
  const router = useRouter();
  const [actionError, setActionError] = useState<string | null>(null);
  const [supervisorToken, setSupervisorToken] = useState("");
  const [hasSupervisorToken, setHasSupervisorToken] = useState(
    () => getStoredSupervisorToken() !== null,
  );
  const [tokenVersion, setTokenVersion] = useState(0);
  const controller = useTicketController({
    initialTicketId,
    autoCreate: false,
  });
  const {
    ticketId,
    snapshot,
    messages,
    run,
    error,
    loading,
    actionPending,
    create,
    reload,
    saveNotes,
    review,
  } = controller;

  function submitSupervisorToken(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    storeSupervisorToken(supervisorToken);
    setHasSupervisorToken(getStoredSupervisorToken() !== null);
    setTokenVersion((version) => version + 1);
    setSupervisorToken("");
  }

  async function startConversation() {
    setActionError(null);
    try {
      const id = await create();
      router.push(`/?ticket=${encodeURIComponent(id)}`);
    } catch {
      setActionError("A conversation could not be started. Please try again.");
    }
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
            {actionError && <p className="inline-error" role="alert">{actionError}</p>}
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
              <NotesPanel
                key={ticketId}
                initialNotes={snapshot.orchestration.supervisorNotes}
                onSave={saveNotes}
                disabled={actionPending}
              />
            </TranscriptPanel>
            <div className="ops-side">
              {snapshot.orchestration.awaitingReview && (
                <ReviewPanel
                  reason={snapshot.orchestration.escalationNotes}
                  onReview={review}
                  disabled={actionPending}
                />
              )}
              <AgentRoute nodeStates={run.nodeStates} activeLabel={run.activeLabel} compact />
              <form className="notes-panel notes-content" onSubmit={submitSupervisorToken}>
                <label htmlFor="supervisor-token">Supervisor token</label>
                <input
                  id="supervisor-token"
                  type="password"
                  value={supervisorToken}
                  onChange={(event) => setSupervisorToken(event.target.value)}
                  autoComplete="off"
                />
                <button className="secondary-action" type="submit">
                  Use token
                </button>
                <p className="save-confirmation" role="status">
                  {hasSupervisorToken
                    ? "Supervisor token saved."
                    : "No supervisor token saved."}
                </p>
              </form>
              <RawStateDisclosure
                key={`${ticketId}:${tokenVersion}`}
                ticketId={ticketId}
              />
            </div>
          </div>
        </main>
      )}
    </>
  );
}
