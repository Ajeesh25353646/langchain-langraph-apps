"use client";

import { AlertTriangle, MessageSquare } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, useSyncExternalStore, type FormEvent } from "react";

import { AppHeader } from "@/components/brand/AppHeader";
import { AgentRoute } from "@/components/orchestration/AgentRoute";
import { TicketIntelligence } from "@/components/orchestration/TicketIntelligence";
import { useTicketController } from "@/hooks/useTicketController";
import {
  ApiClientError,
  getStoredSupervisorToken,
  storeSupervisorToken,
  verifySupervisorToken,
} from "@/lib/api";

import { NotesPanel } from "./NotesPanel";
import { RawStateDisclosure } from "./RawStateDisclosure";
import { ReviewPanel } from "./ReviewPanel";
import { TranscriptPanel } from "./TranscriptPanel";

const DEMO_SUPERVISOR_TOKEN =
  process.env.NEXT_PUBLIC_SUPERVISOR_DEMO_TOKEN ?? "supportos-demo";

function subscribeToSupervisorToken() {
  return () => undefined;
}

async function copyTextToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall through to the selection-based copy path.
  }
  try {
    const field = document.createElement("textarea");
    field.value = text;
    field.setAttribute("readonly", "");
    field.style.position = "fixed";
    field.style.opacity = "0";
    document.body.appendChild(field);
    field.select();
    const copied = document.execCommand("copy");
    document.body.removeChild(field);
    return copied;
  } catch {
    return false;
  }
}

export function OperationsDashboard({ initialTicketId = null }: { initialTicketId?: string | null }) {
  const router = useRouter();
  const [actionError, setActionError] = useState<string | null>(null);
  const [supervisorToken, setSupervisorToken] = useState("");
  const storedSupervisorToken = useSyncExternalStore(
    subscribeToSupervisorToken,
    () => getStoredSupervisorToken(),
    () => null,
  );
  const [hasSupervisorToken, setHasSupervisorToken] = useState(false);
  const [editingToken, setEditingToken] = useState(false);
  const hasToken = hasSupervisorToken || storedSupervisorToken !== null;
  const connected = hasToken && !editingToken;
  const [tokenPending, setTokenPending] = useState(false);
  const [tokenError, setTokenError] = useState<string | null>(null);
  const [copiedDemoToken, setCopiedDemoToken] = useState(false);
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

  async function connectWithToken(rawToken: string) {
    const candidate = rawToken.trim();
    if (!candidate || !ticketId || tokenPending) {
      return;
    }
    setTokenPending(true);
    setTokenError(null);
    try {
      await verifySupervisorToken(ticketId, candidate);
      storeSupervisorToken(candidate);
      setHasSupervisorToken(true);
      setEditingToken(false);
      setSupervisorToken("");
      setTokenVersion((version) => version + 1);
    } catch (reason) {
      if (
        reason instanceof ApiClientError &&
        (reason.status === 401 || reason.status === 403)
      ) {
        setTokenError("That token wasn’t accepted. Use the demo token shown above.");
      } else {
        setTokenError("Could not verify the token. Check your connection and try again.");
      }
    } finally {
      setTokenPending(false);
    }
  }

  function submitSupervisorToken(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void connectWithToken(supervisorToken);
  }

  async function copyDemoToken() {
    const copied = await copyTextToClipboard(DEMO_SUPERVISOR_TOKEN);
    if (copied) {
      setCopiedDemoToken(true);
      window.setTimeout(() => setCopiedDemoToken(false), 1600);
    }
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
        <div className="page-loading" role="status">Loading ticket monitoring…</div>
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
                accessVersion={tokenVersion}
              />
            </TranscriptPanel>
            <div className="ops-side">
              {snapshot.orchestration.awaitingReview && (
                <ReviewPanel
                  reason={snapshot.orchestration.escalationNotes}
                  onReview={review}
                  disabled={actionPending}
                  accessVersion={tokenVersion}
                />
              )}
              <AgentRoute nodeStates={run.nodeStates} activeLabel={run.activeLabel} compact />
              <div className={`supervisor-card${connected ? " is-connected" : ""}`}>
                {connected ? (
                  <div className="supervisor-connected">
                    <span className="supervisor-connected-copy">
                      <span className="supervisor-connected-dot" aria-hidden="true" />
                      Supervisor access connected
                    </span>
                    <button
                      className="supervisor-change"
                      type="button"
                      onClick={() => {
                        setEditingToken(true);
                        setSupervisorToken("");
                        setTokenError(null);
                      }}
                    >
                      Change
                    </button>
                  </div>
                ) : (
                  <>
                    <div className="supervisor-head">
                      <div>
                        <h3>Supervisor access</h3>
                        <p>Unlock internal notes, raw state, and refund decisions. Stored for this browser session only.</p>
                      </div>
                      <span className="demo-tag">Demo prototype</span>
                    </div>
                    <div className="demo-credential">
                      <div className="demo-credential-copy">
                        <span className="demo-label">Demo token · use this one</span>
                        <code>{DEMO_SUPERVISOR_TOKEN}</code>
                      </div>
                      <div className="demo-credential-actions">
                        <button
                          className="mini-action"
                          type="button"
                          onClick={() => void copyDemoToken()}
                          disabled={tokenPending}
                        >
                          {copiedDemoToken ? "Copied" : "Copy"}
                        </button>
                        <button
                          className="mini-action primary"
                          type="button"
                          onClick={() => void connectWithToken(DEMO_SUPERVISOR_TOKEN)}
                          disabled={tokenPending}
                        >
                          Use demo token
                        </button>
                      </div>
                    </div>
                    <form className="supervisor-form" onSubmit={submitSupervisorToken}>
                      <label htmlFor="supervisor-token">Supervisor token</label>
                      <div className="supervisor-input-row">
                        <input
                          id="supervisor-token"
                          type="password"
                          value={supervisorToken}
                          onChange={(event) => {
                            setSupervisorToken(event.target.value);
                            if (tokenError) setTokenError(null);
                          }}
                          placeholder="Paste token · e.g. supportos-demo"
                          autoComplete="off"
                          disabled={tokenPending}
                        />
                        <button
                          className="secondary-action supervisor-submit"
                          type="submit"
                          disabled={tokenPending || !supervisorToken.trim()}
                        >
                          {tokenPending ? "Checking…" : "Use token"}
                        </button>
                      </div>
                      {tokenError && (
                        <p className="inline-error supervisor-error" role="alert">{tokenError}</p>
                      )}
                      <p className="supervisor-helper">
                        This is a demo prototype, so the test token is visible above. In production this becomes a real supervisor sign-in.
                      </p>
                      {hasToken && (
                        <button
                          className="supervisor-cancel"
                          type="button"
                          onClick={() => {
                            setEditingToken(false);
                            setTokenError(null);
                            setSupervisorToken("");
                          }}
                        >
                          Cancel
                        </button>
                      )}
                    </form>
                  </>
                )}
              </div>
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
