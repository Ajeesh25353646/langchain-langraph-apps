"use client";

import { useCallback, useEffect, useReducer, useRef, useState } from "react";

import {
  ApiClientError,
  createTicket as apiCreateTicket,
  escalateTicket,
  getTicket,
  resolveTicket,
  reviewTicket,
  saveNotes,
  sendMessage as apiSendMessage,
  submitFeedback as apiSubmitFeedback,
} from "@/lib/api";
import { StreamProtocolError } from "@/lib/sse";
import type {
  ChatMessage,
  FeedbackRating,
  TicketSnapshot,
} from "@/lib/ticket";

import { createInitialRunState, runReducer } from "./runReducer";

interface TicketControllerOptions {
  initialTicketId: string | null;
  autoCreate: boolean;
}

interface ReloadOptions {
  silent?: boolean;
}

interface PerformOptions {
  committed?: (snapshot: TicketSnapshot) => boolean;
  localError?: boolean;
}

type FailedAction =
  | { kind: "create" }
  | { kind: "send"; text: string }
  | {
      kind: "perform";
      action: (id: string) => Promise<TicketSnapshot>;
      committed?: (snapshot: TicketSnapshot) => boolean;
    };

function errorMessage(error: unknown): string {
  if (error instanceof ApiClientError || error instanceof StreamProtocolError) {
    return error.message;
  }
  if (error instanceof Error && error.message) {
    return error.message;
  }
  return "The support service could not complete this request.";
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

function isMissingTicketError(error: unknown): boolean {
  return error instanceof ApiClientError && error.status === 404;
}

function invalidSnapshotError(): ApiClientError {
  return new ApiClientError(
    500,
    "ticket_snapshot_mismatch",
    "The support service returned an invalid ticket snapshot.",
  );
}

export function useTicketController({
  initialTicketId,
  autoCreate,
}: TicketControllerOptions) {
  const [ticketId, setTicketId] = useState<string | null>(initialTicketId);
  const [snapshot, setSnapshot] = useState<TicketSnapshot | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [run, dispatch] = useReducer(runReducer, undefined, createInitialRunState);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(Boolean(initialTicketId || autoCreate));
  const [failedAction, setFailedAction] = useState<FailedAction | null>(null);
  const [actionPending, setActionPending] = useState(false);
  const ticketIdRef = useRef<string | null>(initialTicketId);
  const generationRef = useRef(0);
  const creationRef = useRef<Promise<string> | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const snapshotRef = useRef<TicketSnapshot | null>(null);
  const snapshotSeqRef = useRef(0);
  const reloadInFlightRef = useRef<Promise<void> | null>(null);
  const actionSequenceRef = useRef(0);
  const actionInFlightRef = useRef(false);

  const applySnapshot = useCallback((next: TicketSnapshot) => {
    snapshotSeqRef.current += 1;
    snapshotRef.current = next;
    setSnapshot(next);
    setMessages(next.messages);
    dispatch({ name: "snapshot", data: { snapshot: next } });
  }, []);

  const create = useCallback(async (): Promise<string> => {
    if (creationRef.current) {
      return creationRef.current;
    }
    const pending = (async () => {
      abortRef.current?.abort();
      generationRef.current += 1;
      actionSequenceRef.current += 1;
      actionInFlightRef.current = false;
      setActionPending(false);
      const generation = generationRef.current;
      ticketIdRef.current = null;
      snapshotRef.current = null;
      setTicketId(null);
      setSnapshot(null);
      setMessages([]);
      setDraft("");
      setError(null);
      setFailedAction(null);
      dispatch({ name: "reset" });
      setLoading(true);
      try {
        const next = await apiCreateTicket();
        if (generationRef.current !== generation) {
          return ticketIdRef.current ?? next.ticket.id;
        }
        ticketIdRef.current = next.ticket.id;
        setTicketId(next.ticket.id);
        setFailedAction(null);
        applySnapshot(next);
        return next.ticket.id;
      } catch (reason) {
        if (generationRef.current === generation) {
          setError(errorMessage(reason));
          setFailedAction({ kind: "create" });
        }
        throw reason;
      } finally {
        if (generationRef.current === generation) {
          setLoading(false);
        }
      }
    })();
    creationRef.current = pending;
    try {
      return await pending;
    } finally {
      creationRef.current = null;
    }
  }, [applySnapshot]);

  const reload = useCallback(
    (options?: ReloadOptions): Promise<void> => {
      if (reloadInFlightRef.current) {
        return reloadInFlightRef.current;
      }
      const promise = (async (): Promise<void> => {
        const id = ticketIdRef.current;
        if (!id) {
          return;
        }
        const generation = generationRef.current;
        const seqAtStart = snapshotSeqRef.current;
        // Loading starts true for initial loads; manual reloads keep current
        // content visible instead of flashing the full-page loader.
        try {
          const next = await getTicket(id);
          if (
            generationRef.current === generation &&
            ticketIdRef.current === id &&
            snapshotSeqRef.current === seqAtStart
          ) {
            if (next.ticket.id !== id) {
              throw invalidSnapshotError();
            }
            applySnapshot(next);
          }
        } catch (reason) {
          if (
            autoCreate &&
            snapshotRef.current === null &&
            isMissingTicketError(reason)
          ) {
            // A stale ticket link (for example after the demo API restarted)
            // starts a fresh conversation instead of stranding the customer.
            void create().catch(() => undefined);
            return;
          }
          if (!options?.silent && generationRef.current === generation) {
            setError(errorMessage(reason));
          }
        } finally {
          if (!options?.silent && generationRef.current === generation) {
            setLoading(false);
          }
        }
      })();
      reloadInFlightRef.current = promise;
      void promise.finally(() => {
        if (reloadInFlightRef.current === promise) {
          reloadInFlightRef.current = null;
        }
      });
      return promise;
    },
    [applySnapshot, autoCreate, create],
  );

  useEffect(() => {
    if (initialTicketId) {
      void reload();
    } else if (autoCreate) {
      void create().catch(() => undefined);
    }
  }, [autoCreate, create, initialTicketId, reload]);

  useEffect(() => () => {
    abortRef.current?.abort();
  }, []);

  const sendMessage = useCallback(async (text?: string): Promise<void> => {
    const id = ticketIdRef.current;
    const content = (text ?? draft).trim();
    if (!id || !content || run.status === "running") {
      return;
    }
    const generation = generationRef.current;
    const optimisticId = `local-${crypto.randomUUID()}`;
    const localRunId = crypto.randomUUID();
    const controller = new AbortController();
    abortRef.current?.abort();
    abortRef.current = controller;
    setDraft("");
    setError(null);
    setMessages((current) => [
      ...current,
      { id: optimisticId, role: "user", content },
    ]);
    dispatch({
      name: "run_started",
      data: { ticketId: id, runId: localRunId },
    });

    let failedEvent = false;
    let snapshotContainsSubmitted = false;
    const isCurrent = () => generationRef.current === generation
      && ticketIdRef.current === id
      && abortRef.current === controller;
    const restoreDraft = () => {
      if (!isCurrent()) {
        return;
      }
      setMessages((current) => current.filter((message) => message.id !== optimisticId));
      setDraft(content);
    };

    try {
      await apiSendMessage(
        id,
        content,
        (event) => {
          if (!isCurrent()) {
            return;
          }
          if (event.name === "snapshot") {
            if (event.data.snapshot.ticket.id !== id) {
              throw invalidSnapshotError();
            }
            snapshotContainsSubmitted = event.data.snapshot.messages.some(
              (message) => message.role === "user" && message.content === content,
            );
            applySnapshot(event.data.snapshot);
            return;
          }
          if (event.name === "run_failed") {
            failedEvent = true;
            setError(event.data.message);
          }
          dispatch(event);
        },
        controller.signal,
      );
      if (isCurrent() && failedEvent) {
        if (snapshotContainsSubmitted) {
          await reload({ silent: true });
          setFailedAction(null);
        } else {
          restoreDraft();
          setFailedAction({ kind: "send", text: content });
        }
      }
    } catch (reason) {
      if (isAbortError(reason) || !isCurrent()) {
        return;
      }
      const message = errorMessage(reason);
      if (snapshotContainsSubmitted) {
        await reload({ silent: true });
        setFailedAction(null);
      } else {
        restoreDraft();
        setFailedAction({ kind: "send", text: content });
      }
      setError(message);
      dispatch({
        name: "run_failed",
        data: {
          ticketId: id,
          runId: localRunId,
          code: "stream_failed",
          message,
          stage: null,
        },
      });
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
    }
  }, [applySnapshot, draft, reload, run.status]);

  const perform = useCallback(
    async (
      action: (id: string) => Promise<TicketSnapshot>,
      options?: PerformOptions,
    ): Promise<void> => {
      const id = ticketIdRef.current;
      if (!id || actionInFlightRef.current) {
        return;
      }
      const generation = generationRef.current;
      const sequence = ++actionSequenceRef.current;
      actionInFlightRef.current = true;
      setActionPending(true);
      setError(null);
      setFailedAction(null);
      const isCurrent = () =>
        generationRef.current === generation &&
        ticketIdRef.current === id &&
        sequence === actionSequenceRef.current;
      try {
        const next = await action(id);
        if (!isCurrent()) {
          return;
        }
        if (next.ticket.id !== id) {
          throw invalidSnapshotError();
        }
        applySnapshot(next);
      } catch (reason) {
        if (!isCurrent()) {
          return;
        }
        await reload({ silent: true });
        if (!isCurrent()) {
          return;
        }
        const reconciled = snapshotRef.current;
        if (
          reconciled !== null &&
          reconciled.ticket.id === id &&
          options?.committed?.(reconciled) === true
        ) {
          setError(null);
          setFailedAction(null);
          return;
        }
        if (!options?.localError) {
          setError(errorMessage(reason));
        }
        setFailedAction({ kind: "perform", action, committed: options?.committed });
        throw reason;
      } finally {
        if (sequence === actionSequenceRef.current) {
          actionInFlightRef.current = false;
          setActionPending(false);
        }
      }
    },
    [applySnapshot, reload],
  );

  const resolve = useCallback(
    () => perform(resolveTicket, { committed: (snapshot) => snapshot.ticket.isResolved }),
    [perform],
  );
  const submitFeedback = useCallback(
    (rating: FeedbackRating, comment?: string) =>
      perform((id) => apiSubmitFeedback(id, rating, comment), {
        committed: (snapshot) => snapshot.ticket.feedbackSubmitted,
      }),
    [perform],
  );
  const escalate = useCallback(
    () =>
      perform(escalateTicket, {
        committed: (snapshot) => snapshot.orchestration.awaitingReview,
      }),
    [perform],
  );
  const saveSupervisorNotes = useCallback(
    (notes: string) =>
      perform((id) => saveNotes(id, notes), {
        committed: (snapshot) => snapshot.orchestration.supervisorNotes === notes,
        localError: true,
      }),
    [perform],
  );
  const review = useCallback(
    (approved: boolean, comment: string) =>
      perform((id) => reviewTicket(id, approved, comment), {
        committed: (snapshot) => !snapshot.orchestration.awaitingReview,
        localError: true,
      }),
    [perform],
  );

  const retry = useCallback(async (): Promise<void> => {
    const failed = failedAction;
    if (!failed) {
      return;
    }
    setFailedAction(null);
    if (failed.kind === "create") {
      await create();
    } else if (failed.kind === "send") {
      await sendMessage(failed.text);
    } else {
      await perform(failed.action, { committed: failed.committed });
    }
  }, [create, failedAction, perform, sendMessage]);

  return {
    ticketId,
    snapshot,
    messages,
    draft,
    setDraft,
    run,
    error,
    loading,
    actionPending,
    canRetry: failedAction !== null,
    retry,
    create,
    reload,
    sendMessage,
    resolve,
    submitFeedback,
    escalate,
    saveNotes: saveSupervisorNotes,
    review,
  };
}
