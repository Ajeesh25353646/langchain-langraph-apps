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
  const ticketIdRef = useRef<string | null>(initialTicketId);
  const generationRef = useRef(0);
  const creationRef = useRef<Promise<string> | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const applySnapshot = useCallback((next: TicketSnapshot) => {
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
      const generation = generationRef.current;
      ticketIdRef.current = null;
      setTicketId(null);
      setSnapshot(null);
      setMessages([]);
      setDraft("");
      setError(null);
      dispatch({ name: "reset" });
      setLoading(true);
      try {
        const next = await apiCreateTicket();
        if (generationRef.current !== generation) {
          return ticketIdRef.current ?? next.ticket.id;
        }
        ticketIdRef.current = next.ticket.id;
        setTicketId(next.ticket.id);
        applySnapshot(next);
        return next.ticket.id;
      } catch (reason) {
        if (generationRef.current === generation) {
          setError(errorMessage(reason));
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

  const reload = useCallback(async (): Promise<void> => {
    const id = ticketIdRef.current;
    if (!id) {
      setLoading(false);
      return;
    }
    const generation = generationRef.current;
    setLoading(true);
    try {
      const next = await getTicket(id);
      if (generationRef.current === generation && ticketIdRef.current === id) {
        if (next.ticket.id !== id) {
          throw invalidSnapshotError();
        }
        applySnapshot(next);
      }
    } catch (reason) {
      if (generationRef.current === generation) {
        setError(errorMessage(reason));
      }
    } finally {
      if (generationRef.current === generation) {
        setLoading(false);
      }
    }
  }, [applySnapshot]);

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
        restoreDraft();
      }
    } catch (reason) {
      if (isAbortError(reason) || !isCurrent()) {
        return;
      }
      const message = errorMessage(reason);
      restoreDraft();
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
  }, [applySnapshot, draft, run.status]);

  const perform = useCallback(
    async (action: (id: string) => Promise<TicketSnapshot>): Promise<void> => {
      const id = ticketIdRef.current;
      if (!id) {
        return;
      }
      const generation = generationRef.current;
      setError(null);
      try {
        const next = await action(id);
        if (generationRef.current !== generation || ticketIdRef.current !== id) {
          return;
        }
        if (next.ticket.id !== id) {
          throw invalidSnapshotError();
        }
        applySnapshot(next);
      } catch (reason) {
        if (generationRef.current === generation && ticketIdRef.current === id) {
          setError(errorMessage(reason));
        }
        throw reason;
      }
    },
    [applySnapshot],
  );

  const resolve = useCallback(
    () => perform(resolveTicket),
    [perform],
  );
  const submitFeedback = useCallback(
    (rating: FeedbackRating, comment?: string) =>
      perform((id) => apiSubmitFeedback(id, rating, comment)),
    [perform],
  );
  const escalate = useCallback(
    () => perform(escalateTicket),
    [perform],
  );
  const saveSupervisorNotes = useCallback(
    (notes: string) => perform((id) => saveNotes(id, notes)),
    [perform],
  );
  const review = useCallback(
    (approved: boolean, comment: string) =>
      perform((id) => reviewTicket(id, approved, comment)),
    [perform],
  );

  return {
    ticketId,
    snapshot,
    messages,
    draft,
    setDraft,
    run,
    error,
    loading,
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
