import { act, render, renderHook, screen, waitFor } from "@testing-library/react";
import { StrictMode, type PropsWithChildren } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import * as api from "@/lib/api";
import type { SupportStreamEvent } from "@/lib/ticket";
import { makeMessages, makeSnapshot, TEST_TICKET_ID } from "@/tests/fixtures";

import { useTicketController } from "./useTicketController";

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return {
    ...actual,
    createTicket: vi.fn(),
    getTicket: vi.fn(),
    sendMessage: vi.fn(),
    resolveTicket: vi.fn(),
    submitFeedback: vi.fn(),
    escalateTicket: vi.fn(),
    saveNotes: vi.fn(),
    reviewTicket: vi.fn(),
    getRawState: vi.fn(),
  };
});

const secondTicketId = "22222222-2222-4222-8222-222222222222";

function StrictWrapper({ children }: PropsWithChildren) {
  return <StrictMode>{children}</StrictMode>;
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(api.createTicket).mockResolvedValue(makeSnapshot());
  vi.mocked(api.getTicket).mockResolvedValue(makeSnapshot());
});

describe("useTicketController", () => {
  it("creates exactly one ticket under React StrictMode", async () => {
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: null, autoCreate: true }),
      { wrapper: StrictWrapper },
    );

    await waitFor(() => expect(result.current.ticketId).toBe(TEST_TICKET_ID));

    expect(api.createTicket).toHaveBeenCalledTimes(1);
    expect(result.current.snapshot?.ticket.id).toBe(TEST_TICKET_ID);
    expect(result.current.loading).toBe(false);
  });

  it("loads the URL ticket and refreshes its authoritative snapshot", async () => {
    vi.mocked(api.getTicket).mockResolvedValue(
      makeSnapshot({ messages: makeMessages(2) }),
    );
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );

    await waitFor(() => expect(result.current.messages).toHaveLength(2));
    await act(() => result.current.reload());

    expect(api.getTicket).toHaveBeenCalledWith(TEST_TICKET_ID);
    expect(api.createTicket).not.toHaveBeenCalled();
    expect(result.current.messages).toHaveLength(2);
  });

  it("recovers a missing URL ticket by creating a fresh conversation", async () => {
    vi.mocked(api.getTicket).mockRejectedValue(
      new api.ApiClientError(404, "unknown_ticket", "Ticket not found."),
    );
    vi.mocked(api.createTicket).mockResolvedValue(
      makeSnapshot({ id: secondTicketId }),
    );
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: true }),
      { wrapper: StrictWrapper },
    );

    await waitFor(() => expect(result.current.ticketId).toBe(secondTicketId));

    expect(api.getTicket).toHaveBeenCalledWith(TEST_TICKET_ID);
    expect(api.createTicket).toHaveBeenCalledTimes(1);
    expect(result.current.snapshot?.ticket.id).toBe(secondTicketId);
    expect(result.current.error).toBeNull();
    expect(result.current.canRetry).toBe(false);
    expect(result.current.loading).toBe(false);
  });

  it("keeps the real error when loading a URL ticket fails for a non-404 reason", async () => {
    vi.mocked(api.getTicket).mockRejectedValue(
      new api.ApiClientError(503, "unavailable", "Support service is unavailable."),
    );
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: true }),
    );

    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.error).toBe("Support service is unavailable.");
    expect(api.createTicket).not.toHaveBeenCalled();
    expect(result.current.ticketId).toBe(TEST_TICKET_ID);
  });

  it("does not auto-create a replacement when autoCreate is disabled", async () => {
    vi.mocked(api.getTicket).mockRejectedValue(
      new api.ApiClientError(404, "unknown_ticket", "Ticket not found."),
    );
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );

    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.error).toBe("Ticket not found.");
    expect(api.createTicket).not.toHaveBeenCalled();
    expect(result.current.ticketId).toBe(TEST_TICKET_ID);
  });

  it("adds an optimistic user message and replaces it with the final snapshot", async () => {
    let onEvent: ((event: SupportStreamEvent) => void) | undefined;
    vi.mocked(api.sendMessage).mockImplementation((_id, _message, callback) => {
      onEvent = callback;
      return Promise.resolve();
    });
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => result.current.setDraft("Checkout fails"));
    act(() => void result.current.sendMessage());

    expect(result.current.messages.at(-1)).toMatchObject({
      role: "user",
      content: "Checkout fails",
    });
    const finalMessages = makeMessages(2);
    act(() => {
      onEvent?.({
        name: "snapshot",
        data: { snapshot: makeSnapshot({ messages: finalMessages }) },
      });
    });

    expect(result.current.messages).toEqual(finalMessages);
    expect(result.current.messages.filter((message) => message.content === "Checkout fails")).toHaveLength(0);
  });

  it("restores the draft and removes the optimistic message after a stream failure", async () => {
    vi.mocked(api.sendMessage).mockRejectedValue(
      new api.ApiClientError(500, "unavailable", "The support service is unavailable."),
    );
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => result.current.setDraft("Keep this draft"));
    await act(() => result.current.sendMessage());

    expect(result.current.draft).toBe("Keep this draft");
    expect(result.current.messages).toEqual([]);
    expect(result.current.error).toBe("The support service is unavailable.");
    expect(result.current.run.status).toBe("error");
  });

  it("ignores late events after creating a new conversation", async () => {
    let onEvent: ((event: SupportStreamEvent) => void) | undefined;
    vi.mocked(api.sendMessage).mockImplementation((_id, _message, callback) => {
      onEvent = callback;
      return new Promise<void>(() => undefined);
    });
    vi.mocked(api.createTicket)
      .mockResolvedValueOnce(makeSnapshot())
      .mockResolvedValueOnce(makeSnapshot({ id: secondTicketId }));
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: null, autoCreate: true }),
      { wrapper: StrictWrapper },
    );
    await waitFor(() => expect(result.current.ticketId).toBe(TEST_TICKET_ID));
    act(() => void result.current.sendMessage("First ticket message"));

    await act(() => result.current.create());
    act(() => {
      onEvent?.({ name: "token", data: { delta: "Late answer" } });
    });

    expect(result.current.ticketId).toBe(secondTicketId);
    expect(result.current.messages).toEqual([]);
    expect(result.current.run.draftAnswer).toBe("");
    expect(result.current.run.status).toBe("idle");
  });

  it("ignores an old lifecycle action that completes after a new conversation", async () => {
    const pendingResolve = deferred<ReturnType<typeof makeSnapshot>>();
    vi.mocked(api.resolveTicket).mockReturnValue(pendingResolve.promise);
    vi.mocked(api.createTicket).mockResolvedValue(makeSnapshot({ id: secondTicketId }));
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => void result.current.resolve());
    await act(() => result.current.create());
    await act(async () => {
      pendingResolve.resolve(makeSnapshot({ messages: makeMessages(4) }));
      await pendingResolve.promise;
    });

    expect(result.current.ticketId).toBe(secondTicketId);
    expect(result.current.snapshot?.ticket.id).toBe(secondTicketId);
    expect(result.current.messages).toEqual([]);
  });

  it("ignores an old stream failure after a new conversation", async () => {
    const pendingStream = deferred<void>();
    vi.mocked(api.sendMessage).mockReturnValue(pendingStream.promise);
    vi.mocked(api.createTicket).mockResolvedValue(makeSnapshot({ id: secondTicketId }));
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => void result.current.sendMessage("Old draft"));
    await act(() => result.current.create());
    await act(async () => {
      pendingStream.reject(new api.ApiClientError(500, "failed", "Old request failed"));
      await Promise.resolve();
    });

    expect(result.current.draft).toBe("");
    expect(result.current.error).toBeNull();
    expect(result.current.run.status).toBe("idle");
    expect(result.current.messages).toEqual([]);
  });

  it("clears all ticket state when the URL ticket disappears", async () => {
    vi.mocked(api.getTicket).mockResolvedValue(makeSnapshot({ messages: makeMessages(2) }));
    function Probe({ id }: { id: string | null }) {
      const current = useTicketController({ initialTicketId: id, autoCreate: false });
      return (
        <output data-testid="controller-state">
          {JSON.stringify({
            ticketId: current.ticketId,
            snapshot: current.snapshot,
            messages: current.messages,
            loading: current.loading,
          })}
        </output>
      );
    }
    const { rerender } = render(<Probe key={TEST_TICKET_ID} id={TEST_TICKET_ID} />);
    await waitFor(() => expect(screen.getByTestId("controller-state")).toHaveTextContent("Question 0"));

    rerender(<Probe key="no-ticket" id={null} />);

    expect(screen.getByTestId("controller-state")).toHaveTextContent(
      JSON.stringify({ ticketId: null, snapshot: null, messages: [], loading: false }),
    );
  });

  it("rejects a lifecycle snapshot for a different ticket", async () => {
    vi.mocked(api.resolveTicket).mockResolvedValue(makeSnapshot({ id: secondTicketId }));
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    await act(async () => {
      await expect(result.current.resolve()).rejects.toThrow("invalid ticket snapshot");
    });

    expect(result.current.ticketId).toBe(TEST_TICKET_ID);
    expect(result.current.snapshot?.ticket.id).toBe(TEST_TICKET_ID);
    expect(result.current.error).toBe("The support service returned an invalid ticket snapshot.");
  });

  it("aborts the active stream when its view unmounts", async () => {
    let signal: AbortSignal | undefined;
    vi.mocked(api.sendMessage).mockImplementation((_id, _message, _callback, streamSignal) => {
      signal = streamSignal;
      return new Promise<void>(() => undefined);
    });
    const { result, unmount } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => void result.current.sendMessage("Navigate away"));
    unmount();

    expect(signal?.aborted).toBe(true);
  });

  it("retries ticket creation after an initial creation failure", async () => {
    vi.mocked(api.createTicket)
      .mockRejectedValueOnce(new Error("Network failed"))
      .mockResolvedValue(makeSnapshot());
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: null, autoCreate: true }),
      { wrapper: StrictWrapper },
    );

    await waitFor(() => expect(result.current.error).toBe("Network failed"));
    expect(result.current.canRetry).toBe(true);

    await act(() => result.current.retry());

    expect(api.createTicket).toHaveBeenCalledTimes(2);
    expect(result.current.ticketId).toBe(TEST_TICKET_ID);
    expect(result.current.canRetry).toBe(false);
  });

  it("does not restore a prompt already present in an authoritative snapshot", async () => {
    const finalMessages = [
      { id: "user-1", role: "user" as const, content: "Checkout fails" },
      { id: "ai-1", role: "assistant" as const, content: "I can help with that." },
    ];
    const finalSnapshot = makeSnapshot({ messages: finalMessages });
    vi.mocked(api.getTicket)
      .mockResolvedValueOnce(makeSnapshot())
      .mockResolvedValue(finalSnapshot);
    vi.mocked(api.sendMessage).mockImplementation((_id, _message, callback) => {
      callback({ name: "snapshot", data: { snapshot: finalSnapshot } });
      return Promise.reject(
        new api.ApiClientError(500, "truncated_event", "The support stream ended unexpectedly."),
      );
    });
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => result.current.setDraft("Checkout fails"));
    await act(() => result.current.sendMessage());

    expect(result.current.draft).toBe("");
    expect(result.current.messages).toEqual(finalMessages);
    expect(api.getTicket).toHaveBeenCalledTimes(2);
    expect(result.current.canRetry).toBe(false);
  });

  it("reloads after a lost feedback response and does not offer duplicate retry", async () => {
    vi.mocked(api.getTicket)
      .mockResolvedValueOnce(makeSnapshot())
      .mockResolvedValue(
        makeSnapshot({ ticket: { feedbackSubmitted: true } }),
      );
    vi.mocked(api.submitFeedback).mockRejectedValue(new TypeError("Failed to fetch"));
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    await act(() => result.current.submitFeedback("thumbs_up"));

    expect(api.getTicket).toHaveBeenCalledTimes(2);
    expect(result.current.snapshot?.ticket.feedbackSubmitted).toBe(true);
    expect(result.current.error).toBeNull();
    expect(result.current.canRetry).toBe(false);
  });

  it("retries a non-committed lifecycle action after reloading", async () => {
    vi.mocked(api.saveNotes)
      .mockRejectedValueOnce(new TypeError("Failed to fetch"))
      .mockResolvedValue(
        makeSnapshot({ orchestration: { supervisorNotes: "Check receipt" } }),
      );
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    await act(async () => {
      await expect(result.current.saveNotes("Check receipt")).rejects.toThrow("Failed to fetch");
    });
    expect(result.current.canRetry).toBe(true);
    expect(result.current.error).toBeNull();

    await act(() => result.current.retry());

    expect(api.saveNotes).toHaveBeenCalledTimes(2);
    expect(result.current.snapshot?.orchestration.supervisorNotes).toBe("Check receipt");
    expect(result.current.canRetry).toBe(false);
  });

  it("does not offer duplicate retry when a retried action commits but its response is lost", async () => {
    vi.mocked(api.getTicket)
      .mockResolvedValueOnce(makeSnapshot())
      .mockResolvedValueOnce(makeSnapshot())
      .mockResolvedValue(makeSnapshot({ ticket: { feedbackSubmitted: true } }));
    vi.mocked(api.submitFeedback).mockRejectedValue(new TypeError("Failed to fetch"));
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    await act(async () => {
      await expect(result.current.submitFeedback("thumbs_up")).rejects.toThrow("Failed to fetch");
    });
    expect(result.current.canRetry).toBe(true);

    await act(() => result.current.retry());

    expect(api.submitFeedback).toHaveBeenCalledTimes(2);
    expect(result.current.snapshot?.ticket.feedbackSubmitted).toBe(true);
    expect(result.current.error).toBeNull();
    expect(result.current.canRetry).toBe(false);
  });

  it("does not let a slow reload overwrite a newer snapshot", async () => {
    const pendingGet = deferred<ReturnType<typeof makeSnapshot>>();
    vi.mocked(api.getTicket)
      .mockResolvedValueOnce(makeSnapshot())
      .mockReturnValueOnce(pendingGet.promise);
    vi.mocked(api.resolveTicket).mockResolvedValue(
      makeSnapshot({ ticket: { isResolved: true, status: "resolved" } }),
    );
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    let reloadPromise!: Promise<void>;
    act(() => {
      reloadPromise = result.current.reload();
    });
    await act(() => result.current.resolve());
    expect(result.current.snapshot?.ticket.isResolved).toBe(true);

    await act(async () => {
      pendingGet.resolve(makeSnapshot());
      await reloadPromise;
    });

    expect(result.current.snapshot?.ticket.isResolved).toBe(true);
  });

  it("deduplicates overlapping reloads", async () => {
    const pendingGet = deferred<ReturnType<typeof makeSnapshot>>();
    vi.mocked(api.getTicket)
      .mockResolvedValueOnce(makeSnapshot())
      .mockReturnValueOnce(pendingGet.promise);
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    let first!: Promise<void>;
    let second!: Promise<void>;
    act(() => {
      first = result.current.reload();
      second = result.current.reload();
    });
    expect(api.getTicket).toHaveBeenCalledTimes(2);

    await act(async () => {
      pendingGet.resolve(makeSnapshot());
      await Promise.all([first, second]);
    });
    expect(api.getTicket).toHaveBeenCalledTimes(2);
  });

  it("does not start a second lifecycle action while one is pending", async () => {
    const pendingNotes = deferred<ReturnType<typeof makeSnapshot>>();
    vi.mocked(api.saveNotes).mockReturnValue(pendingNotes.promise);
    const { result } = renderHook(
      () => useTicketController({ initialTicketId: TEST_TICKET_ID, autoCreate: false }),
    );
    await waitFor(() => expect(result.current.loading).toBe(false));

    act(() => void result.current.saveNotes("First notes"));
    expect(result.current.actionPending).toBe(true);
    act(() => void result.current.saveNotes("Second notes"));
    expect(api.saveNotes).toHaveBeenCalledTimes(1);
    expect(api.saveNotes).toHaveBeenCalledWith(TEST_TICKET_ID, "First notes");

    await act(async () => {
      pendingNotes.resolve(
        makeSnapshot({ orchestration: { supervisorNotes: "First notes" } }),
      );
      await pendingNotes.promise;
    });

    expect(result.current.snapshot?.orchestration.supervisorNotes).toBe("First notes");
    expect(result.current.actionPending).toBe(false);
  });
});
