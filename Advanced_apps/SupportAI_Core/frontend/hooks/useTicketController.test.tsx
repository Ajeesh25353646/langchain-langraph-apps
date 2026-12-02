import { act, renderHook, waitFor } from "@testing-library/react";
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
});
