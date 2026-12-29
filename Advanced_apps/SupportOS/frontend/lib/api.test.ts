import { afterEach, describe, expect, it, vi } from "vitest";

import {
  ApiClientError,
  SUPERVISOR_TOKEN_STORAGE_KEY,
  createTicket,
  escalateTicket,
  getRawState,
  getStoredSupervisorToken,
  getTicket,
  resolveTicket,
  reviewTicket,
  saveNotes,
  sendMessage,
  storeSupervisorToken,
  submitFeedback,
  verifySupervisorToken,
} from "./api";
import type { TicketSnapshot } from "./ticket";

const ticketId = "11111111-1111-4111-8111-111111111111";

function snapshot(): TicketSnapshot {
  return {
    ticket: {
      id: ticketId,
      shortId: "11111111",
      status: "active",
      isResolved: false,
      feedbackSubmitted: false,
      createdAt: "2026-12-01T00:00:00+00:00",
    },
    messages: [],
    intelligence: {
      intent: null,
      priority: null,
      sentiment: null,
      refundAmount: null,
      issueDescription: null,
    },
    orchestration: {
      next: [],
      awaitingReview: false,
      escalationNotes: null,
      supervisorNotes: null,
    },
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
  window.sessionStorage.clear();
  window.localStorage.clear();
});

describe("API client", () => {
  it("creates and fetches tickets with the expected HTTP contract", async () => {
    const fetchMock = vi.fn().mockImplementation(() => jsonResponse(snapshot()));
    vi.stubGlobal("fetch", fetchMock);

    await expect(createTicket()).resolves.toEqual(snapshot());
    await expect(getTicket(ticketId)).resolves.toEqual(snapshot());

    expect(fetchMock.mock.calls[0][0]).toBe("http://localhost:8000/api/tickets");
    expect(fetchMock.mock.calls[0][1]).toMatchObject({
      method: "POST",
      headers: { "Content-Type": "application/json" },
    });
    expect(fetchMock.mock.calls[1][0]).toBe(
      `http://localhost:8000/api/tickets/${ticketId}`,
    );
    expect(fetchMock.mock.calls[1][1]).toMatchObject({ method: "GET" });
  });

  it("posts and parses a message stream", async () => {
    const response = new Response(
      'event: token\ndata: {"delta":"Hello"}\n\n' +
        `event: run_completed\ndata: {"ticketId":"${ticketId}","runId":"run-1","status":"complete","answer":"Hello"}\n\n`,
    );
    const fetchMock = vi.fn().mockResolvedValue(response);
    vi.stubGlobal("fetch", fetchMock);
    const onEvent = vi.fn();
    const signal = new AbortController().signal;

    await sendMessage(ticketId, "Hello", onEvent, signal);

    expect(fetchMock).toHaveBeenCalledWith(
      `http://localhost:8000/api/tickets/${ticketId}/messages`,
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ message: "Hello" }),
        signal,
      }),
    );
    expect(onEvent).toHaveBeenNthCalledWith(1, {
      name: "token",
      data: { delta: "Hello" },
    });
    expect(onEvent).toHaveBeenCalledTimes(2);
  });

  it("uses the lifecycle and oversight payloads", async () => {
    const fetchMock = vi.fn().mockImplementation(() => jsonResponse(snapshot()));
    vi.stubGlobal("fetch", fetchMock);

    await resolveTicket(ticketId);
    await submitFeedback(ticketId, "thumbs_down", "Too slow");
    await escalateTicket(ticketId);
    await saveNotes(ticketId, "Check receipt");
    await reviewTicket(ticketId, true, "Verified");

    const expected = [
      ["resolve", undefined],
      ["feedback", { rating: "thumbs_down", comment: "Too slow" }],
      ["escalate", undefined],
      ["supervisor-notes", { notes: "Check receipt" }],
      ["review", { approved: true, comment: "Verified" }],
    ];
    expected.forEach(([path, body], index) => {
      expect(fetchMock.mock.calls[index][0]).toBe(
        `http://localhost:8000/api/tickets/${ticketId}/${path}`,
      );
      expect(fetchMock.mock.calls[index][1]).toMatchObject({
        method: "POST",
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
      });
    });
  });

  it("returns raw state through the separate endpoint", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ intent: "refund" }));
    vi.stubGlobal("fetch", fetchMock);

    await expect(getRawState(ticketId)).resolves.toEqual({ intent: "refund" });

    expect(fetchMock.mock.calls[0][0]).toBe(
      `http://localhost:8000/api/tickets/${ticketId}/raw-state`,
    );
  });

  it("maps API errors to safe typed errors", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        jsonResponse(
          { error: { code: "ticket_resolved", message: "Already resolved." } },
          409,
        ),
      ),
    );

    const promise = resolveTicket(ticketId);

    await expect(promise).rejects.toMatchObject({
      name: "ApiClientError",
      status: 409,
      code: "ticket_resolved",
      message: "Already resolved.",
    });
    await expect(promise).rejects.toBeInstanceOf(ApiClientError);
  });

  it("sends the stored supervisor bearer token only on supervisor calls", async () => {
    storeSupervisorToken("stored-token");

    expect(SUPERVISOR_TOKEN_STORAGE_KEY).toBe("supportos.supervisorToken");
    expect(getStoredSupervisorToken()).toBe("stored-token");
    expect(window.sessionStorage.getItem(SUPERVISOR_TOKEN_STORAGE_KEY)).toBe(
      "stored-token",
    );
    expect(window.localStorage.getItem(SUPERVISOR_TOKEN_STORAGE_KEY)).toBeNull();

    const fetchMock = vi.fn().mockImplementation(() => jsonResponse(snapshot()));
    vi.stubGlobal("fetch", fetchMock);

    await createTicket();
    await getTicket(ticketId);
    await resolveTicket(ticketId);
    await submitFeedback(ticketId, "thumbs_up");
    await escalateTicket(ticketId);
    await saveNotes(ticketId, "Check receipt");
    await reviewTicket(ticketId, true, "Verified");
    await getRawState(ticketId);

    for (const index of [0, 1, 2, 3, 4]) {
      const headers = (fetchMock.mock.calls[index][1]?.headers ?? {}) as Record<
        string,
        string
      >;
      expect(headers).not.toHaveProperty("Authorization");
    }
    for (const index of [5, 6, 7]) {
      expect(fetchMock.mock.calls[index][1].headers).toMatchObject({
        Authorization: "Bearer stored-token",
      });
    }
    for (const call of fetchMock.mock.calls) {
      expect(call[0]).not.toContain("stored-token");
    }
    expect(window.localStorage.getItem(SUPERVISOR_TOKEN_STORAGE_KEY)).toBeNull();
  });

  it("verifies a candidate supervisor token without replacing the stored one", async () => {
    storeSupervisorToken("stored-token");
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ intent: "refund" }));
    vi.stubGlobal("fetch", fetchMock);

    await expect(
      verifySupervisorToken(ticketId, "candidate-token"),
    ).resolves.toEqual({ intent: "refund" });

    expect(fetchMock).toHaveBeenCalledWith(
      `http://localhost:8000/api/tickets/${ticketId}/raw-state`,
      expect.objectContaining({
        method: "GET",
        headers: { Authorization: "Bearer candidate-token" },
      }),
    );
    expect(getStoredSupervisorToken()).toBe("stored-token");
  });

  it("requires a readable stream for message runs", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null)));

    await expect(sendMessage(ticketId, "Hello", vi.fn())).rejects.toMatchObject({
      name: "ApiClientError",
      code: "missing_stream",
    });
  });
});
