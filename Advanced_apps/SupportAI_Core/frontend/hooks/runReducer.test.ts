import { describe, expect, it } from "vitest";

import { createInitialRunState, runReducer } from "./runReducer";

describe("runReducer", () => {
  it("tracks node transitions and token deltas without duplicating text", () => {
    let state = runReducer(createInitialRunState(), {
      name: "run_started",
      data: { ticketId: "ticket-1", runId: "run-1" },
    });
    state = runReducer(state, {
      name: "node",
      data: {
        node: "triage",
        status: "complete",
        label: "Intent: technical_issue",
        nextNode: "technical",
      },
    });
    state = runReducer(state, {
      name: "node",
      data: {
        node: "technical",
        status: "active",
        label: "Technical specialist",
        nextNode: null,
      },
    });
    state = runReducer(state, { name: "token", data: { delta: "Hello" } });
    state = runReducer(state, { name: "token", data: { delta: " there" } });

    expect(state.status).toBe("running");
    expect(state.activeNode).toBe("technical");
    expect(state.nodeStates.triage).toBe("complete");
    expect(state.nodeStates.technical).toBe("active");
    expect(state.draftAnswer).toBe("Hello there");
  });

  it("uses one fallback message and clears streaming text on snapshots", () => {
    const message = { id: "ai-1", role: "assistant" as const, content: "Fallback answer" };
    let state = runReducer(createInitialRunState(), {
      name: "run_started",
      data: { ticketId: "ticket-1", runId: "run-1" },
    });
    state = runReducer(state, { name: "message", data: { message } });
    expect(state.draftAnswer).toBe("Fallback answer");

    state = runReducer(state, {
      name: "snapshot",
      data: { snapshot: {} as never },
    });
    expect(state.draftAnswer).toBe("");
  });

  it("preserves partial text on failure and clears it on completion", () => {
    let state = runReducer(createInitialRunState(), {
      name: "run_started",
      data: { ticketId: "ticket-1", runId: "run-1" },
    });
    state = runReducer(state, { name: "token", data: { delta: "Partial" } });
    state = runReducer(state, {
      name: "run_failed",
      data: {
        ticketId: "ticket-1",
        runId: "run-1",
        code: "graph_run_failed",
        message: "The support agent could not complete this run.",
        stage: "technical",
      },
    });

    expect(state.status).toBe("error");
    expect(state.draftAnswer).toBe("Partial");
    expect(state.error).toBe("The support agent could not complete this run.");
    expect(state.nodeStates.technical).toBe("error");

    state = runReducer(state, {
      name: "run_completed",
      data: {
        ticketId: "ticket-1",
        runId: "run-1",
        status: "complete",
        answer: "Partial",
      },
    });
    expect(state.status).toBe("complete");
    expect(state.draftAnswer).toBe("");
    expect(state.error).toBeNull();
  });
});
