import { describe, expect, it } from "vitest";

import { makeMessages, makeSnapshot } from "@/tests/fixtures";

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
      data: { snapshot: makeSnapshot() },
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

  it("keeps an interrupted run paused at human review", () => {
    let state = runReducer(createInitialRunState(), {
      name: "run_started",
      data: { ticketId: "ticket-1", runId: "run-1" },
    });
    state = runReducer(state, {
      name: "node",
      data: {
        node: "human_review",
        status: "review",
        label: "Human decision required",
        nextNode: null,
      },
    });
    state = runReducer(state, {
      name: "run_completed",
      data: { ticketId: "ticket-1", runId: "run-1", status: "review", answer: "" },
    });

    expect(state.status).toBe("review");
    expect(state.nodeStates.human_review).toBe("review");
    expect(state.nodeStates.respond).toBe("idle");
    expect(state.activeLabel).toBe("Human decision required");
  });

  it("reconstructs review and completed routes from authoritative snapshots", () => {
    const review = runReducer(createInitialRunState(), {
      name: "snapshot",
      data: {
        snapshot: makeSnapshot({
          messages: makeMessages(2),
          orchestration: { awaitingReview: true, next: ["human_review"] },
        }),
      },
    });

    expect(review.status).toBe("review");
    expect(review.nodeStates.human_review).toBe("review");
    expect(review.nodeStates.respond).toBe("unknown");
    expect(review.nodeStates.guardrail).toBe("complete");
    expect(review.nodeStates.triage).toBe("complete");
    expect(review.nodeStates.inquiry).toBe("complete");

    const approved = runReducer(review, {
      name: "snapshot",
      data: { snapshot: makeSnapshot({ messages: makeMessages(2) }) },
    });
    expect(approved.status).toBe("complete");
    expect(approved.nodeStates.respond).toBe("complete");
    expect(approved.nodeStates.guardrail).toBe("complete");
    expect(approved.nodeStates.inquiry).toBe("complete");
    expect(approved.activeLabel).toBe("Response ready");
  });

  it("keeps live-observed stages when the final snapshot arrives", () => {
    let state = runReducer(createInitialRunState(), {
      name: "run_started",
      data: { ticketId: "ticket-1", runId: "run-1" },
    });
    for (const node of ["guardrail", "pii_detection", "summarize", "triage", "inquiry"] as const) {
      state = runReducer(state, {
        name: "node",
        data: { node, status: "complete", label: node, nextNode: null },
      });
    }
    state = runReducer(state, {
      name: "snapshot",
      data: { snapshot: makeSnapshot({ messages: makeMessages(2) }) },
    });

    expect(state.status).toBe("complete");
    expect(state.nodeStates.guardrail).toBe("complete");
    expect(state.nodeStates.triage).toBe("complete");
    expect(state.nodeStates.inquiry).toBe("complete");
    expect(state.nodeStates.respond).toBe("complete");
  });
});
