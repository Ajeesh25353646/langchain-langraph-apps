import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { NodeStatus, SupportNode, TicketIntelligence } from "@/lib/ticket";

import { AgentRoute, getStatusLabel } from "./AgentRoute";
import { TicketIntelligence as Intelligence } from "./TicketIntelligence";

function states(overrides: Partial<Record<SupportNode, NodeStatus>> = {}) {
  const all: Record<SupportNode, NodeStatus> = {
    guardrail: "idle",
    pii_detection: "idle",
    summarize: "idle",
    triage: "idle",
    technical: "idle",
    inquiry: "idle",
    escalation: "idle",
    off_topic: "idle",
    human_review: "idle",
    respond: "idle",
  };
  return { ...all, ...overrides };
}

function intelligence(
  overrides: Partial<TicketIntelligence> = {},
): TicketIntelligence {
  return {
    intent: null,
    priority: null,
    sentiment: null,
    refundAmount: null,
    issueDescription: null,
    ...overrides,
  };
}

describe("AgentRoute", () => {
  it("renders the support stages in order with ready states", () => {
    render(<AgentRoute nodeStates={states()} activeLabel={null} />);

    const stages = screen.getAllByRole("listitem");
    expect(stages.map((stage) => stage.textContent)).toEqual([
      expect.stringContaining("Safety check"),
      expect.stringContaining("Understand"),
      expect.stringContaining("Specialist"),
      expect.stringContaining("Resolve"),
    ]);
    expect(
      within(screen.getByRole("list", { name: "Agent orchestration" })).getAllByText("Ready"),
    ).toHaveLength(4);
  });

  it("has text equivalents for every visual status", () => {
    const values: Array<[NodeStatus, string]> = [
      ["idle", "Ready"],
      ["active", "Now"],
      ["complete", "Done"],
      ["review", "Review"],
      ["blocked", "Blocked"],
      ["error", "Error"],
    ];

    values.forEach(([status, label]) => {
      expect(getStatusLabel(status)).toBe(label);
    });
  });

  it("shows real specialist progress and a human review state", () => {
    const { rerender } = render(
      <AgentRoute
        nodeStates={states({
          guardrail: "complete",
          pii_detection: "complete",
          triage: "complete",
          technical: "active",
        })}
        activeLabel="Technical specialist"
      />,
    );

    const stages = screen.getAllByRole("listitem");
    expect(stages[0]).toHaveTextContent("Done");
    expect(stages[1]).toHaveTextContent("Done");
    expect(stages[2]).toHaveTextContent("Now");
    expect(screen.getByText("Technical specialist")).toBeInTheDocument();

    rerender(
      <AgentRoute
        nodeStates={states({ human_review: "review" })}
        activeLabel="Waiting for human review"
      />,
    );
    expect(screen.getAllByRole("listitem")[3]).toHaveTextContent("Review");
  });

  it("distinguishes blocked and error states without relying on color", () => {
    const { rerender } = render(
      <AgentRoute nodeStates={states({ guardrail: "blocked" })} activeLabel={null} />,
    );
    expect(screen.getAllByRole("listitem")[0]).toHaveTextContent("Blocked");

    rerender(
      <AgentRoute nodeStates={states({ respond: "error" })} activeLabel={null} />,
    );
    expect(screen.getAllByRole("listitem")[3]).toHaveTextContent("Error");
  });

  it("labels the compact route for assistive technology", () => {
    render(<AgentRoute nodeStates={states()} activeLabel={null} compact />);

    expect(screen.getByRole("list", { name: "Agent route summary" })).toBeVisible();
  });

  it("keeps visible stage names and status text in the compact unfolding route", () => {
    render(
      <AgentRoute
        nodeStates={states({
          guardrail: "complete",
          pii_detection: "complete",
          triage: "complete",
          inquiry: "complete",
          human_review: "review",
        })}
        activeLabel={null}
        compact
      />,
    );

    const stages = screen.getAllByRole("listitem");
    expect(stages.map((stage) => stage.textContent)).toEqual([
      expect.stringContaining("Safety check"),
      expect.stringContaining("Understand"),
      expect.stringContaining("Specialist"),
      expect.stringContaining("Resolve"),
    ]);
    expect(stages[0]).toHaveTextContent("Done");
    expect(stages[1]).toHaveTextContent("Done");
    expect(stages[2]).toHaveTextContent("Done");
    expect(stages[3]).toHaveTextContent("Review");
    expect(stages[3]).toHaveTextContent("Waiting for a human decision");
    expect(screen.getByText("Paused at review")).toBeVisible();
  });

  it("does not leak the response label into the completed specialist description", () => {
    render(
      <AgentRoute
        nodeStates={states({
          guardrail: "complete",
          pii_detection: "complete",
          triage: "complete",
          inquiry: "complete",
          respond: "complete",
        })}
        activeLabel="Response ready"
      />,
    );

    const specialist = screen.getAllByRole("listitem")[2];
    expect(specialist).toHaveTextContent("Done");
    expect(specialist).toHaveTextContent("Technical, inquiry, or refund agent");
    expect(specialist).not.toHaveTextContent("Response ready");
  });
});

describe("TicketIntelligence", () => {
  it("uses explicit empty states and formats real values", () => {
    const { rerender } = render(<Intelligence intelligence={intelligence()} />);
    expect(screen.getAllByText("Not set")).toHaveLength(4);

    rerender(
      <Intelligence
        intelligence={intelligence({
          intent: "technical_issue",
          priority: "high",
          sentiment: "frustrated",
          refundAmount: 1250,
        })}
      />,
    );
    expect(screen.getByText("Technical issue")).toBeInTheDocument();
    expect(screen.getByText("High")).toBeInTheDocument();
    expect(screen.getByText("Frustrated")).toBeInTheDocument();
    expect(screen.getByText("₹1,250")).toBeInTheDocument();
  });
});
