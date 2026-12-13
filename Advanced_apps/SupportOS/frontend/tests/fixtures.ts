import type {
  ChatMessage,
  NodeStatus,
  SupportNode,
  TicketSnapshot,
} from "@/lib/ticket";

export const TEST_TICKET_ID = "11111111-1111-4111-8111-111111111111";

interface SnapshotOptions {
  id?: string;
  messages?: ChatMessage[];
  ticket?: Partial<TicketSnapshot["ticket"]>;
  intelligence?: Partial<TicketSnapshot["intelligence"]>;
  orchestration?: Partial<TicketSnapshot["orchestration"]>;
}

export function makeSnapshot(options: SnapshotOptions = {}): TicketSnapshot {
  const id = options.id ?? TEST_TICKET_ID;
  return {
    ticket: {
      id,
      shortId: id.replaceAll("-", "").slice(0, 8).toUpperCase(),
      status: "active",
      isResolved: false,
      feedbackSubmitted: false,
      createdAt: "2026-12-01T00:00:00+00:00",
      ...options.ticket,
    },
    messages: options.messages ?? [],
    intelligence: {
      intent: null,
      priority: null,
      sentiment: null,
      refundAmount: null,
      issueDescription: null,
      ...options.intelligence,
    },
    orchestration: {
      next: [],
      awaitingReview: false,
      escalationNotes: null,
      supervisorNotes: null,
      ...options.orchestration,
    },
  };
}

export function makeMessages(count: number): ChatMessage[] {
  return Array.from({ length: count }, (_, index) => ({
    id: `message-${index}`,
    role: index % 2 === 0 ? "user" : "assistant",
    content: index % 2 === 0 ? `Question ${index}` : `Answer ${index}`,
  }));
}

export function emptyNodeStates(
  overrides: Partial<Record<SupportNode, NodeStatus>> = {},
): Record<SupportNode, NodeStatus> {
  return {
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
    ...overrides,
  };
}
