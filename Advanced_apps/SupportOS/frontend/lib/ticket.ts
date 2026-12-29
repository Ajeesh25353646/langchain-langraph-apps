export type SupportNode =
  | "guardrail"
  | "pii_detection"
  | "summarize"
  | "triage"
  | "technical"
  | "inquiry"
  | "escalation"
  | "off_topic"
  | "human_review"
  | "respond";

export type NodeStatus =
  | "idle"
  | "unknown"
  | "active"
  | "complete"
  | "review"
  | "blocked"
  | "error";

export type TicketStatus = "active" | "review" | "resolved";
export type FeedbackRating = "thumbs_up" | "thumbs_down";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
}

export interface TicketInfo {
  id: string;
  shortId: string;
  status: TicketStatus;
  isResolved: boolean;
  feedbackSubmitted: boolean;
  createdAt: string;
}

export interface TicketIntelligence {
  intent: string | null;
  priority: string | null;
  sentiment: string | null;
  refundAmount: number | null;
  issueDescription: string | null;
}

export interface OrchestrationInfo {
  next: string[];
  awaitingReview: boolean;
  escalationNotes: string | null;
  supervisorNotes: string | null;
}

export interface TicketSnapshot {
  ticket: TicketInfo;
  messages: ChatMessage[];
  intelligence: TicketIntelligence;
  orchestration: OrchestrationInfo;
}

export type SupportStreamEvent =
  | {
      name: "run_started";
      data: { ticketId: string; runId: string };
    }
  | {
      name: "node";
      data: {
        node: SupportNode;
        status: NodeStatus;
        label: string;
        nextNode: SupportNode | null;
      };
    }
  | { name: "token"; data: { delta: string } }
  | { name: "message"; data: { message: ChatMessage } }
  | { name: "snapshot"; data: { snapshot: TicketSnapshot } }
  | {
      name: "run_completed";
      data: {
        ticketId: string;
        runId: string;
        status: "complete" | "review";
        answer: string;
      };
    }
  | {
      name: "run_failed";
      data: {
        ticketId: string;
        runId: string;
        code: string;
        message: string;
        stage: SupportNode | null;
      };
    };
