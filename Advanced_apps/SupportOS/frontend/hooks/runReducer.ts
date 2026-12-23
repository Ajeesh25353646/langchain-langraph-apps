import type {
  NodeStatus,
  SupportNode,
  SupportStreamEvent,
  TicketSnapshot,
} from "@/lib/ticket";

export type RunStatus = "idle" | "running" | "complete" | "review" | "error";

export interface RunState {
  status: RunStatus;
  draftAnswer: string;
  activeNode: SupportNode | null;
  activeLabel: string | null;
  nodeStates: Record<SupportNode, NodeStatus>;
  error: string | null;
}

export type RunAction = SupportStreamEvent | { name: "reset" };

export function createInitialRunState(): RunState {
  return {
    status: "idle",
    draftAnswer: "",
    activeNode: null,
    activeLabel: null,
    nodeStates: {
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
    },
    error: null,
  };
}

const SUPPORT_NODES = Object.keys(createInitialRunState().nodeStates) as SupportNode[];
const STAGES_BEFORE_RESPONSE: SupportNode[] = [
  "guardrail",
  "pii_detection",
  "summarize",
  "triage",
  "technical",
  "inquiry",
  "escalation",
  "off_topic",
];

function stateFromSnapshot(snapshot: TicketSnapshot): RunState {
  const initial = createInitialRunState();
  const hasHistory = snapshot.messages.length > 0;
  if (!hasHistory && !snapshot.orchestration.awaitingReview && snapshot.orchestration.next.length === 0) {
    return initial;
  }

  const nodeStates = Object.fromEntries(
    SUPPORT_NODES.map((node) => [node, hasHistory ? "unknown" : "idle"]),
  ) as Record<SupportNode, NodeStatus>;
  if (snapshot.orchestration.awaitingReview) {
    for (const node of STAGES_BEFORE_RESPONSE) {
      nodeStates[node] = "complete";
    }
    nodeStates.human_review = "review";
    return {
      ...initial,
      status: "review",
      activeNode: "human_review",
      activeLabel: "Human decision required",
      nodeStates,
    };
  }

  const nextNode = snapshot.orchestration.next.find(
    (node): node is SupportNode => SUPPORT_NODES.includes(node as SupportNode),
  );
  if (nextNode) {
    nodeStates[nextNode] = nextNode === "human_review" ? "review" : "active";
    return {
      ...initial,
      status: nextNode === "human_review" ? "review" : "running",
      activeNode: nextNode,
      activeLabel: nextNode === "human_review" ? "Human decision required" : null,
      nodeStates,
    };
  }

  if (snapshot.messages.some((message) => message.role === "assistant") || snapshot.ticket.isResolved) {
    for (const node of [...STAGES_BEFORE_RESPONSE, "respond"] as SupportNode[]) {
      nodeStates[node] = "complete";
    }
    return {
      ...initial,
      status: "complete",
      activeLabel: "Response ready",
      nodeStates,
    };
  }
  return { ...initial, nodeStates };
}

export function runReducer(state: RunState, action: RunAction): RunState {
  if (action.name === "reset") {
    return createInitialRunState();
  }
  if (action.name === "run_started") {
    return { ...createInitialRunState(), status: "running" };
  }
  if (action.name === "node") {
    const { node, status, label, nextNode } = action.data;
    const nodeStates = { ...state.nodeStates, [node]: status };
    if (nextNode && nodeStates[nextNode] === "idle") {
      nodeStates[nextNode] = nextNode === "human_review" ? "review" : "active";
    }
    return {
      ...state,
      status: status === "error" || status === "blocked"
        ? "error"
        : status === "review"
          ? "review"
          : "running",
      activeNode: status === "active" || status === "review" ? node : nextNode,
      activeLabel: label,
      nodeStates,
      error: null,
    };
  }
  if (action.name === "token") {
    return { ...state, draftAnswer: state.draftAnswer + action.data.delta };
  }
  if (action.name === "message") {
    return { ...state, draftAnswer: action.data.message.content };
  }
  if (action.name === "snapshot") {
    const fromSnapshot = stateFromSnapshot(action.data.snapshot);
    const nodeStates = { ...fromSnapshot.nodeStates };
    for (const node of SUPPORT_NODES) {
      const snapshotStatus = fromSnapshot.nodeStates[node];
      const observedStatus = state.nodeStates[node];
      if (node === "human_review" && fromSnapshot.status !== "review") {
        nodeStates[node] = snapshotStatus;
      } else if (snapshotStatus === "unknown" && observedStatus !== "idle" && observedStatus !== "unknown") {
        // A finished-run snapshot only knows "respond"; keep the stages we
        // actually observed complete/active during this live run.
        nodeStates[node] = observedStatus;
      }
    }
    return { ...fromSnapshot, nodeStates, error: null };
  }
  if (action.name === "run_completed") {
    if (action.data.status === "review") {
      return {
        ...state,
        status: "review",
        draftAnswer: "",
        activeNode: "human_review",
        activeLabel: "Human decision required",
        nodeStates: { ...state.nodeStates, human_review: "review" },
        error: null,
      };
    }
    return {
      ...state,
      status: "complete",
      draftAnswer: "",
      activeNode: null,
      activeLabel: "Response ready",
      nodeStates: { ...state.nodeStates, respond: "complete" },
      error: null,
    };
  }
  if (action.name === "run_failed") {
    const { message, stage } = action.data;
    return {
      ...state,
      status: "error",
      activeNode: stage,
      activeLabel: message,
      nodeStates: stage ? { ...state.nodeStates, [stage]: "error" } : state.nodeStates,
      error: message,
    };
  }
  return state;
}
