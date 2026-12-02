import type { NodeStatus, SupportNode, SupportStreamEvent } from "@/lib/ticket";

export type RunStatus = "idle" | "running" | "complete" | "error";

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
      status: status === "error" || status === "blocked" ? "error" : "running",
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
    return { ...state, draftAnswer: "" };
  }
  if (action.name === "run_completed") {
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
