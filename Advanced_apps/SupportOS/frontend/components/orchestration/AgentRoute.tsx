import { Check, Route, ShieldCheck, Sparkles, UserRound, Wrench } from "lucide-react";

import type { NodeStatus, SupportNode } from "@/lib/ticket";

interface AgentRouteProps {
  nodeStates: Record<SupportNode, NodeStatus>;
  activeLabel: string | null;
  compact?: boolean;
}

const STATUS_LABELS: Record<NodeStatus, string> = {
  idle: "Ready",
  unknown: "—",
  active: "Now",
  complete: "Done",
  review: "Review",
  blocked: "Blocked",
  error: "Error",
};

export function getStatusLabel(status: NodeStatus): string {
  return STATUS_LABELS[status];
}

function combinedStatus(
  nodeStates: Record<SupportNode, NodeStatus>,
  nodes: SupportNode[],
): NodeStatus {
  const statuses = nodes.map((node) => nodeStates[node]);
  if (statuses.includes("error")) return "error";
  if (statuses.includes("blocked")) return "blocked";
  if (statuses.includes("review")) return "review";
  if (statuses.includes("active")) return "active";
  if (statuses.includes("complete")) return "complete";
  if (statuses.includes("unknown")) return "unknown";
  return "idle";
}

export function AgentRoute({ nodeStates, activeLabel, compact = false }: AgentRouteProps) {
  const specialistStatus = combinedStatus(nodeStates, [
    "technical",
    "inquiry",
    "escalation",
    "off_topic",
  ]);
  const reviewStatus = nodeStates.human_review === "review"
    ? "review"
    : combinedStatus(nodeStates, ["human_review", "respond"]);
  const stages = [
    {
      name: "Safety check",
      description: "Guardrails and personal-data protection",
      status: combinedStatus(nodeStates, ["guardrail", "pii_detection"]),
      icon: ShieldCheck,
    },
    {
      name: "Understand",
      description: "Intent, urgency, and sentiment",
      status: nodeStates.triage !== "idle"
        ? nodeStates.triage
        : combinedStatus(nodeStates, ["summarize"]),
      icon: Route,
    },
    {
      name: "Specialist",
      description: specialistStatus === "active" && activeLabel
        ? activeLabel
        : "Technical, inquiry, or refund agent",
      status: specialistStatus,
      icon: Wrench,
    },
    {
      name: "Resolve",
      description: reviewStatus === "review"
        ? "Waiting for a human decision"
        : "A clear answer or human review",
      status: reviewStatus,
      icon: UserRound,
    },
  ];
  const hasStarted = Object.values(nodeStates).some(
    (status) => status !== "idle" && status !== "unknown",
  );
  const hasActive = Object.values(nodeStates).some((status) => status === "active");

  if (compact) {
    const briefStatus = reviewStatus === "review"
      ? "Paused at review"
      : hasActive
        ? "Working"
        : hasStarted
          ? "Complete"
          : "Current route";
    const briefClass = reviewStatus === "review"
      ? "review"
      : hasActive
        ? "working"
        : hasStarted
          ? "complete"
          : "idle";

    return (
      <aside className="route-panel mini-trace" aria-label="Live agent orchestration">
        <div className="section-heading">
          <h3>Agent route</h3>
          <span className={`mini-route-status ${briefClass}`}>
            <i className="mini-status-dot" aria-hidden="true" />
            {briefStatus}
          </span>
        </div>
        <ol className="unfold-route" aria-label="Agent route summary">
          {stages.map((stage) => {
            const Icon = stage.status === "complete" ? Check : stage.icon;
            const expanded = ["active", "review", "blocked", "error"].includes(stage.status);
            const isCurrent = stage.status === "active" || stage.status === "review";
            return (
              <li
                className={`unfold-row ${stage.status}`}
                key={stage.name}
                aria-label={`${stage.name}: ${getStatusLabel(stage.status)}`}
                aria-current={isCurrent ? "step" : undefined}
              >
                <div className="unfold-row-main">
                  <span className="unfold-icon"><Icon aria-hidden="true" /></span>
                  <strong className="unfold-name">{stage.name}</strong>
                  <span className="unfold-status">{getStatusLabel(stage.status)}</span>
                </div>
                <div className="unfold-detail" aria-hidden={!expanded}>
                  <div className="unfold-detail-inner">
                    <p>{stage.description}</p>
                  </div>
                </div>
              </li>
            );
          })}
        </ol>
      </aside>
    );
  }

  return (
    <aside className="route-panel" aria-label="Live agent orchestration">
      <div className="route-header">
        <div>
          <p className="route-kicker">{hasStarted ? "Live orchestration" : "Behind your conversation"}</p>
          <h2 className="route-title">
            {hasStarted ? "Your request, in motion." : "One request. A coordinated team."}
          </h2>
        </div>
        <span className={`route-status ${hasStarted ? "working" : ""}`}>
          <span className="status-dot" aria-hidden="true" />
          {reviewStatus === "review" ? "Review" : hasActive ? "Working" : hasStarted ? "Complete" : "Ready"}
        </span>
      </div>
      <div className="route-diagram">
        <ol className="route-list" aria-label="Agent orchestration">
          {stages.map((stage) => {
            const Icon = stage.status === "complete" ? Check : stage.icon;
            return (
              <li
                className={`route-node ${stage.status}`}
                key={stage.name}
                aria-label={`${stage.name}: ${getStatusLabel(stage.status)}`}
              >
                <span className="route-node-icon">
                  <Icon aria-hidden="true" />
                </span>
                <div className="route-node-copy">
                  <strong>{stage.name}</strong>
                  <p>{stage.description}</p>
                </div>
                <span className="route-node-state">{getStatusLabel(stage.status)}</span>
              </li>
            );
          })}
        </ol>
      </div>
      <div className="route-note">
        <Sparkles aria-hidden="true" />
        <div>
          <strong>{activeLabel ? "Live agent events" : "Visible by design"}</strong>
          {activeLabel
            ? "The route updates from real agent events."
            : "Watch each step happen when you send a message."}
        </div>
      </div>
    </aside>
  );
}
