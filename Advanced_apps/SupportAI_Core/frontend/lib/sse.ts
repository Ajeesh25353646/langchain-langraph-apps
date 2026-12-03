import type {
  ChatMessage,
  NodeStatus,
  SupportNode,
  SupportStreamEvent,
  TicketSnapshot,
} from "./ticket";

const EVENT_NAMES = new Set<SupportStreamEvent["name"]>([
  "run_started",
  "node",
  "token",
  "message",
  "snapshot",
  "run_completed",
  "run_failed",
]);

export class StreamProtocolError extends Error {
  constructor(
    public readonly code: "invalid_event" | "truncated_event" | "missing_stream",
    message: string,
  ) {
    super(message);
    this.name = "StreamProtocolError";
  }
}

type EventCallback = (event: SupportStreamEvent) => void;
type DataRecord = Record<string, unknown>;

const NODE_NAMES = new Set<SupportNode>([
  "guardrail",
  "pii_detection",
  "summarize",
  "triage",
  "technical",
  "inquiry",
  "escalation",
  "off_topic",
  "human_review",
  "respond",
]);
const NODE_STATUSES = new Set<NodeStatus>([
  "idle",
  "unknown",
  "active",
  "complete",
  "review",
  "blocked",
  "error",
]);
const TICKET_STATUSES = new Set(["active", "review", "resolved"]);
const MESSAGE_ROLES = new Set(["user", "assistant", "system"]);

function isRecord(value: unknown): value is DataRecord {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isNullableString(value: unknown): value is string | null {
  return value === null || typeof value === "string";
}

function isChatMessage(value: unknown): value is ChatMessage {
  return isRecord(value)
    && typeof value.id === "string"
    && typeof value.role === "string"
    && MESSAGE_ROLES.has(value.role)
    && typeof value.content === "string";
}

function isSnapshot(value: unknown): value is TicketSnapshot {
  if (!isRecord(value) || !isRecord(value.ticket)
    || !isRecord(value.intelligence) || !isRecord(value.orchestration)) {
    return false;
  }
  const { ticket, messages, intelligence, orchestration } = value;
  return typeof ticket.id === "string"
    && typeof ticket.shortId === "string"
    && typeof ticket.status === "string"
    && TICKET_STATUSES.has(ticket.status)
    && typeof ticket.isResolved === "boolean"
    && typeof ticket.feedbackSubmitted === "boolean"
    && typeof ticket.createdAt === "string"
    && Array.isArray(messages)
    && messages.every(isChatMessage)
    && isNullableString(intelligence.intent)
    && isNullableString(intelligence.priority)
    && isNullableString(intelligence.sentiment)
    && (intelligence.refundAmount === null
      || (typeof intelligence.refundAmount === "number" && Number.isFinite(intelligence.refundAmount)))
    && isNullableString(intelligence.issueDescription)
    && Array.isArray(orchestration.next)
    && orchestration.next.every((node) => typeof node === "string" && NODE_NAMES.has(node as SupportNode))
    && typeof orchestration.awaitingReview === "boolean"
    && isNullableString(orchestration.escalationNotes)
    && isNullableString(orchestration.supervisorNotes);
}

function isValidEventData(name: string, data: DataRecord): boolean {
  if (name === "token") {
    return typeof data.delta === "string";
  }
  if (name === "message") {
    return isChatMessage(data.message);
  }
  if (name === "snapshot") {
    return isSnapshot(data.snapshot);
  }
  if (name === "run_started") {
    return typeof data.ticketId === "string" && typeof data.runId === "string";
  }
  if (name === "node") {
    return typeof data.node === "string"
      && NODE_NAMES.has(data.node as SupportNode)
      && typeof data.status === "string"
      && NODE_STATUSES.has(data.status as NodeStatus)
      && typeof data.label === "string"
      && (data.nextNode === null
        || (typeof data.nextNode === "string" && NODE_NAMES.has(data.nextNode as SupportNode)));
  }
  if (name === "run_completed") {
    return typeof data.ticketId === "string"
      && typeof data.runId === "string"
      && (data.status === "complete" || data.status === "review")
      && typeof data.answer === "string";
  }
  if (name === "run_failed") {
    return typeof data.ticketId === "string"
      && typeof data.runId === "string"
      && typeof data.code === "string"
      && typeof data.message === "string"
      && (data.stage === null
        || (typeof data.stage === "string" && NODE_NAMES.has(data.stage as SupportNode)));
  }
  return false;
}

export function createSseParser(onEvent: EventCallback) {
  let buffer = "";
  let eventName = "";
  let dataLines: string[] = [];

  function dispatch() {
    if (!eventName && dataLines.length === 0) {
      return;
    }
    if (!EVENT_NAMES.has(eventName as SupportStreamEvent["name"])) {
      throw new StreamProtocolError("invalid_event", "Unknown support stream event.");
    }
    if (dataLines.length === 0) {
      throw new StreamProtocolError("invalid_event", "Support stream event has no data.");
    }

    let data: unknown;
    try {
      data = JSON.parse(dataLines.join("\n"));
    } catch {
      throw new StreamProtocolError(
        "invalid_event",
        "Support stream event contains invalid JSON.",
      );
    }
    if (!isRecord(data) || !isValidEventData(eventName, data)) {
      throw new StreamProtocolError(
        "invalid_event",
        "Support stream event payload is invalid.",
      );
    }
    onEvent({ name: eventName, data } as SupportStreamEvent);
    eventName = "";
    dataLines = [];
  }

  function processLine(line: string) {
    const normalized = line.endsWith("\r") ? line.slice(0, -1) : line;
    if (normalized === "") {
      dispatch();
      return;
    }
    if (normalized.startsWith(":")) {
      return;
    }
    if (normalized.startsWith("event:")) {
      eventName = normalized.slice(6).trimStart();
    } else if (normalized.startsWith("data:")) {
      dataLines.push(normalized.slice(5).trimStart());
    }
  }

  return {
    push(text: string): void {
      buffer += text;
      let newline = buffer.indexOf("\n");
      while (newline !== -1) {
        const line = buffer.slice(0, newline);
        buffer = buffer.slice(newline + 1);
        processLine(line);
        newline = buffer.indexOf("\n");
      }
    },
    end(): void {
      if (buffer) {
        processLine(buffer);
        buffer = "";
      }
      if (eventName || dataLines.length > 0) {
        throw new StreamProtocolError(
          "truncated_event",
          "Support stream ended with an unfinished event.",
        );
      }
    },
  };
}

export async function readEventStream(
  response: Response,
  onEvent: EventCallback,
): Promise<void> {
  if (!response.body) {
    throw new StreamProtocolError("missing_stream", "Response body is not readable.");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let terminal = false;
  const parser = createSseParser((event) => {
    if (terminal) {
      throw new StreamProtocolError("invalid_event", "Support stream has events after completion.");
    }
    terminal = event.name === "run_completed" || event.name === "run_failed";
    onEvent(event);
  });

  function decode(value?: Uint8Array, stream = false): string {
    try {
      return stream ? decoder.decode(value, { stream: true }) : decoder.decode(value);
    } catch {
      throw new StreamProtocolError("invalid_event", "Support stream contains invalid UTF-8.");
    }
  }

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      parser.push(decode(value, true));
    }
    parser.push(decode());
    parser.end();
    if (!terminal) {
      throw new StreamProtocolError(
        "truncated_event",
        "Support stream ended before a terminal event.",
      );
    }
  } catch (error) {
    await reader.cancel(error);
    throw error;
  } finally {
    reader.releaseLock();
  }
}
