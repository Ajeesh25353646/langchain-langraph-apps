import type { SupportStreamEvent } from "./ticket";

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
    if (data === null || typeof data !== "object" || Array.isArray(data)) {
      throw new StreamProtocolError(
        "invalid_event",
        "Support stream event data must be an object.",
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
  const decoder = new TextDecoder();
  const parser = createSseParser(onEvent);

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      parser.push(decoder.decode(value, { stream: true }));
    }
    parser.push(decoder.decode());
    parser.end();
  } catch (error) {
    await reader.cancel(error);
    throw error;
  } finally {
    reader.releaseLock();
  }
}
