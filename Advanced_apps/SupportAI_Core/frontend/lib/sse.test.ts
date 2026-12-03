import { describe, expect, it, vi } from "vitest";

import { makeSnapshot } from "@/tests/fixtures";

import { createSseParser, readEventStream, StreamProtocolError } from "./sse";
import type { SupportStreamEvent } from "./ticket";

describe("createSseParser", () => {
  it("parses one event correctly at every possible split boundary", () => {
    const source = 'event: token\ndata: {"delta":"Hello"}\n\n';

    for (let split = 0; split <= source.length; split += 1) {
      const onEvent = vi.fn();
      const parser = createSseParser(onEvent);
      parser.push(source.slice(0, split));
      parser.push(source.slice(split));
      parser.end();

      expect(onEvent, `split ${split}`).toHaveBeenCalledExactlyOnceWith({
        name: "token",
        data: { delta: "Hello" },
      });
    }
  });

  it("handles CRLF, two events in one read, and a heartbeat", () => {
    const events: SupportStreamEvent[] = [];
    const parser = createSseParser((event) => events.push(event));

    parser.push(
      ': keepalive\r\n\r\nevent: token\r\ndata: {"delta":"Hello"}\r\n\r\n' +
        'event: token\r\ndata: {"delta":" world"}\r\n\r\n',
    );
    parser.end();

    expect(events).toEqual([
      { name: "token", data: { delta: "Hello" } },
      { name: "token", data: { delta: " world" } },
    ]);
  });

  it("joins multiline data before parsing JSON", () => {
    const onEvent = vi.fn();
    const parser = createSseParser(onEvent);

    parser.push('event: token\ndata: {"delta":\ndata: "Hello"}\n\n');
    parser.end();

    expect(onEvent).toHaveBeenCalledExactlyOnceWith({
      name: "token",
      data: { delta: "Hello" },
    });
  });

  it("rejects malformed JSON with a protocol error", () => {
    const parser = createSseParser(vi.fn());

    expect(() => parser.push("event: token\ndata: {broken}\n\n")).toThrowError(
      StreamProtocolError,
    );
  });

  it("rejects a truncated final event on end", () => {
    const parser = createSseParser(vi.fn());
    parser.push('event: token\ndata: {"delta":"unfinished"}');

    expect(() => parser.end()).toThrowError(StreamProtocolError);
  });

  it.each([
    ["token", { delta: null }],
    ["token", {}],
    ["node", { node: "triage", status: "complete", label: "Done", nextNode: "invalid" }],
    ["message", { message: { id: "ai-1", role: "assistant", content: {} } }],
    ["snapshot", { snapshot: { ...makeSnapshot(), ticket: null } }],
    ["run_completed", { ticketId: "ticket-1", runId: "run-1", status: "working", answer: "" }],
    ["run_failed", { ticketId: "ticket-1", runId: "run-1", message: "Failed", stage: null }],
  ])("rejects a structurally malformed %s payload", (name, data) => {
    const onEvent = vi.fn();
    const parser = createSseParser(onEvent);

    expect(() => parser.push(`event: ${name}\ndata: ${JSON.stringify(data)}\n\n`)).toThrowError(
      StreamProtocolError,
    );
    expect(onEvent).not.toHaveBeenCalled();
  });

  it("accepts a complete paused-review lifecycle and valid snapshot", () => {
    const onEvent = vi.fn();
    const parser = createSseParser(onEvent);
    const snapshot = makeSnapshot({
      orchestration: {
        awaitingReview: true,
        next: ["human_review"],
        escalationNotes: "Approval required",
        supervisorNotes: "Check the receipt",
      },
    });

    parser.push(
      'event: node\ndata: {"node":"human_review","status":"review","label":"Human decision required","nextNode":null}\n\n' +
        `event: snapshot\ndata: ${JSON.stringify({ snapshot })}\n\n` +
        'event: run_completed\ndata: {"ticketId":"11111111-1111-4111-8111-111111111111","runId":"run-1","status":"review","answer":""}\n\n',
    );
    parser.end();

    expect(onEvent).toHaveBeenCalledTimes(3);
  });
});

describe("readEventStream", () => {
  it("decodes UTF-8 across chunk boundaries and flushes the decoder", async () => {
    const source = new TextEncoder().encode(
      'event: token\ndata: {"delta":"₹"}\n\n' +
        'event: run_completed\ndata: {"ticketId":"ticket-1","runId":"run-1","status":"complete","answer":"₹"}\n\n',
    );
    const marker = new TextEncoder().encode("₹");
    const split = source.findIndex((byte) => byte === marker[0]) + 1;
    const response = new Response(
      new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(source.slice(0, split));
          controller.enqueue(source.slice(split));
          controller.close();
        },
      }),
    );
    const onEvent = vi.fn();

    await readEventStream(response, onEvent);

    expect(onEvent).toHaveBeenNthCalledWith(1, {
      name: "token",
      data: { delta: "₹" },
    });
    expect(onEvent).toHaveBeenCalledTimes(2);
  });

  it("rejects invalid UTF-8 instead of replacing answer text", async () => {
    const encoder = new TextEncoder();
    const prefix = encoder.encode('event: token\ndata: {"delta":"');
    const suffix = encoder.encode('"}\n\n');
    const response = new Response(
      new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(new Uint8Array([...prefix, 0xc3, 0x28, ...suffix]));
          controller.close();
        },
      }),
    );

    await expect(readEventStream(response, vi.fn())).rejects.toThrowError(StreamProtocolError);
  });

  it("rejects a stream that ends after valid nonterminal events", async () => {
    const response = new Response(
      'event: token\ndata: {"delta":"partial"}\n\n' +
        `event: snapshot\ndata: ${JSON.stringify({ snapshot: makeSnapshot() })}\n\n`,
    );

    await expect(readEventStream(response, vi.fn())).rejects.toMatchObject({
      code: "truncated_event",
    });
  });
});
