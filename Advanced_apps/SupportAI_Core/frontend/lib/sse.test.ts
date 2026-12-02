import { describe, expect, it, vi } from "vitest";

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
});

describe("readEventStream", () => {
  it("decodes UTF-8 across chunk boundaries and flushes the decoder", async () => {
    const source = new TextEncoder().encode('event: token\ndata: {"delta":"₹"}\n\n');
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

    expect(onEvent).toHaveBeenCalledExactlyOnceWith({
      name: "token",
      data: { delta: "₹" },
    });
  });
});
