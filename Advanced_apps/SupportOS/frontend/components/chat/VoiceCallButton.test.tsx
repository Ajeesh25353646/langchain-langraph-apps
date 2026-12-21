import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => {
  type StateHandler = (state: string, detail?: string) => void;
  class FakeVoiceCall {
    static instances: FakeVoiceCall[] = [];
    ticketId: string;
    onStateChange?: StateHandler;
    stopped = false;

    constructor(options: { ticketId: string; onStateChange?: StateHandler }) {
      this.ticketId = options.ticketId;
      this.onStateChange = options.onStateChange;
      FakeVoiceCall.instances.push(this);
    }

    async start() {
      this.onStateChange?.("connecting");
      this.onStateChange?.("live");
    }

    stop() {
      this.stopped = true;
      this.onStateChange?.("ended");
    }
  }
  return { FakeVoiceCall };
});

vi.mock("@/lib/voice", () => ({
  VOICE_API_URL: "http://voice.test",
  VoiceCall: mocks.FakeVoiceCall,
}));

import { VoiceCallButton } from "./VoiceCallButton";

describe("VoiceCallButton", () => {
  it("starts a call on the current ticket and ends it when asked", async () => {
    mocks.FakeVoiceCall.instances = [];
    const onCallEnded = vi.fn();
    render(<VoiceCallButton ticketId="ticket-123" onCallEnded={onCallEnded} />);

    fireEvent.click(screen.getByRole("button", { name: /start voice call/i }));

    expect(await screen.findByText("Voice call live")).toBeInTheDocument();
    expect(mocks.FakeVoiceCall.instances).toHaveLength(1);
    expect(mocks.FakeVoiceCall.instances[0].ticketId).toBe("ticket-123");

    fireEvent.click(screen.getByRole("button", { name: /end call/i }));

    expect(mocks.FakeVoiceCall.instances[0].stopped).toBe(true);
    expect(await screen.findByText("Call ended")).toBeInTheDocument();
    expect(onCallEnded).toHaveBeenCalledTimes(1);
  });

  it("is disabled until a ticket exists", () => {
    render(<VoiceCallButton ticketId={null} />);
    expect(screen.getByRole("button", { name: /start voice call/i })).toBeDisabled();
  });
});
