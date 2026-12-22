import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => {
  type StateHandler = (state: string, detail?: string) => void;
  class FakeVoiceCall {
    static instances: FakeVoiceCall[] = [];
    static failWith: string | null = null;
    ticketId: string;
    onStateChange?: StateHandler;
    stopped = false;
    muted = false;

    constructor(options: { ticketId: string; onStateChange?: StateHandler }) {
      this.ticketId = options.ticketId;
      this.onStateChange = options.onStateChange;
      FakeVoiceCall.instances.push(this);
    }

    async start() {
      this.onStateChange?.("connecting");
      if (FakeVoiceCall.failWith) {
        const detail = FakeVoiceCall.failWith;
        FakeVoiceCall.failWith = null;
        this.onStateChange?.("error", detail);
        return;
      }
      this.onStateChange?.("live");
    }

    setMuted(muted: boolean) {
      this.muted = muted;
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

import { VoiceCallPanel } from "./VoiceCallPanel";

describe("VoiceCallPanel", () => {
  it("starts a call, shows live controls, mutes and ends cleanly", async () => {
    mocks.FakeVoiceCall.instances = [];
    const onCallEnded = vi.fn();
    const onActiveChange = vi.fn();
    render(
      <VoiceCallPanel
        ticketId="ticket-123"
        onCallEnded={onCallEnded}
        onActiveChange={onActiveChange}
      />,
    );

    expect(screen.getByText("Talk to SupportOS")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /start voice call/i }));

    expect(await screen.findByText(/On call/)).toBeInTheDocument();
    expect(mocks.FakeVoiceCall.instances).toHaveLength(1);
    expect(mocks.FakeVoiceCall.instances[0].ticketId).toBe("ticket-123");
    expect(onActiveChange).toHaveBeenLastCalledWith(true);

    fireEvent.click(screen.getByRole("button", { name: /mute microphone/i }));
    expect(mocks.FakeVoiceCall.instances[0].muted).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: /end call/i }));
    expect(mocks.FakeVoiceCall.instances[0].stopped).toBe(true);
    expect(onCallEnded).toHaveBeenCalledTimes(1);
    expect(onActiveChange).toHaveBeenLastCalledWith(false);
  });

  it("shows a friendly microphone error and lets the user retry", async () => {
    mocks.FakeVoiceCall.instances = [];
    mocks.FakeVoiceCall.failWith = "Permission denied";
    render(<VoiceCallPanel ticketId="ticket-123" />);

    fireEvent.click(screen.getByRole("button", { name: /start voice call/i }));

    expect(await screen.findByText("Voice call failed")).toBeInTheDocument();
    expect(screen.getByText(/Microphone access was blocked/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /try again/i })).toBeInTheDocument();
  });

  it("disables starting until a ticket exists", () => {
    render(<VoiceCallPanel ticketId={null} />);
    expect(screen.getByRole("button", { name: /start voice call/i })).toBeDisabled();
  });
});
