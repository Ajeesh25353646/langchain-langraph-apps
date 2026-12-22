import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("@/lib/voice", () => ({
  VOICE_API_URL: "http://voice.test",
  VoiceCall: class {
    async start() {}
    setMuted() {}
    stop() {}
  },
}));

import { Composer } from "./Composer";

function makeProps(overrides: Partial<React.ComponentProps<typeof Composer>> = {}) {
  return {
    draft: "",
    onDraftChange: vi.fn(),
    onSend: vi.fn(),
    onRetry: vi.fn(),
    canRetry: false,
    running: false,
    hasMessages: false,
    error: null,
    ticketId: "ticket-1",
    ...overrides,
  };
}

describe("Composer channel switch", () => {
  it("defaults to Message and switches to integrated Voice mode", () => {
    render(<Composer {...makeProps()} />);
    expect(screen.getByRole("textbox", { name: "Tell us what happened" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Message" })).toHaveAttribute("aria-selected", "true");

    fireEvent.click(screen.getByRole("tab", { name: "Voice" }));
    expect(screen.getByRole("tab", { name: "Voice" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByText("Talk to SupportOS")).toBeInTheDocument();
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: "Message" }));
    expect(screen.getByRole("textbox", { name: "Tell us what happened" })).toBeInTheDocument();
  });

  it("disables the Voice tab when a run is active or no ticket exists", () => {
    const { rerender } = render(<Composer {...makeProps({ running: true })} />);
    expect(screen.getByRole("tab", { name: "Voice" })).toBeDisabled();
    rerender(<Composer {...makeProps({ ticketId: null })} />);
    expect(screen.getByRole("tab", { name: "Voice" })).toBeDisabled();
  });
});
