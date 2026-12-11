import { act, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { createInitialRunState } from "@/hooks/runReducer";
import { useTicketController } from "@/hooks/useTicketController";
import { makeMessages, makeSnapshot } from "@/tests/fixtures";

import { CustomerStudio } from "./CustomerStudio";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/hooks/useTicketController", () => ({
  useTicketController: vi.fn(),
}));

function controller(
  overrides: Partial<ReturnType<typeof useTicketController>> = {},
): ReturnType<typeof useTicketController> {
  return {
    ticketId: "11111111-1111-4111-8111-111111111111",
    snapshot: makeSnapshot(),
    messages: [],
    draft: "",
    setDraft: vi.fn(),
    run: createInitialRunState(),
    error: null,
    loading: false,
    actionPending: false,
    canRetry: false,
    retry: vi.fn().mockResolvedValue(undefined),
    create: vi.fn(),
    reload: vi.fn(),
    sendMessage: vi.fn(),
    resolve: vi.fn().mockResolvedValue(undefined),
    submitFeedback: vi.fn(),
    escalate: vi.fn().mockResolvedValue(undefined),
    saveNotes: vi.fn(),
    review: vi.fn(),
    ...overrides,
  };
}

beforeEach(() => {
  vi.clearAllMocks();
});

describe("CustomerStudio", () => {
  it("submits a domain-specific prompt shortcut", async () => {
    const user = userEvent.setup();
    const current = controller();
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<CustomerStudio />);

    await user.click(screen.getByRole("button", { name: /Track an order/ }));

    expect(current.sendMessage).toHaveBeenCalledWith("Where is my latest order?");
  });

  it("sends on Enter but preserves Shift+Enter for a new line", () => {
    const current = controller({ draft: "Checkout fails" });
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<CustomerStudio />);
    const input = screen.getByRole("textbox", { name: "Tell us what happened" });

    fireEvent.keyDown(input, { key: "Enter", shiftKey: true });
    expect(current.sendMessage).not.toHaveBeenCalled();
    fireEvent.keyDown(input, { key: "Enter", shiftKey: false });
    expect(current.sendMessage).toHaveBeenCalledOnce();
  });

  it("keeps resolution at four messages and escalation at eight", async () => {
    const user = userEvent.setup();
    const current = controller({ messages: makeMessages(8) });
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<CustomerStudio />);

    await user.click(screen.getByRole("button", { name: "Mark as resolved" }));
    await user.click(screen.getByRole("button", { name: "Talk to a human representative" }));

    expect(current.resolve).toHaveBeenCalledOnce();
    expect(current.escalate).toHaveBeenCalledOnce();
  });

  it("keeps triage intelligence out of the customer conversation", () => {
    const current = controller({
      messages: makeMessages(2),
      snapshot: makeSnapshot({
        messages: makeMessages(2),
        intelligence: {
          intent: "refund",
          priority: "high",
          sentiment: "frustrated",
          refundAmount: 1250,
          issueDescription: "Refund request",
        },
      }),
    });
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<CustomerStudio />);

    expect(screen.queryByText("Intent")).not.toBeInTheDocument();
    expect(screen.queryByText("Priority")).not.toBeInTheDocument();
    expect(screen.queryByText("Sentiment")).not.toBeInTheDocument();
    expect(screen.queryByText("Refund value")).not.toBeInTheDocument();
  });

  it("does not offer resolution or escalation while human review is pending", () => {
    const current = controller({
      messages: makeMessages(8),
      snapshot: makeSnapshot({
        messages: makeMessages(8),
        ticket: { status: "review" },
        orchestration: { awaitingReview: true, next: ["human_review"] },
      }),
    });
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<CustomerStudio />);

    expect(screen.queryByRole("button", { name: "Mark as resolved" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Talk to a human representative" })).not.toBeInTheDocument();
  });

  it("submits positive feedback and a negative comment", async () => {
    const user = userEvent.setup();
    const current = controller({
      snapshot: makeSnapshot({ ticket: { isResolved: true, status: "resolved" } }),
    });
    vi.mocked(useTicketController).mockReturnValue(current);
    const { rerender } = render(<CustomerStudio />);

    await user.click(screen.getByRole("button", { name: "Satisfied" }));
    expect(current.submitFeedback).toHaveBeenCalledWith("thumbs_up");

    await user.click(screen.getByRole("button", { name: "Not satisfied" }));
    await user.type(screen.getByRole("textbox", { name: "What went wrong?" }), "Too slow");
    await user.click(screen.getByRole("button", { name: "Send feedback" }));
    expect(current.submitFeedback).toHaveBeenCalledWith("thumbs_down", "Too slow");

    vi.mocked(useTicketController).mockReturnValue(
      controller({
        snapshot: makeSnapshot({
          ticket: { isResolved: true, status: "resolved", feedbackSubmitted: true },
        }),
      }),
    );
    rerender(<CustomerStudio />);
    expect(screen.getByText("Feedback recorded. Thank you.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Satisfied" })).not.toBeInTheDocument();
  });

  it("shows a retryable feedback error instead of an unhandled rejection", async () => {
    const user = userEvent.setup();
    const current = controller({
      snapshot: makeSnapshot({ ticket: { isResolved: true, status: "resolved" } }),
      submitFeedback: vi.fn().mockRejectedValue(new Error("Network failed")),
    });
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<CustomerStudio />);

    await user.click(screen.getByRole("button", { name: "Satisfied" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Feedback could not be sent. Please try again.",
    );
    expect(screen.getByRole("button", { name: "Satisfied" })).toBeEnabled();
  });

  it("keeps a failed draft available for retry", async () => {
    const user = userEvent.setup();
    const failedRun = {
      ...createInitialRunState(),
      status: "error" as const,
      error: "The support agent could not complete this run.",
    };
    const current = controller({
      draft: "Keep this draft",
      run: failedRun,
      error: "The support agent could not complete this run.",
      canRetry: true,
    });
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<CustomerStudio />);

    expect(screen.getByRole("textbox", { name: "Tell us what happened" })).toHaveValue(
      "Keep this draft",
    );
    await user.click(screen.getByRole("button", { name: "Try again" }));
    expect(current.retry).toHaveBeenCalledOnce();
    expect(current.sendMessage).not.toHaveBeenCalled();
  });

  it("disables resolution and escalation while a run is active", () => {
    const current = controller({
      messages: makeMessages(8),
      run: { ...createInitialRunState(), status: "running" as const },
    });
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<CustomerStudio />);

    expect(screen.getByRole("button", { name: "Mark as resolved" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Talk to a human representative" })).toBeDisabled();
  });

  it("disables the composer while human review is pending", () => {
    const current = controller({
      messages: makeMessages(8),
      draft: "Still waiting",
      snapshot: makeSnapshot({
        messages: makeMessages(8),
        ticket: { status: "review" },
        orchestration: { awaitingReview: true, next: ["human_review"] },
      }),
    });
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<CustomerStudio />);

    expect(screen.getByRole("textbox", { name: "Add more detail" })).toBeDisabled();
    expect(screen.getByRole("button", { name: /Send/ })).toBeDisabled();
    expect(screen.queryByRole("button", { name: "Mark as resolved" })).not.toBeInTheDocument();
  });

  it("polls silently only while human review is pending", () => {
    vi.useFakeTimers();
    try {
      const reload = vi.fn().mockResolvedValue(undefined);
      const pending = controller({
        reload,
        snapshot: makeSnapshot({
          ticket: { status: "review" },
          orchestration: { awaitingReview: true, next: ["human_review"] },
        }),
      });
      vi.mocked(useTicketController).mockReturnValue(pending);
      const { rerender } = render(<CustomerStudio />);

      act(() => vi.advanceTimersByTime(3000));
      expect(reload).toHaveBeenCalledTimes(1);
      expect(reload).toHaveBeenCalledWith({ silent: true });

      const laterReload = vi.fn().mockResolvedValue(undefined);
      vi.mocked(useTicketController).mockReturnValue(
        controller({ reload: laterReload }),
      );
      rerender(<CustomerStudio />);
      act(() => vi.advanceTimersByTime(6000));
      expect(reload).toHaveBeenCalledTimes(1);
      expect(laterReload).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it("renders the resolved title as the page heading", () => {
    const current = controller({
      snapshot: makeSnapshot({ ticket: { isResolved: true, status: "resolved" } }),
    });
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<CustomerStudio />);

    expect(
      screen.getByRole("heading", { name: "This conversation is resolved", level: 1 }),
    ).toBeVisible();
  });
});
