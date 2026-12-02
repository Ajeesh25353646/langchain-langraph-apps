import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { getRawState } from "@/lib/api";
import { createInitialRunState } from "@/hooks/runReducer";
import { useTicketController } from "@/hooks/useTicketController";
import { makeMessages, makeSnapshot } from "@/tests/fixtures";

import { OperationsDashboard } from "./OperationsDashboard";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/hooks/useTicketController", () => ({
  useTicketController: vi.fn(),
}));

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return { ...actual, getRawState: vi.fn() };
});

function controller(
  overrides: Partial<ReturnType<typeof useTicketController>> = {},
): ReturnType<typeof useTicketController> {
  return {
    ticketId: "11111111-1111-4111-8111-111111111111",
    snapshot: makeSnapshot({ messages: makeMessages(2) }),
    messages: makeMessages(2),
    draft: "",
    setDraft: vi.fn(),
    run: createInitialRunState(),
    error: null,
    loading: false,
    create: vi.fn(),
    reload: vi.fn(),
    sendMessage: vi.fn(),
    resolve: vi.fn(),
    submitFeedback: vi.fn(),
    escalate: vi.fn(),
    saveNotes: vi.fn(),
    review: vi.fn(),
    ...overrides,
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(getRawState).mockResolvedValue({ intent: "refund" });
});

describe("OperationsDashboard", () => {
  it("shows an honest no-ticket empty state without creating one", () => {
    const current = controller({ ticketId: null, snapshot: null, messages: [] });
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<OperationsDashboard />);

    expect(screen.getByRole("heading", { name: "No ticket selected" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Start a conversation" })).toHaveAttribute(
      "href",
      "/",
    );
    expect(current.create).not.toHaveBeenCalled();
  });

  it("shows real ticket data, saves notes, and loads raw state only on request", async () => {
    const user = userEvent.setup();
    const current = controller({
      snapshot: makeSnapshot({
        messages: makeMessages(2),
        intelligence: {
          intent: "refund",
          priority: "high",
          sentiment: "frustrated",
          refundAmount: 1250,
        },
      }),
    });
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<OperationsDashboard />);

    expect(screen.getByText("Refund request")).toBeInTheDocument();
    expect(screen.getByText("₹1,250")).toBeInTheDocument();
    expect(screen.queryByText(/CSAT|Queue volume/)).not.toBeInTheDocument();

    await user.type(screen.getByRole("textbox", { name: "Supervisor notes" }), "Check receipt");
    await user.click(screen.getByRole("button", { name: "Save notes" }));
    expect(current.saveNotes).toHaveBeenCalledWith("Check receipt");
    expect(screen.getByText("Notes saved.")).toBeInTheDocument();

    expect(getRawState).not.toHaveBeenCalled();
    await user.click(screen.getByText("Raw state"));
    await waitFor(() => expect(getRawState).toHaveBeenCalledOnce());
    expect(screen.getByText(/"intent": "refund"/)).toBeInTheDocument();
  });

  it("submits approval and rejection with one decision note", async () => {
    const user = userEvent.setup();
    const current = controller({
      snapshot: makeSnapshot({
        messages: makeMessages(2),
        orchestration: {
          awaitingReview: true,
          next: ["human_review"],
          escalationNotes: "Refund exceeds the autonomous limit.",
        },
      }),
    });
    vi.mocked(useTicketController).mockReturnValue(current);
    const { rerender } = render(<OperationsDashboard />);

    expect(screen.getByText("Your decision is needed")).toBeInTheDocument();
    expect(screen.getByText(/Refund exceeds the autonomous limit/)).toBeInTheDocument();
    await user.type(screen.getByRole("textbox", { name: "Decision note" }), "Verified");
    await user.click(screen.getByRole("button", { name: "Approve refund" }));
    expect(current.review).toHaveBeenCalledWith(true, "Verified");
    await user.click(screen.getByRole("button", { name: "Reject" }));
    expect(current.review).toHaveBeenCalledWith(false, "Verified");

    vi.mocked(useTicketController).mockReturnValue(controller());
    rerender(<OperationsDashboard />);
    expect(screen.queryByText("Your decision is needed")).not.toBeInTheDocument();
  });

  it("shows a safe review failure without hiding the form", async () => {
    const user = userEvent.setup();
    const current = controller({
      snapshot: makeSnapshot({
        orchestration: {
          awaitingReview: true,
          next: ["human_review"],
          escalationNotes: "Manual authorization required.",
        },
      }),
      review: vi.fn().mockRejectedValue(new Error("Review could not be saved.")),
    });
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<OperationsDashboard />);

    await user.click(screen.getByRole("button", { name: "Approve refund" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Review could not be saved.");
    expect(screen.getByRole("button", { name: "Approve refund" })).toBeEnabled();
  });
});
