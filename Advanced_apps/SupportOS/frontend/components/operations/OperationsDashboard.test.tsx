import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { SUPERVISOR_TOKEN_STORAGE_KEY, getRawState } from "@/lib/api";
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

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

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
    actionPending: false,
    canRetry: false,
    retry: vi.fn().mockResolvedValue(undefined),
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
  window.sessionStorage.clear();
  window.localStorage.clear();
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

  it("disables notes and review controls while another action is pending", () => {
    const current = controller({
      actionPending: true,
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
    render(<OperationsDashboard />);

    expect(screen.getByRole("textbox", { name: "Supervisor notes" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Save notes" })).toBeDisabled();
    expect(screen.getByRole("textbox", { name: "Decision note" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Approve refund" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Reject" })).toBeDisabled();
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

  it("restores existing notes and resets the editor for a different ticket", () => {
    const current = controller({
      snapshot: makeSnapshot({
        orchestration: { supervisorNotes: "Existing investigation" },
      }),
    });
    vi.mocked(useTicketController).mockReturnValue(current);
    const { rerender } = render(<OperationsDashboard />);

    expect(screen.getByRole("textbox", { name: "Supervisor notes" })).toHaveValue(
      "Existing investigation",
    );

    vi.mocked(useTicketController).mockReturnValue(
      controller({
        ticketId: "22222222-2222-4222-8222-222222222222",
        snapshot: makeSnapshot({
          id: "22222222-2222-4222-8222-222222222222",
          orchestration: { supervisorNotes: "Different ticket notes" },
        }),
      }),
    );
    rerender(<OperationsDashboard />);

    expect(screen.getByRole("textbox", { name: "Supervisor notes" })).toHaveValue(
      "Different ticket notes",
    );
  });

  it("shows conversation creation failures in the empty state", async () => {
    const user = userEvent.setup();
    const current = controller({
      ticketId: null,
      snapshot: null,
      messages: [],
      create: vi.fn().mockRejectedValue(new Error("Network failed")),
    });
    vi.mocked(useTicketController).mockReturnValue(current);
    render(<OperationsDashboard />);

    await user.click(screen.getByRole("button", { name: "New conversation" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "A conversation could not be started. Please try again.",
    );
  });

  it("stores an Operations supervisor token in sessionStorage and refetches raw state", async () => {
    const user = userEvent.setup();
    vi.mocked(useTicketController).mockReturnValue(controller());
    render(<OperationsDashboard />);

    expect(screen.getByText("No supervisor token saved.")).toBeInTheDocument();
    expect(getRawState).not.toHaveBeenCalled();

    await user.click(screen.getByText("Raw state"));
    await waitFor(() => expect(getRawState).toHaveBeenCalledOnce());
    expect(screen.getByText(/"intent": "refund"/)).toBeInTheDocument();

    const tokenInput = screen.getByLabelText("Supervisor token");
    expect(tokenInput).toHaveAttribute("type", "password");
    await user.type(tokenInput, "supervisor-secret");
    await user.click(screen.getByRole("button", { name: "Use token" }));

    expect(window.sessionStorage.getItem(SUPERVISOR_TOKEN_STORAGE_KEY)).toBe(
      "supervisor-secret",
    );
    expect(window.localStorage.getItem(SUPERVISOR_TOKEN_STORAGE_KEY)).toBeNull();
    expect(window.location.href).not.toContain("supervisor-secret");
    expect(window.location.search).not.toContain("supervisor-secret");
    expect(screen.getByText("Supervisor token saved.")).toBeInTheDocument();
    expect(tokenInput).toHaveValue("");
    expect(document.body.textContent).not.toContain("supervisor-secret");

    // The token-version bump remounts the disclosure, so opening it again
    // refetches raw state instead of reusing the pre-token response.
    expect(screen.queryByText(/"intent": "refund"/)).not.toBeInTheDocument();
    await user.click(screen.getByText("Raw state"));
    await waitFor(() => expect(getRawState).toHaveBeenCalledTimes(2));
    expect(screen.getByText(/"intent": "refund"/)).toBeInTheDocument();
  });

  it("discards raw state returned for the previous ticket", async () => {
    const user = userEvent.setup();
    const pendingRaw = deferred<Record<string, unknown>>();
    vi.mocked(getRawState).mockReturnValue(pendingRaw.promise);
    vi.mocked(useTicketController).mockReturnValue(controller());
    const { rerender } = render(<OperationsDashboard />);
    await user.click(screen.getByText("Raw state"));

    vi.mocked(useTicketController).mockReturnValue(
      controller({
        ticketId: "22222222-2222-4222-8222-222222222222",
        snapshot: makeSnapshot({ id: "22222222-2222-4222-8222-222222222222" }),
      }),
    );
    rerender(<OperationsDashboard />);
    await act(async () => {
      pendingRaw.resolve({ intent: "refund" });
      await pendingRaw.promise;
    });

    expect(screen.queryByText(/"intent": "refund"/)).not.toBeInTheDocument();
  });
});
