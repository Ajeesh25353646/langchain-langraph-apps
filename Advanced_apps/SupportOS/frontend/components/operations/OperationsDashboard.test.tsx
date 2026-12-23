import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import {
  ApiClientError,
  SUPERVISOR_TOKEN_STORAGE_KEY,
  getRawState,
  verifySupervisorToken,
} from "@/lib/api";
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
  return { ...actual, getRawState: vi.fn(), verifySupervisorToken: vi.fn() };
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
  vi.mocked(verifySupervisorToken).mockResolvedValue({ intent: "refund" });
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

  it("shows the demo token and validates a token before storing it and refetching raw state", async () => {
    const user = userEvent.setup();
    vi.mocked(useTicketController).mockReturnValue(controller());
    render(<OperationsDashboard />);

    expect(screen.getByText("supportos-demo")).toBeVisible();
    expect(screen.getByRole("button", { name: "Use demo token" })).toBeEnabled();
    expect(getRawState).not.toHaveBeenCalled();

    await user.click(screen.getByText("Raw state"));
    await waitFor(() => expect(getRawState).toHaveBeenCalledOnce());
    expect(screen.getByText(/"intent": "refund"/)).toBeInTheDocument();

    const tokenInput = screen.getByLabelText("Supervisor token");
    expect(tokenInput).toHaveAttribute("type", "password");
    await user.type(tokenInput, "supervisor-secret");
    await user.click(screen.getByRole("button", { name: "Use token" }));

    await waitFor(() =>
      expect(window.sessionStorage.getItem(SUPERVISOR_TOKEN_STORAGE_KEY)).toBe(
        "supervisor-secret",
      ),
    );
    expect(verifySupervisorToken).toHaveBeenCalledWith(
      "11111111-1111-4111-8111-111111111111",
      "supervisor-secret",
    );
    expect(window.localStorage.getItem(SUPERVISOR_TOKEN_STORAGE_KEY)).toBeNull();
    expect(window.location.href).not.toContain("supervisor-secret");
    expect(window.location.search).not.toContain("supervisor-secret");
    expect(screen.getByText("Supervisor access connected")).toBeInTheDocument();
    expect(screen.queryByLabelText("Supervisor token")).not.toBeInTheDocument();
    expect(document.body.textContent).not.toContain("supervisor-secret");

    // The token-version bump remounts the disclosure, so opening it again
    // refetches raw state instead of reusing the pre-token response.
    expect(screen.queryByText(/"intent": "refund"/)).not.toBeInTheDocument();
    await user.click(screen.getByText("Raw state"));
    await waitFor(() => expect(getRawState).toHaveBeenCalledTimes(2));
    expect(screen.getByText(/"intent": "refund"/)).toBeInTheDocument();
  });

  it("rejects an invalid supervisor token without saving or claiming connection", async () => {
    const user = userEvent.setup();
    vi.mocked(verifySupervisorToken).mockRejectedValue(
      new ApiClientError(401, "unauthorized", "Supervisor authorization is required."),
    );
    vi.mocked(useTicketController).mockReturnValue(controller());
    render(<OperationsDashboard />);

    await user.type(screen.getByLabelText("Supervisor token"), "wrong-token");
    await user.click(screen.getByRole("button", { name: "Use token" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "That token wasn’t accepted. Use the demo token shown above.",
    );
    expect(window.sessionStorage.getItem(SUPERVISOR_TOKEN_STORAGE_KEY)).toBeNull();
    expect(screen.queryByText("Supervisor access connected")).not.toBeInTheDocument();
    expect(screen.getByText("supportos-demo")).toBeVisible();
    expect(document.body.textContent).not.toContain("wrong-token");
  });

  it("connects with the visible demo token and can reopen the token form", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText },
    });
    vi.mocked(useTicketController).mockReturnValue(controller());
    render(<OperationsDashboard />);

    await user.click(screen.getByRole("button", { name: "Copy" }));
    expect(writeText).toHaveBeenCalledWith("supportos-demo");
    expect(await screen.findByRole("button", { name: "Copied" })).toBeVisible();

    await user.click(screen.getByRole("button", { name: "Use demo token" }));
    await waitFor(() =>
      expect(window.sessionStorage.getItem(SUPERVISOR_TOKEN_STORAGE_KEY)).toBe(
        "supportos-demo",
      ),
    );
    expect(verifySupervisorToken).toHaveBeenCalledWith(
      "11111111-1111-4111-8111-111111111111",
      "supportos-demo",
    );
    expect(screen.getByText("Supervisor access connected")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Change" }));
    expect(screen.getByLabelText("Supervisor token")).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.getByText("Supervisor access connected")).toBeInTheDocument();
  });

  it("shows a failed notes save once inside the notes panel with a hidden duplicate label", async () => {
    const user = userEvent.setup();
    vi.mocked(useTicketController).mockReturnValue(
      controller({
        saveNotes: vi
          .fn()
          .mockRejectedValue(new Error("Supervisor authorization is required.")),
      }),
    );
    render(<OperationsDashboard />);

    expect(document.querySelector('label[for="supervisor-notes"]')).toHaveClass("sr-only");
    await user.type(screen.getByRole("textbox", { name: "Supervisor notes" }), "Check receipt");
    await user.click(screen.getByRole("button", { name: "Save notes" }));

    const alerts = await screen.findAllByRole("alert");
    expect(alerts).toHaveLength(1);
    expect(alerts[0]).toHaveTextContent(
      "Supervisor authorization is required. Use the demo token in the Supervisor access card.",
    );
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
