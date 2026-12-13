import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { AppHeader } from "./AppHeader";

const ticketId = "11111111-1111-4111-8111-111111111111";

describe("AppHeader", () => {
  it("preserves the ticket in Operations navigation", () => {
    render(
      <AppHeader view="customer" ticketId={ticketId} onNewConversation={vi.fn()} />,
    );

    expect(screen.getByRole("link", { name: "Operations" })).toHaveAttribute(
      "href",
      `/operations?ticket=${ticketId}`,
    );
    expect(screen.getByRole("link", { name: "Customer studio" })).toHaveAttribute(
      "aria-current",
      "page",
    );
  });

  it("keeps an accessible new-conversation action on mobile", async () => {
    const user = userEvent.setup();
    const onNewConversation = vi.fn();
    render(
      <AppHeader view="operations" ticketId={null} onNewConversation={onNewConversation} />,
    );

    const button = screen.getByRole("button", { name: "New conversation" });
    await user.click(button);

    expect(onNewConversation).toHaveBeenCalledOnce();
    expect(screen.getByRole("link", { name: "Operations" })).toHaveAttribute(
      "href",
      "/operations",
    );
  });
});
