"use client";

import { BarChart3, MessageSquare, Plus } from "lucide-react";
import Link from "next/link";

import { formatTicketId } from "@/lib/format";

import { SupportMark } from "./SupportMark";

interface AppHeaderProps {
  view: "customer" | "operations";
  ticketId: string | null;
  onNewConversation: () => void;
}

export function AppHeader({ view, ticketId, onNewConversation }: AppHeaderProps) {
  const customerHref = ticketId ? `/?ticket=${encodeURIComponent(ticketId)}` : "/";
  const operationsHref = ticketId
    ? `/operations?ticket=${encodeURIComponent(ticketId)}`
    : "/operations";

  return (
    <header className="app-header">
      <div className="brand">
        <SupportMark className="brand-mark" />
        <div className="brand-name">
          supportOS <small>CORE</small>
        </div>
      </div>
      <nav className="header-nav" aria-label="Product views">
        <Link
          className={`nav-button ${view === "customer" ? "active" : ""}`}
          href={customerHref}
          aria-current={view === "customer" ? "page" : undefined}
        >
          <MessageSquare aria-hidden="true" /> Customer studio
        </Link>
        <Link
          className={`nav-button ${view === "operations" ? "active" : ""}`}
          href={operationsHref}
          aria-current={view === "operations" ? "page" : undefined}
        >
          <BarChart3 aria-hidden="true" /> Operations
        </Link>
      </nav>
      <div className="header-actions">
        <div className="ticket-pill">
          <span>Active ticket</span>
          <strong>{ticketId ? formatTicketId(ticketId) : "No ticket"}</strong>
        </div>
        <button
          className="new-button"
          type="button"
          aria-label="New conversation"
          onClick={onNewConversation}
        >
          <Plus aria-hidden="true" /> <span>New conversation</span>
        </button>
      </div>
    </header>
  );
}
