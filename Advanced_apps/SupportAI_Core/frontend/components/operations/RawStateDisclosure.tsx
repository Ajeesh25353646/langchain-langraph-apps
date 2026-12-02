"use client";

import { ChevronDown } from "lucide-react";
import { useState } from "react";

import { getRawState } from "@/lib/api";

interface RawStateDisclosureProps {
  ticketId: string;
}

export function RawStateDisclosure({ ticketId }: RawStateDisclosureProps) {
  const [rawState, setRawState] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function load(open: boolean) {
    if (!open || rawState || loading) {
      return;
    }
    setLoading(true);
    setError(null);
    try {
      setRawState(await getRawState(ticketId));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Raw state is unavailable.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <details
      className="raw-state-panel"
      onToggle={(event) => void load(event.currentTarget.open)}
    >
      <summary>Raw state <ChevronDown aria-hidden="true" /></summary>
      <div className="raw-state-content">
        {loading && <p role="status">Loading raw state…</p>}
        {error && <p className="inline-error" role="alert">{error}</p>}
        {rawState && <pre>{JSON.stringify(rawState, null, 2)}</pre>}
      </div>
    </details>
  );
}
