import type { ReactNode } from "react";

import { MessageList } from "@/components/chat/MessageList";
import type { ChatMessage } from "@/lib/ticket";

interface TranscriptPanelProps {
  ticketId: string;
  messages: ChatMessage[];
  streamingText: string;
  activeLabel: string | null;
  children?: ReactNode;
}

export function TranscriptPanel({
  ticketId,
  messages,
  streamingText,
  activeLabel,
  children,
}: TranscriptPanelProps) {
  return (
    <section className="transcript-panel" aria-labelledby="transcript-title">
      <div className="section-heading">
        <h2 id="transcript-title">Live transcript</h2>
        <span>Ticket {ticketId.slice(0, 8).toUpperCase()}</span>
      </div>
      <MessageList
        messages={messages}
        streamingText={streamingText}
        activeLabel={activeLabel}
      />
      {children}
    </section>
  );
}
