import { Bot, Search } from "lucide-react";

import type { ChatMessage } from "@/lib/ticket";

interface MessageListProps {
  messages: ChatMessage[];
  streamingText: string;
  activeLabel: string | null;
}

export function MessageList({ messages, streamingText, activeLabel }: MessageListProps) {
  const visibleMessages = [...messages];
  if (streamingText) {
    visibleMessages.push({
      id: "streaming-answer",
      role: "assistant",
      content: streamingText,
    });
  }

  return (
    <ol className="message-list" aria-label="Support conversation">
      {visibleMessages.map((message) => (
        <li className={`message ${message.role === "user" ? "user" : ""}`} key={message.id}>
          {message.role !== "user" && (
            <div className="message-avatar"><Bot aria-hidden="true" /></div>
          )}
          <div>
            {message.role !== "user" && <h2 className="message-author">Support specialist</h2>}
            <p className="message-content">
              {message.content}
              {message.id === "streaming-answer" && (
                <span className="typing-cursor" aria-hidden="true" />
              )}
            </p>
            {message.id === "streaming-answer" && activeLabel && (
              <div className="response-context">
                <Search aria-hidden="true" /> {activeLabel}
              </div>
            )}
          </div>
        </li>
      ))}
    </ol>
  );
}
