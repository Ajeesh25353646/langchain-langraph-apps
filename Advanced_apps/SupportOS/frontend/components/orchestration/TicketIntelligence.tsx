import { RotateCcw } from "lucide-react";

import { formatLabel, formatRefund } from "@/lib/format";
import type { TicketIntelligence as Intelligence } from "@/lib/ticket";

interface TicketIntelligenceProps {
  intelligence: Intelligence;
}

export function TicketIntelligence({ intelligence }: TicketIntelligenceProps) {
  return (
    <div className="intel-strip" aria-label="Ticket intelligence">
      <div className="intel-item">
        <span className="intel-label">Intent</span>
        <span className="intel-value">
          <RotateCcw aria-hidden="true" />
          {formatLabel(intelligence.intent)}
        </span>
      </div>
      <div className="intel-item">
        <span className="intel-label">Priority</span>
        <span className="intel-value">{formatLabel(intelligence.priority)}</span>
      </div>
      <div className="intel-item">
        <span className="intel-label">Sentiment</span>
        <span className="intel-value">
          {intelligence.sentiment && <span className="sentiment-dot" aria-hidden="true" />}
          {formatLabel(intelligence.sentiment)}
        </span>
      </div>
      <div className="intel-item">
        <span className="intel-label">Refund value</span>
        <span className="intel-value">{formatRefund(intelligence.refundAmount)}</span>
      </div>
    </div>
  );
}
