export function formatTicketId(ticketId: string): string {
  const normalized = ticketId.replaceAll("-", "").toUpperCase();
  return `#${normalized.slice(0, 4)}-${normalized.slice(4, 8)}`;
}

export function formatLabel(value: string | null): string {
  if (!value) {
    return "Not set";
  }
  if (value === "refund") {
    return "Refund request";
  }
  const normalized = value.replaceAll("_", " ");
  return normalized.charAt(0).toUpperCase() + normalized.slice(1);
}

export function formatRefund(amount: number | null): string {
  if (amount === null) {
    return "Not set";
  }
  return `₹${amount.toLocaleString("en-IN")}`;
}
