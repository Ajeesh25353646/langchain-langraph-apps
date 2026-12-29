import { readEventStream } from "./sse";
import type {
  FeedbackRating,
  SupportStreamEvent,
  TicketSnapshot,
} from "./ticket";

const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(
  /\/+$/,
  "",
);

export const SUPERVISOR_TOKEN_STORAGE_KEY = "supportos.supervisorToken";

export function getStoredSupervisorToken(): string | null {
  if (typeof window === "undefined") {
    return null;
  }
  try {
    return window.sessionStorage.getItem(SUPERVISOR_TOKEN_STORAGE_KEY) || null;
  } catch {
    return null;
  }
}

export function storeSupervisorToken(token: string): void {
  if (typeof window === "undefined") {
    return;
  }
  try {
    const value = token.trim();
    if (value) {
      window.sessionStorage.setItem(SUPERVISOR_TOKEN_STORAGE_KEY, value);
    } else {
      window.sessionStorage.removeItem(SUPERVISOR_TOKEN_STORAGE_KEY);
    }
  } catch {
    // Storage may be unavailable; supervisor calls then fail closed server-side.
  }
}

export class ApiClientError extends Error {
  constructor(
    public readonly status: number,
    public readonly code: string,
    message: string,
  ) {
    super(message);
    this.name = "ApiClientError";
  }
}

type EventCallback = (event: SupportStreamEvent) => void;

async function throwForError(response: Response): Promise<void> {
  let code = "request_failed";
  let message = `Support request failed with status ${response.status}.`;
  try {
    const body = await response.json();
    if (body?.error && typeof body.error.message === "string") {
      code = typeof body.error.code === "string" ? body.error.code : code;
      message = body.error.message;
    }
  } catch {
    // The safe status-based message remains available for non-JSON responses.
  }
  throw new ApiClientError(response.status, code, message);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, init);
  if (!response.ok) {
    await throwForError(response);
  }
  return (await response.json()) as T;
}

interface SupervisorRequestOptions {
  supervisor?: boolean;
  token?: string;
}

function supervisorHeaders(
  options?: SupervisorRequestOptions,
): Record<string, string> {
  if (options?.token) {
    return { Authorization: `Bearer ${options.token}` };
  }
  if (!options?.supervisor) {
    return {};
  }
  const token = getStoredSupervisorToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

function get<T>(path: string, options?: SupervisorRequestOptions): Promise<T> {
  const headers = supervisorHeaders(options);
  return request<T>(path, {
    method: "GET",
    ...(Object.keys(headers).length > 0 ? { headers } : {}),
  });
}

function post<T>(
  path: string,
  body?: unknown,
  options?: SupervisorRequestOptions,
): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...supervisorHeaders(options) },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
}

export function createTicket(): Promise<TicketSnapshot> {
  return post<TicketSnapshot>("/api/tickets");
}

export function getTicket(ticketId: string): Promise<TicketSnapshot> {
  return get<TicketSnapshot>(`/api/tickets/${encodeURIComponent(ticketId)}`);
}

export async function sendMessage(
  ticketId: string,
  message: string,
  onEvent: EventCallback,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(
    `${API_URL}/api/tickets/${encodeURIComponent(ticketId)}/messages`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
      signal,
    },
  );
  if (!response.ok) {
    await throwForError(response);
  }
  if (!response.body) {
    throw new ApiClientError(200, "missing_stream", "The support stream is unavailable.");
  }
  await readEventStream(response, onEvent);
}

export function resolveTicket(ticketId: string): Promise<TicketSnapshot> {
  return post<TicketSnapshot>(`/api/tickets/${encodeURIComponent(ticketId)}/resolve`);
}

export function submitFeedback(
  ticketId: string,
  rating: FeedbackRating,
  comment?: string,
): Promise<TicketSnapshot> {
  return post<TicketSnapshot>(`/api/tickets/${encodeURIComponent(ticketId)}/feedback`, {
    rating,
    ...(comment === undefined ? {} : { comment }),
  });
}

export function escalateTicket(ticketId: string): Promise<TicketSnapshot> {
  return post<TicketSnapshot>(`/api/tickets/${encodeURIComponent(ticketId)}/escalate`);
}

export function saveNotes(ticketId: string, notes: string): Promise<TicketSnapshot> {
  return post<TicketSnapshot>(
    `/api/tickets/${encodeURIComponent(ticketId)}/supervisor-notes`,
    { notes },
    { supervisor: true },
  );
}

export function reviewTicket(
  ticketId: string,
  approved: boolean,
  comment: string,
): Promise<TicketSnapshot> {
  return post<TicketSnapshot>(
    `/api/tickets/${encodeURIComponent(ticketId)}/review`,
    {
      approved,
      comment,
    },
    { supervisor: true },
  );
}

export function getRawState(ticketId: string): Promise<Record<string, unknown>> {
  return get<Record<string, unknown>>(
    `/api/tickets/${encodeURIComponent(ticketId)}/raw-state`,
    { supervisor: true },
  );
}

export function verifySupervisorToken(
  ticketId: string,
  token: string,
): Promise<Record<string, unknown>> {
  return get<Record<string, unknown>>(
    `/api/tickets/${encodeURIComponent(ticketId)}/raw-state`,
    { token },
  );
}
