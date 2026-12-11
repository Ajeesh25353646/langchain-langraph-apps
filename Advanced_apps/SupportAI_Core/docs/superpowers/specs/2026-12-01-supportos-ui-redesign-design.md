# SupportOS UI Redesign Design

Date: 2026-12-01
Status: Approved visual direction and architecture
Project: `Advanced_apps/SupportAI_Core`

## Intent

Replace the default-looking Streamlit presentation with the approved **SupportOS** experience: a bespoke customer support workspace that makes the existing multi-agent system visible and understandable. The interface should create a strong first impression while preserving the customer, feedback, supervisor, and human-review workflows.

The user selected **Next.js + FastAPI** and approved the interactive mockup on 2026-12-01. This is a frontend and transport-layer project, not a rewrite of the LangGraph support engine.

Approved mockup:
`.superpowers/brainstorm/38285-1796123699/content/supportos-concept-01-final.html`

## Goals

- Implement the approved responsive Customer Studio and Operations screens.
- Preserve token streaming and show real node-level execution in the agent-route visualization.
- Preserve ticket identity, conversation history, manual escalation, resolution, customer feedback, supervisor notes, approval/rejection, and raw-state inspection.
- Keep `main.py` and the legacy Streamlit entry point intact.
- Add a thin FastAPI adapter suitable for a separate Python host and a frontend suitable for later Vercel deployment.
- Support keyboard interaction, reduced motion, readable contrast, mobile layouts, and intentional empty/error/completed states.
- Add deterministic API and frontend tests plus browser-based visual verification.

## Non-goals

- Deploying the app or choosing a free hosting provider in this phase.
- Model, prompt, embedding, or retrieval latency optimization in this phase.
- Replacing LangGraph, Pinecone, Presidio, the model provider, or `MemorySaver`.
- Production authentication, organizations, role-based access, or multi-replica sessions.
- A marketing landing page, fake analytics, fake ticket queues, or unsupported metrics.
- Removing or breaking the existing Streamlit app.

## Anti-goals

Do not turn the approved design into a generic admin template, a purple-gradient SaaS page, a glassmorphism showcase, or an emoji-heavy chat demo. Do not invent operational data. Do not make essential actions dependent on hover, animation, color alone, or a desktop layout.

## Constraints

- `main.py` constructs one graph at import time and starts retriever warmup in a daemon thread. Reuse that singleton; never construct a graph per request.
- `MemorySaver` is in-memory and single-process. Ticket state remains non-durable across API restarts.
- LangGraph streaming is synchronous. Blocking iteration must run off FastAPI's event loop and be bridged to an async streaming response.
- Graph messages may contain `<USER_INPUT>` wrappers and masked personal data. Return display-safe copies without mutating graph state.
- Feedback must continue to use `save_ticket_log` and its SQLite + JSONL behavior.
- The new API must preserve the user-facing behavior of the existing approval and escalation flows. Any correction required to make a flow complete must be explicit in the implementation plan and tested, not silently slipped into the UI work.
- Browser and API origins differ in development and deployment. Configure CORS through environment variables.
- Missing model credentials or retrieval failures must produce honest error states, never fabricated answers.

## Approaches Considered

### Selected: Next.js + FastAPI

Build a TypeScript frontend and thin Python streaming API around the existing graph. This gives the approved design full layout and interaction freedom and creates a natural later frontend/backend deployment split. It adds an API contract and a second local development process.

### Rejected: Streamlit-only redesign

This would be smaller, but native Streamlit widgets would constrain the approved layout, mobile behavior, and orchestration visualization and would not create a direct Vercel frontend.

### Rejected: React components embedded in Streamlit

This would combine both toolchains and iframe/state complexity while leaving the primary interaction constrained by Streamlit.

## Approved Visual System

### Palette

- Glacier page background: `#f1f5f4`
- White working surfaces: `#ffffff`
- Deep ink text and customer messages: `#15272f`
- Cobalt orchestration canvas and primary actions: `#354fc3`
- Signal amber for active/review states: `#f3c95d`
- Mint for completed/healthy states: `#a7e6cf`
- Restrained red for destructive/error actions

### Typography

- Sora for brand, headings, and compact interface emphasis.
- Source Sans 3 for conversation, body copy, forms, and general UI.
- IBM Plex Mono only for ticket IDs and comparable system identifiers.

### Composition

- Customer Studio pairs a spacious light conversation with a dense cobalt route panel.
- Operations uses a live transcript beside a prominent amber human-decision panel and compact route summary.
- The route visualization is the single bold visual element. Everything around it remains quiet and functional.
- Use the approved outlined SVG icon set and geometric route/“S” brand mark. No emoji icons.
- Use short interaction-driven transitions. The active route node may pulse; respect `prefers-reduced-motion` everywhere.

## Product Structure

- `/` - Customer Studio.
- `/operations?ticket=<id>` - Operations for the same ticket.
- `?ticket=<id>` preserves the selected ticket across refresh and route changes.
- “New conversation” creates a new UUID-backed ticket and clears transient UI state.

This is a demo control plane for one active ticket, not a global support queue.

## Customer Studio

### Header

Show the SupportOS mark, Customer Studio and Operations navigation, abbreviated active ticket, and new-conversation action. On mobile, the navigation wraps below the brand and the new-conversation control becomes a labeled icon button.

### Empty state

Include the approved headline “What can we sort out today?”, a concise explanation, three relevant prompt shortcuts, a prominent labeled composer, and the idle orchestration panel. Prompt shortcuts may populate/submit real support-domain requests. Do not insert a fake greeting into persisted ticket history.

### Active conversation

Show real user and assistant messages, a labeled composer, and a route panel with idle, active, complete, blocked, review, and error states. Show intent, priority, sentiment, and refund value only when supplied by backend state. Preserve the existing thresholds for manual escalation and resolution actions.

On mobile, the conversation comes first and orchestration becomes an inline disclosure or follows the conversation without covering the composer.

### Streaming and errors

Map real backend events to route states and streamed answer deltas. Provide a polite text announcement for phase/completion, not an announcement for every token. On failure, preserve the user's draft and show a safe retryable error in the conversation. Do not show stack traces, environment details, or claim that client disconnect cancels in-flight model work.

### Resolution and feedback

Resolution produces a designed completion panel. Positive feedback submits directly; negative feedback reveals a labeled comment form. Persist lifecycle/feedback metadata so refresh does not reset the UI. Submission feedback is explicit and duplicate submissions are rejected or handled idempotently.

## Operations

- Live transcript for the selected ticket.
- Real intent, priority, sentiment, and refund-value fields with explicit empty states.
- Current agent route and review state.
- Prominent approval/rejection panel only when human review is pending, including escalation reason and decision note.
- Supervisor notes editor with save confirmation.
- Raw state collapsed by default and redacted to an allowlisted JSON representation.

With no selected ticket, show a designed empty state and route back to Customer Studio. Do not invent global CSAT, latency, queue volume, or trends.

## Frontend Architecture

Use Next.js App Router, React, TypeScript, and hand-authored CSS with design tokens. Avoid a large UI component framework.

Suggested boundaries:

- `frontend/app/` - layouts, global styles, Customer Studio, Operations, metadata.
- `frontend/components/brand/` - mark and shared navigation/status primitives.
- `frontend/components/chat/` - empty state, messages, composer, feedback, and errors.
- `frontend/components/orchestration/` - accessible route visualization and node states.
- `frontend/components/operations/` - transcript, intelligence, notes, review, and raw state.
- `frontend/lib/` - typed API client, stream parser, ticket reducer, formatting, errors.
- `frontend/hooks/` - ticket lifecycle and streaming orchestration.
- `frontend/tests/` - parser, reducer, and component tests.

The API is authoritative for ticket/graph state. Browser-only state is limited to drafts, disclosures, connection state, and in-flight stream presentation. Do not create a second authoritative ticket store in local storage.

Use POST `fetch` with a readable stream for server-sent events. The parser must handle arbitrary chunk boundaries, multiple events per read, partial lines, malformed events, and termination without duplicating tokens.

## FastAPI Contract

Add a small `support_api.py` and transport/schema helpers that are testable with a fake graph without importing model, Presidio, Pinecone, or embedding dependencies.

Base path: `/api`.

### Ticket registry and snapshots

Use a small in-memory ticket registry alongside the existing graph checkpointer for ticket creation and presentation metadata (resolved state and feedback state). It has the same single-process lifetime as `MemorySaver`; do not present it as durable storage.

- `POST /api/tickets` creates a UUID ticket without calling the model.
- `GET /api/tickets/{ticket_id}` returns display-safe messages, allowlisted ticket fields, lifecycle/review state, and available next steps.
- Unknown or malformed IDs receive consistent JSON errors.

### `GET /api/health`

Return API status and service version. Do not claim model or retriever health unless actually checked.

### `POST /api/tickets/{ticket_id}/messages`

Accept `{ "message": "..." }`, validate empty/oversized input, and return `text/event-stream` using the existing `app.stream(..., stream_mode=["updates", "messages"], version="v2")` behavior.

Named JSON events:

- `run_started` - ticket and run identifiers.
- `node` - allowlisted node name, status, and safe label.
- `token` - incremental technical/inquiry answer delta.
- `message` - complete fallback message for non-token paths.
- `snapshot` - latest display-safe ticket state.
- `run_completed` - final status and accumulated assistant text.
- `run_failed` - safe code/message and failed stage when known.

Run the synchronous producer in a worker thread, bridge chunks through a bounded async queue, disable response buffering, and handle disconnects without leaving unbounded workers or queues. A disconnect may stop consumption but must not be described as cancellation of an in-flight provider call.

### Lifecycle and oversight endpoints

- `POST /api/tickets/{ticket_id}/resolve` stores resolved presentation state and returns the snapshot.
- `POST /api/tickets/{ticket_id}/feedback` accepts thumbs-up/down plus optional negative comment, adds these to a copy of graph state, calls `save_ticket_log`, and returns acknowledgement.
- `POST /api/tickets/{ticket_id}/escalate` preserves manual escalation behavior and returns the result.
- `POST /api/tickets/{ticket_id}/supervisor-notes` validates and saves notes.
- `POST /api/tickets/{ticket_id}/review` accepts approval boolean and note, resumes the paused graph with `Command(resume={"approved": ..., "comment": ...})`, and returns the result. This completes the intended existing approval workflow without changing `main.py`; the implementation plan includes its regression test.

### Serialization, CORS, and errors

Serialize LangChain messages into plain role/content objects at the boundary. Strip security wrappers only from display copies. Redact fields that could expose secrets or environment internals. Return consistent safe errors for validation, unknown ticket, invalid transition, graph failure, and unavailable service. Never return `.env` values, API keys, stack traces, or local paths.

## Accessibility and Responsive Requirements

- Semantic landmarks, heading order, message/event lists, real forms and buttons.
- Persistent accessible labels, visible focus, logical keyboard order, and no keyboard traps.
- Minimum 44 px touch targets for primary mobile actions.
- WCAG AA text contrast; status never conveyed by color alone.
- No horizontal overflow at 320 px; verify 390, 768, and 1440 px layouts.
- Safe wrapping for long messages, code, IDs, and errors.
- Reduced-motion and zoomed layouts remain usable.

## Testing and Verification

### Backend

Use pytest with a fake graph/stream and mocked logger. Cover ticket creation/snapshots, display-safe serialization without source mutation, validation/errors, SSE ordering and chunking, token/fallback responses, feedback logging, resolution, escalation, notes, and review transitions. No test may call a model, Pinecone, or external API.

### Frontend

Use Vitest and Testing Library for stream parsing, state reduction, composer behavior, feedback, review actions, and error recovery with mocked fetch streams.

Use Playwright against a mocked API for empty, streaming, completed, feedback, operations-empty, and pending-review states. Check desktop/tablet/mobile screenshots, console errors, keyboard focus, reduced motion, and horizontal overflow.

Run frontend lint, type checking, tests, and production build plus the bounded backend API tests. Report any real-credentials smoke test separately; never imply deterministic UI tests prove the external model flow.

## Documentation and Run Experience

Document separate API/frontend commands, environment variables, ports, CORS, the legacy Streamlit command, and the single-process `MemorySaver` limitation. Full deployment packaging belongs to the hosting phase.

## Builder Discretion

The builder may refine component names, module splits, exact SVG geometry, and spacing after screenshot review. The builder may not change the approved visual character, selected architecture, workflow semantics, API source-of-truth model, or scope boundaries without raising it first.

## Acceptance Criteria

1. Both routes reproduce the approved SupportOS visual system on desktop and mobile.
2. The first screen is bespoke and communicates support plus orchestration without fake data.
3. A user can submit a prompt, observe real progress, receive streamed/fallback text, resolve, and submit feedback.
4. A supervisor can inspect the same ticket, save notes, review pending escalation, and inspect redacted raw state.
5. Refresh and route switching retain the selected ticket through the URL and backend state.
6. Empty, error, long-content, reduced-motion, and keyboard states are intentionally designed.
7. `main.py` and the legacy Streamlit app remain intact.
8. Deterministic backend/frontend tests and production build pass; screenshots verify primary layouts.
9. Deployment and latency optimization are not silently included.

## Review Remediation Decisions (2026-12-11)

These decisions supersede conflicting reviewer suggestions and record the discussed product intent:

- **Resolved vs. review are different states.** "Resolved" is the customer-closed state that shows the feedback panel. Human review is a temporary hold: the customer cannot send new messages while it is pending, a supervisor approves or rejects, and the ticket then returns to active for the customer to continue or explicitly resolve.
- **One ticket, serialized work.** Graph execution and lifecycle mutations for the same ticket are serialized server-side. Different tickets remain independent within the single API process. Resolved, pending-review, and already-running tickets reject new messages with safe `409` conflicts.
- **Manual handoff creates the hold.** "Talk to a human representative" (offered after 8 serialized messages) immediately creates pending human review instead of only changing intent.
- **Technical escalation is agent-controlled.** The technical agent may call a `transfer_to_human(reason)` tool when it cannot safely resolve an issue; that call sets `requires_human_approval` and routes the same turn to review. Escalation is never detected by matching words in the answer text. Prose answers, state updates, and streaming are otherwise unchanged.
- **Uncertain outcomes reconcile before retry.** If a snapshot shows a request was accepted, or a lifecycle response is lost after possible acceptance, the client reloads authoritative state instead of restoring prompts or blindly retrying. "Try again" retries the actual failed action (including ticket creation).
- **Intentional non-changes.** The current visuals, colors, and target sizes stay as approved. Caught triage failures continue as general inquiry/RAG and are not surfaced as failed runs. No new visible route-level Error state is added. Authentication, deployment, durable/multi-replica storage, supervisor chat takeover, provider changes, and latency work remain outside this remediation; supervisor participation in the chat is a future planned feature.
