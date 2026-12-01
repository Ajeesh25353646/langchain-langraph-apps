# SupportOS UI Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the approved SupportOS Next.js Customer Studio and Operations interface around the existing LangGraph engine through a tested FastAPI streaming adapter.

**Architecture:** Keep `main.py` and Streamlit unchanged. A new `support_api/` package serializes graph state, owns single-process ticket presentation metadata, translates LangGraph chunks into SSE events, and exposes lifecycle/oversight routes. A new `frontend/` Next.js app uses a typed API client and stream parser, shared ticket controller, and hand-authored CSS to implement the approved screens.

**Tech Stack:** Python 3.12+, FastAPI, Pydantic, LangGraph, pytest, Next.js App Router, React, TypeScript, `next/font`, Vitest, Testing Library, Playwright.

**Spec:** `docs/superpowers/specs/2026-12-01-supportos-ui-redesign-design.md`

## Global Constraints

- Work from `Advanced_apps/SupportAI_Core` unless a command says otherwise.
- Do not modify `main.py` or `streamlit_app.py`; reuse the compiled graph singleton through `api_server.py`.
- Preserve the approved colors `#f1f5f4`, `#ffffff`, `#15272f`, `#354fc3`, `#f3c95d`, and `#a7e6cf`, and the Sora / Source Sans 3 / IBM Plex Mono roles.
- No Tailwind or large UI framework; no fake analytics, global queue data, or emoji icons.
- Ticket state is single-process and non-durable across API restarts; do not claim otherwise.
- All deterministic tests run without model credentials, Presidio initialization, Pinecone, or external network calls.
- Never expose secrets, raw exceptions, stack traces, local paths, or unredacted graph state to the browser.
- Every task ends with its bounded tests passing and its own commit.

## Review Focus

- Fragmented, CRLF, malformed, and truncated SSE input must never duplicate or silently corrupt an answer; pin this in Tasks 2 and 4.
- Client disconnect during a run must stop further consumption without claiming to cancel an in-flight provider call; pin this in Task 2.
- Wrapped, masked, empty, list-valued, and non-text message content must serialize safely without mutating source state; pin this in Task 1.
- Duplicate feedback and review/escalation at the wrong lifecycle stage must return safe conflicts rather than duplicate logs or invalid transitions; pin this in Task 3.
- Refresh without a ticket, model failure with a nonempty draft, long content, and narrow mobile viewports must retain a usable honest UI; pin these in Tasks 6, 7, and 8.

---

### Task 1: Display-Safe Serialization and Ticket Registry

**Files:**
- Create: `support_api/__init__.py`
- Create: `support_api/errors.py`
- Create: `support_api/contracts.py`
- Create: `support_api/registry.py`
- Create: `support_api/serialization.py`
- Create: `tests/ui_api/__init__.py`
- Create: `tests/ui_api/fakes.py`
- Test: `tests/ui_api/test_registry.py`
- Test: `tests/ui_api/test_serialization.py`

**Interfaces:**
- Produces: `TicketRegistry.create() -> TicketRecord`, `.require(ticket_id)`, `.resolve(ticket_id)`, and `.submit_feedback(ticket_id, rating, comment)`.
- Produces: `StateSnapshotLike` protocol with `.values`, `.next`, and `.tasks`, plus `build_snapshot(ticket: TicketRecord, state: StateSnapshotLike | None) -> TicketSnapshot` and `build_raw_state(state) -> dict`.
- Produces: `TicketSnapshot` with `ticket`, `messages`, `intelligence`, and `orchestration`. `ticket` has `id`, `shortId`, `status`, `isResolved`, `feedbackSubmitted`, `createdAt`; `intelligence` has `intent`, `priority`, `sentiment`, `refundAmount`, `issueDescription`; `orchestration` has `next`, `awaitingReview`, `escalationNotes`.
- Produces: `MessagePayload {message}`, `FeedbackPayload {rating, comment?}`, `NotesPayload {notes}`, and `ReviewPayload {approved, comment}` with trimmed length limits of 4,000 / 4,000 / 10,000 / 4,000 characters respectively.

- [ ] **Step 1: Write failing registry and serialization tests**

Cover UUID creation, unknown IDs, resolve persistence, duplicate feedback conflict, and negative comment storage. Use real `HumanMessage` and `AIMessage` plus the fake state from `tests/ui_api/fakes.py` to assert:

```python
snapshot["ticket"]["status"] == "review"
snapshot["messages"] == [{"id": "human-1", "role": "user", "content": "[NAME] needs help"}]
snapshot["intelligence"]["refundAmount"] == 1250.0
snapshot["orchestration"]["awaitingReview"] is True
source.values["messages"][0].content == "<USER_INPUT>\n[NAME] needs help\n</USER_INPUT>"
"api_key" not in build_raw_state(source)
```

Also cover empty content, content blocks containing non-text entries, no graph state, `next=("human_review",)`, and interrupt reason extraction.

- [ ] **Step 2: Run the tests and verify the interfaces are missing**

Run: `python -m pytest tests/ui_api/test_registry.py tests/ui_api/test_serialization.py -q`
Expected: collection/import failure because `support_api` does not exist.

- [ ] **Step 3: Implement the contracts, errors, registry, and serializers**

Use a thread-safe in-memory registry and UTC ISO timestamps. `TicketRecord` contains `id`, `created_at`, `resolved`, `rating`, and `feedback_comment`. Derive status exactly as: `resolved` when `ticket.resolved` is true, otherwise `review` when review is pending, otherwise `active`.

Serialize messages as `{id, role, content}` with roles `user`, `assistant`, or `system`; use the LangChain message ID or stable fallback `message-<index>`. Strip only outer `<USER_INPUT>` wrappers from display copies. Extract text blocks from list content and ignore non-text blocks. Allowlist intelligence and orchestration fields. `build_raw_state` permits only `ticket_id`, `customer_id`, `intent`, `priority`, `sentiment`, `refund_amount`, `issue_description`, `resolution`, `requires_human_approval`, `is_approved`, `is_resolved`, `is_blocked`, `escalation_notes`, `summary`, `user_rating`, `user_feedback`, `supervisor_notes`, plus display-safe messages.

Define `ApiError(status_code, code, message)`, `UnknownTicketError`, and `TicketConflictError` for Task 3.

- [ ] **Step 4: Run the bounded tests**

Run: `python -m pytest tests/ui_api/test_registry.py tests/ui_api/test_serialization.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add support_api tests/ui_api
git commit -m "feat: add safe support ticket serialization"
```

### Task 2: LangGraph Event Translation and Async SSE Bridge

**Files:**
- Create: `support_api/streaming.py`
- Test: `tests/ui_api/test_streaming.py`

**Interfaces:**
- Consumes: `build_snapshot` and `TicketRecord` from Task 1.
- Produces: `StreamEvent(name: str, data: dict)` and `encode_sse(event) -> bytes`.
- Produces: `iter_message_events(graph, ticket, prompt, snapshot_provider) -> Iterator[StreamEvent]`.
- Produces: `async_sse_bytes(producer: Callable[[threading.Event], Iterator[bytes]]) -> AsyncIterator[bytes]` for Task 3.

- [ ] **Step 1: Write failing pure-translation and bridge tests**

Assert this exact sequence shape for a technical run: `run_started`, completed `guardrail`, completed `triage`, active `technical`, two `token` events, `snapshot`, `run_completed`. Assert an off-topic run with no tokens emits one full fallback `message`, never an empty answer.

Test blocked guardrails, inquiry tokens, graph exceptions becoming safe `run_failed`, SSE JSON encoding, and arbitrary producer completion. Include a cancellation test whose producer yields once, waits for the bridge to stop, and then records that its `threading.Event` was set; the expected result is no further chunks consumed and no claim of provider cancellation.

- [ ] **Step 2: Run the tests and verify failure**

Run: `python -m pytest tests/ui_api/test_streaming.py -q`
Expected: import failure for `support_api.streaming`.

- [ ] **Step 3: Implement event translation and SSE encoding**

Use the existing call `graph.stream({"messages": [HumanMessage(content=prompt)]}, config, stream_mode=["updates", "messages"], version="v2")`. Only `technical` and `inquiry` message chunks produce token deltas. Node updates produce safe labels and `nextNode` derived from the graph route; do not forward raw node state.

At completion, use the latest AI message only when no tokens were emitted. Emit the Task 1 snapshot and accumulated answer. Log exceptions server-side but emit only `{"code":"graph_run_failed","message":"The support agent could not complete this run."}`.

`encode_sse` emits `event: <name>\ndata: <compact JSON>\n\n` in UTF-8.

- [ ] **Step 4: Implement the bounded async bridge**

Run the synchronous producer in one worker thread. Bridge through a bounded `asyncio.Queue`, apply backpressure, and set a disconnect event on async cancellation. Ensure a producer blocked between chunks can finish and a client disconnect cannot leave an unbounded queue. Do not attempt to cancel an in-flight LangGraph/provider call.

- [ ] **Step 5: Run the bounded tests**

Run: `python -m pytest tests/ui_api/test_streaming.py -q`
Expected: all pass, including cancellation and fallback cases.

- [ ] **Step 6: Commit**

```bash
git add support_api/streaming.py tests/ui_api/test_streaming.py
git commit -m "feat: stream LangGraph runs as server-sent events"
```

### Task 3: FastAPI Routes and Workflow Transitions

**Files:**
- Create: `support_api/app.py`
- Create: `api_server.py`
- Modify: `requirements.txt`
- Create: `requirements-dev.txt`
- Test: `tests/ui_api/test_api_routes.py`
- Test: `tests/ui_api/test_api_workflows.py`

**Interfaces:**
- Consumes: Tasks 1–2 registry, snapshots, errors, and `async_sse_bytes`.
- Produces: `create_app(graph, ticket_logger, allowed_origins=None, registry=None) -> FastAPI`.
- Produces: `/api/health`, ticket CRUD/stream/lifecycle routes, and `/api/tickets/{id}/raw-state` consumed by Task 4.
- Produces: consistent errors `{"error":{"code":"...","message":"..."}}`.

- [ ] **Step 1: Add bounded dependencies and write failing route tests**

Add `fastapi>=0.115,<1`, `uvicorn>=0.30,<1` to `requirements.txt`; `requirements-dev.txt` includes `-r requirements.txt`, `httpx>=0.27,<1`, `pytest>=8,<10`, and `pytest-asyncio>=0.24,<2`.

Using `fastapi.testclient.TestClient` and the fake graph, test health, create/get, empty and overlong message validation, SSE headers/events, allowed/disallowed CORS origins, and safe unknown-ticket errors.

Workflow tests assert:

- Resolve survives a subsequent GET.
- Thumbs-down feedback calls the mocked logger with `user_rating` and `user_feedback`; a duplicate returns 409 and one logger call total.
- Escalation calls `update_state(config, {"intent":"technical_issue"}, as_node="triage")`.
- Notes call `update_state` with `supervisor_notes`.
- Review calls `graph.invoke` with a LangGraph `Command` whose `.resume == {"approved": True, "comment": "Verified"}` on the same thread config, then returns the resumed snapshot.
- Review without a pending interrupt returns 409 and never invokes the graph.
- Raw state is allowlisted and contains no credential fixture.

- [ ] **Step 2: Run the route tests and verify failure**

Run: `python -m pytest tests/ui_api/test_api_routes.py tests/ui_api/test_api_workflows.py -q`
Expected: import failure for `support_api.app`.

- [ ] **Step 3: Implement the app factory and routes**

Create a graph per app only through the supplied `graph` argument; tests supply a fake. `api_server.py` imports `main.app` once and calls `create_app` with `save_ticket_log`. Parse `SUPPORTAI_CORS_ORIGINS` as comma-separated exact origins, defaulting to `http://localhost:3000` and `http://127.0.0.1:3000`; use `allow_credentials=False` and explicit GET/POST methods/headers.

Register an `ApiError` handler and safe validation handler. Return `StreamingResponse` with `text/event-stream`, `Cache-Control: no-cache`, `Connection: keep-alive`, and `X-Accel-Buffering: no`.

Review uses `Command(resume={"approved": payload.approved, "comment": payload.comment})` only while `human_review` is pending. This deliberately completes the intended legacy approval flow without editing `main.py`.

- [ ] **Step 4: Run all backend UI tests**

Run: `python -m pytest tests/ui_api -q`
Expected: all pass with zero external calls.

- [ ] **Step 5: Commit**

```bash
git add api_server.py support_api requirements.txt requirements-dev.txt tests/ui_api
git commit -m "feat: expose SupportAI workflows through FastAPI"
```

### Task 4: Next.js Tooling, Typed API Client, and SSE Parser

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/tsconfig.json`
- Create: `frontend/next.config.ts`
- Create: `frontend/eslint.config.mjs`
- Create: `frontend/vitest.config.ts`
- Create: `frontend/vitest.setup.ts`
- Create: `frontend/lib/ticket.ts`
- Create: `frontend/lib/api.ts`
- Create: `frontend/lib/sse.ts`
- Test: `frontend/lib/sse.test.ts`
- Test: `frontend/lib/api.test.ts`

**Interfaces:**
- Consumes: Task 3 HTTP and event contracts.
- Produces: TypeScript `TicketSnapshot`, `ChatMessage`, `NodeStatus`, and `SupportStreamEvent` matching Tasks 1–2.
- Produces: `createSseParser(onEvent)` with `.push(text)` and `.end()`, plus `readEventStream(response, onEvent)`.
- Produces: `createTicket(): Promise<TicketSnapshot>`, `getTicket(id)`, `sendMessage(id, message, onEvent, signal?)`, `resolveTicket(id)`, `submitFeedback(id, rating, comment?)`, `escalateTicket(id)`, `saveNotes(id, notes)`, `reviewTicket(id, approved, comment)`, and `getRawState(id): Promise<Record<string, unknown>>`; snapshot-returning actions use `Promise<TicketSnapshot>`, `sendMessage` uses `Promise<void>`.
- Produces: `NodeStatus = "idle" | "active" | "complete" | "review" | "blocked" | "error"` and `SupportNode = "guardrail" | "pii_detection" | "summarize" | "triage" | "technical" | "inquiry" | "escalation" | "off_topic" | "human_review" | "respond"`.

- [ ] **Step 1: Scaffold the frontend and add test scripts**

Use the current official App Router TypeScript scaffold without Tailwind or nested git:

```bash
npx create-next-app@latest frontend --yes --ts --app --eslint --no-tailwind --use-npm --import-alias "@/*" --disable-git --no-agent-feedback
```

Add `lucide-react`; add Vitest, jsdom, Testing Library, and Playwright development dependencies. Commit the generated lockfile. Add scripts `typecheck: tsc --noEmit`, `test: vitest run`, and `test:e2e: playwright test` while retaining `dev`, `build`, `start`, and `lint`.

- [ ] **Step 2: Write failing parser and client tests**

Feed one complete event split after every possible byte boundary, two events in one read, CRLF input, comments/heartbeats, and multiline data. Assert one parsed event per source event and no duplicate tokens. Malformed JSON and truncated final events raise `StreamProtocolError`. Client tests mock `fetch`, assert URLs/payloads, reject non-OK responses with safe `ApiClientError`, and require a readable body for `sendMessage`.

- [ ] **Step 3: Run frontend tests and typecheck to verify failure**

Run: `npm --prefix frontend test -- lib/sse.test.ts lib/api.test.ts && npm --prefix frontend run typecheck`
Expected: FAIL because `lib/ticket.ts`, `lib/sse.ts`, and `lib/api.ts` are absent.

- [ ] **Step 4: Implement types, parser, and API client**

Use `NEXT_PUBLIC_API_URL`, default `http://localhost:8000`, with trailing slashes removed. `readEventStream` decodes with `TextDecoder(..., {stream:true})`, flushes the decoder, and calls `.end()`. Ignore blank keepalive blocks and `:` comments; reject invalid event JSON and unfinished event blocks.

- [ ] **Step 5: Run tests, typecheck, and lint**

Run: `npm --prefix frontend test -- lib/sse.test.ts lib/api.test.ts && npm --prefix frontend run typecheck && npm --prefix frontend run lint`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add frontend/package.json frontend/package-lock.json frontend/tsconfig.json frontend/next.config.ts frontend/eslint.config.mjs frontend/vitest.config.ts frontend/vitest.setup.ts frontend/lib
git commit -m "feat: add typed SupportOS streaming client"
```

### Task 5: SupportOS Visual System and Shared Components

**Files:**
- Create: `frontend/app/layout.tsx`
- Create: `frontend/app/globals.css`
- Create: `frontend/app/icon.svg`
- Create: `frontend/components/brand/SupportMark.tsx`
- Create: `frontend/components/brand/AppHeader.tsx`
- Create: `frontend/components/orchestration/AgentRoute.tsx`
- Create: `frontend/components/orchestration/TicketIntelligence.tsx`
- Create: `frontend/lib/format.ts`
- Test: `frontend/components/orchestration/AgentRoute.test.tsx`
- Test: `frontend/components/brand/AppHeader.test.tsx`

**Interfaces:**
- Consumes: Task 4 snapshot and node types.
- Produces: `AppHeader({view, ticketId, onNewConversation})` with `/` and `/operations?ticket=<id>` links.
- Produces: `AgentRoute({nodeStates, activeLabel, compact?})` and `TicketIntelligence({intelligence})` for both product routes.

- [ ] **Step 1: Write failing shared-component tests**

Assert ordered route stages, text equivalents for `idle`, `active`, `complete`, `review`, `blocked`, and `error`, and compact route accessibility. Assert empty intelligence renders “Not set,” refund `1250` renders `₹1,250`, the mobile new-conversation button has an accessible name, and Operations links preserve the ticket ID.

- [ ] **Step 2: Run the tests and verify failure**

Run: `npm --prefix frontend test -- components/orchestration/AgentRoute.test.tsx components/brand/AppHeader.test.tsx`
Expected: FAIL because the components do not exist.

- [ ] **Step 3: Implement fonts, tokens, header, route, and intelligence**

Use `next/font/google` with `Sora`, `Source_Sans_3`, and `IBM_Plex_Mono` (`500` weight for mono), self-hosted by Next at build time. Port the approved CSS geometry and responsive behavior from the mockup, using semantic tokens rather than inline hex values in components. Use Lucide icons and an inline SVG brand mark.

`AgentRoute` is an ordered list with visible stage labels/status text; color and motion are supplementary. Respect `prefers-reduced-motion` and provide visible focus states and 44 px primary touch targets.

- [ ] **Step 4: Run component tests, typecheck, and lint**

Run: `npm --prefix frontend test -- components/orchestration/AgentRoute.test.tsx components/brand/AppHeader.test.tsx && npm --prefix frontend run typecheck && npm --prefix frontend run lint`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add frontend/app frontend/components frontend/lib/format.ts
git commit -m "feat: add the SupportOS visual system"
```

### Task 6: Customer Studio and Shared Ticket Controller

**Files:**
- Create: `frontend/app/page.tsx`
- Create: `frontend/hooks/useTicketController.ts`
- Create: `frontend/hooks/runReducer.ts`
- Create: `frontend/components/chat/CustomerStudio.tsx`
- Create: `frontend/components/chat/Composer.tsx`
- Create: `frontend/components/chat/MessageList.tsx`
- Create: `frontend/components/chat/ResolutionPanel.tsx`
- Test: `frontend/hooks/runReducer.test.ts`
- Test: `frontend/hooks/useTicketController.test.tsx`
- Test: `frontend/components/chat/CustomerStudio.test.tsx`

**Interfaces:**
- Consumes: Tasks 4–5 client, event, header, route, and intelligence interfaces.
- Produces: `RunState {status: "idle" | "running" | "complete" | "error", draftAnswer: string, activeNode: SupportNode | null, nodeStates: Record<SupportNode, NodeStatus>, error: string | null}` and reducer actions matching the SSE event names.
- Produces: `useTicketController({initialTicketId, autoCreate})` returning `ticketId`, `snapshot`, `messages`, `run`, `error`, `create`, `reload`, `sendMessage`, `resolve`, `submitFeedback`, `escalate`, `saveNotes`, and `review`.
- Produces: Customer Studio at `/?ticket=<id>`; Operations reuses the same controller in Task 7.

- [ ] **Step 1: Write failing reducer, controller, and screen tests**

Reducer tests pin optimistic user append, node transitions, token deltas, snapshot replacement without duplicate messages, fallback messages, `run_completed`, and safe `run_failed` with draft preservation.

Controller tests mock Task 4 API functions and cover create-on-empty (exactly once under React StrictMode), load-from-URL, refresh, stream failure, and new conversation. Screen tests cover prompt shortcut submission, Enter vs Shift+Enter, thresholds of 8 messages for escalation and 4 for resolution, positive feedback, negative feedback comment, and completion after refresh.

- [ ] **Step 2: Run the tests and verify failure**

Run: `npm --prefix frontend test -- hooks/runReducer.test.ts hooks/useTicketController.test.tsx components/chat/CustomerStudio.test.tsx`
Expected: FAIL because the hook and screen do not exist.

- [ ] **Step 3: Implement the controller and reducer**

Keep the API snapshot authoritative. Use temporary IDs only for optimistic messages and replace them on snapshots. Ignore late events from a previous ticket/run. Creating a ticket updates the returned `ticketId`; Customer Studio reflects it into the URL with `router.replace`. New conversation aborts the client stream reader, clears run UI, and creates a new ID without asserting provider cancellation.

- [ ] **Step 4: Implement the approved Customer Studio**

Wrap the client screen in Suspense at `app/page.tsx`. Implement the approved headline, three support prompts, labeled composer, privacy copy, message list, live route, and resolution/feedback flow. Keep the user draft after errors, expose retry, and announce phases through one polite live region rather than every token.

- [ ] **Step 5: Run Customer Studio tests, typecheck, and lint**

Run: `npm --prefix frontend test -- hooks components/chat && npm --prefix frontend run typecheck && npm --prefix frontend run lint`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add frontend/app/page.tsx frontend/hooks frontend/components/chat
git commit -m "feat: build the SupportOS customer studio"
```

### Task 7: Operations Dashboard and Human Review

**Files:**
- Create: `frontend/app/operations/page.tsx`
- Create: `frontend/components/operations/OperationsDashboard.tsx`
- Create: `frontend/components/operations/TranscriptPanel.tsx`
- Create: `frontend/components/operations/ReviewPanel.tsx`
- Create: `frontend/components/operations/NotesPanel.tsx`
- Create: `frontend/components/operations/RawStateDisclosure.tsx`
- Test: `frontend/components/operations/OperationsDashboard.test.tsx`

**Interfaces:**
- Consumes: Task 6 controller and Tasks 4–5 shared components.
- Produces: `/operations?ticket=<id>` with transcript, intelligence, route, notes, review, and lazy raw-state inspection.

- [ ] **Step 1: Write failing Operations tests**

Cover no-ticket empty state, real ticket fields, no fabricated metrics, notes save confirmation, lazy raw-state fetch on expansion, pending review with reason, approve/reject payloads, successful resumed snapshot, and safe review failure. Assert the review panel is absent when `awaitingReview` is false.

- [ ] **Step 2: Run the tests and verify failure**

Run: `npm --prefix frontend test -- components/operations/OperationsDashboard.test.tsx`
Expected: FAIL because Operations does not exist.

- [ ] **Step 3: Implement the dashboard**

Reuse `useTicketController({initialTicketId, autoCreate:false})`; never create a ticket merely by opening Operations. Fetch raw state only when requested. Render the approved amber decision panel only during review, use one decision-note field, disable duplicate decisions while saving, and replace the snapshot with the resumed graph result.

- [ ] **Step 4: Run Operations and full unit tests**

Run: `npm --prefix frontend test && npm --prefix frontend run typecheck && npm --prefix frontend run lint`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add frontend/app/operations frontend/components/operations
git commit -m "feat: add SupportOS supervisor operations"
```

### Task 8: Browser Verification, Documentation, and Final Gates

**Files:**
- Create: `frontend/playwright.config.ts`
- Create: `frontend/e2e/supportos.spec.ts`
- Create: `frontend/e2e/fixtures.ts`
- Modify: `README.md`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: all previous routes and test fixtures.
- Produces: repeatable mocked-browser coverage and local run documentation.

- [ ] **Step 1: Write Playwright journeys and fixtures**

Mock ticket creation, snapshots, SSE streams, feedback, notes, raw state, and review. Configure Playwright with `baseURL: "http://127.0.0.1:3000"` and a `webServer` running `npm run dev -- --port 3000` from `frontend/`, reusing an existing server outside CI. Cover welcome, live streaming, completed/negative-feedback, Operations empty, and pending-review journeys at 1440×1000, 768×1024, and 390×844. Assert `document.documentElement.scrollWidth <= innerWidth`, accessible button names, visible focus, reduced-motion rendering, no browser console errors, and long-message wrapping. Save screenshots under ignored Playwright output.

- [ ] **Step 2: Run browser tests against the frontend**

Run: `npm --prefix frontend run test:e2e`
Expected: all journeys pass without Python or external services.

- [ ] **Step 3: Document local development and ignore generated output**

README must include `uvicorn api_server:app --reload --port 8000`, `npm --prefix frontend run dev`, `NEXT_PUBLIC_API_URL`, `SUPPORTAI_CORS_ORIGINS`, the legacy Streamlit command, test commands, and the explicit single-process/non-durable `MemorySaver` limitation. Add `frontend/node_modules/`, `frontend/.next/`, `frontend/test-results/`, and `frontend/playwright-report/` to `.gitignore`.

- [ ] **Step 4: Run every deterministic gate**

Run:

```bash
python -m pytest tests/ui_api -q
npm --prefix frontend test
npm --prefix frontend run typecheck
npm --prefix frontend run lint
npm --prefix frontend run build
npm --prefix frontend run test:e2e
```

Expected: all pass. Inspect desktop/tablet/mobile screenshots against the approved mockup. Optionally run a real-credentials API smoke test separately and report its result separately; do not substitute it for deterministic tests.

- [ ] **Step 5: Update repository context artifacts**

Run: `graphify update .` from the repository root if the existing graph is available; if no graph exists, report that there was nothing to update rather than creating one.

- [ ] **Step 6: Commit**

```bash
git add README.md .gitignore frontend/playwright.config.ts frontend/e2e docs/superpowers
git commit -m "test: verify and document the SupportOS experience"
```

## Completion Check

- [ ] All task commits are present and no checkbox remains open.
- [ ] `main.py` and `streamlit_app.py` are unchanged.
- [ ] No secret, raw exception, or unsupported metric appears in browser output.
- [ ] Approval resumes the interrupted graph with the documented `Command` payload.
- [ ] The final UI matches the approved SupportOS mockup at all three target widths.
- [ ] Deployment and latency research remain explicitly outside this branch.
