# SupportOS Review Remediation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for pending implementation steps.

**Goal:** Fix the demonstrated SupportOS ticket-lifecycle, review-entry, retry, and stale-state defects without changing the approved visuals, triage fallback, or deployment scope.

**Architecture:** Keep the existing LangGraph/FastAPI/Next.js boundaries. Add one server-side per-ticket execution semaphore in `TicketRegistry`, enforce lifecycle admission in FastAPI, make technical escalation use an explicit structured flag propagated through the existing graph, and teach the shared frontend controller to reconcile uncertain outcomes before retry. Customer Studio polls silently only while human review is pending.

**Tech Stack:** Python, FastAPI, LangGraph, pytest, Next.js App Router, React, TypeScript, Vitest, Testing Library, Playwright.

**Spec:** `Advanced_apps/SupportAI_Core/docs/superpowers/specs/2026-12-01-supportos-ui-redesign-design.md`, as supplemented by the dated remediation decisions in this plan.

## Global Constraints

- Work from `Advanced_apps/SupportAI_Core` unless a command says otherwise.
- Base implementation is `aa154b3`; do not redo the hydration cleanup (`c684d52`) or ticket-creation rejection handling (`aa154b3`).
- Preserve the current visuals exactly for this remediation: keep `#f3c95d`, keep 40px navigation/retry targets, and do not apply the tested `#f5d06f`/44px variant.
- Human review is a temporary hold, not resolution. Approval or rejection returns the ticket to active; resolution remains the customer’s explicit action and then shows the existing feedback panel.
- Resolved tickets reject new messages with `409 ticket_resolved`; pending-review tickets reject new messages with `409 review_pending`; a second active message for one ticket rejects with `409 ticket_run_in_progress`.
- Different tickets may run concurrently. Conflicting work for the same ticket is serialized server-side.
- Refund review threshold remains: missing/zero amount or amount `> 1000` requires review; `0 < amount <= 1000` may auto-process.
- Technical escalation must use an explicit structured `requires_human_approval` flag. Do not detect escalation by regex/substring matching in free-form answer text.
- Manual human handoff remains user-controlled after the existing frontend threshold of 8 serialized messages; clicking it creates the pending-review hold.
- Triage failure fallback remains intentional: caught triage failures continue as general inquiry/RAG and are not marked as failed runs for this remediation.
- Do not add a new visible route-level Error state and do not change `AgentRoute`/`runReducer` for the null-stage finding.
- Do not add authentication, deployment infrastructure, durable storage, multi-replica support, provider changes, or latency work.
- Deterministic tests must not call external providers or initialize Presidio/Pinecone/model dependencies through `main.py`.
- Never expose secrets, raw exceptions, stack traces, local paths, or unredacted graph state to the browser.
- Every task ends with its bounded tests passing and its own commit.

## Review Focus

- A direct API call, second tab, or second client sending to a resolved, pending-review, or already-running ticket must receive a safe `409` and must not invoke `graph.stream`.
- A stream that delivers an authoritative snapshot and then truncates must reload/reconcile and must not restore the submitted prompt for duplicate submission.
- Overlapping same-ticket notes/review/resolve/feedback/escalate actions must not let an older response overwrite newer authoritative state.
- Technical prose containing “escalation” or “cannot resolve” without the structured flag must not escalate; structured `requires_human_approval=true` must hold the ticket for review.
- A Customer Studio left open during pending review must poll silently, unlock after the supervisor decision, and refresh its transcript without a manual page reload.

## File Structure

- `support_api/registry.py` — ticket records, lifecycle metadata lock, and the new per-ticket execution semaphore.
- `support_api/app.py` — HTTP lifecycle admission, execution-lock ownership for message streams, notes serialization, and manual escalation entry into `human_review`.
- `support_api/errors.py` — existing safe `ApiError`/`TicketConflictError` types reused for `409` responses.
- `support_api/technical_contract.py` — new dependency-light transfer-tool definition, tool-call extraction, invoke fallback, and technical routing helper shared by `main.py` and streaming.
- `support_api/streaming.py` — LangGraph update translation; technical `nextNode` comes from the structured flag.
- `main.py` — technical-node structured prompt/output and conditional `technical -> escalation|respond` routing only; triage fallback stays unchanged.
- `frontend/hooks/useTicketController.ts` — create/send/perform retry state, silent reload/reconciliation, action sequencing, and `actionPending`.
- `frontend/components/chat/CustomerStudio.tsx` — pending-review polling/disabled composer, retry wiring, action disabling.
- `frontend/components/chat/Composer.tsx` — separate send and retry callbacks, `canRetry`, and disabled state.
- `frontend/components/chat/ResolutionPanel.tsx` — resolved page `h1` and committed-feedback error suppression.
- `frontend/components/operations/{NotesPanel,ReviewPanel,OperationsDashboard}.tsx` — propagate controller `actionPending` as disabled state.
- `tests/ui_api/fakes.py` — deterministic fake-graph support for blocked streams, message-append updates, and entering an interrupt with `invoke(None)`.
- `docs/superpowers/specs/2026-12-01-supportos-ui-redesign-design.md` — dated remediation decisions recorded in the final task.

---

### Task 1: Serialize ticket execution and guard message admission

**Files:**
- Modify: `support_api/registry.py:27-42`
- Modify: `support_api/app.py:118-198`
- Modify: `support_api/streaming.py:217-273`
- Modify: `tests/ui_api/fakes.py:46-86`
- Test: `tests/ui_api/test_api_workflows.py`, `tests/ui_api/test_streaming.py`

**Interfaces:**
- Consumes: existing `TicketRegistry.lifecycle_lock(ticket_id)`, `TicketConflictError`, `review_pending(ticket_id)` in `support_api/app.py`, and `iter_message_events` in `support_api/streaming.py`.
- Produces:
  - `TicketRegistry.execution_lock(ticket_id: str) -> Iterator[None]` — blocking context manager for synchronous lifecycle mutations.
  - `TicketRegistry.try_acquire_execution(ticket_id: str) -> bool` — non-blocking admission for one message run.
  - `TicketRegistry.release_execution(ticket_id: str) -> None` — exactly-once release owned by the route/producer pair.
  - `POST /messages` error codes `ticket_resolved`, `review_pending`, and `ticket_run_in_progress`, all HTTP `409`.

- [ ] **Step 1: Write the failing backend tests**

Add a test-local blocking stream double or extend `FakeGraph` with `entered`/`release` events. Add these tests to `tests/ui_api/test_api_workflows.py`:

```python
def test_message_after_resolution_is_safe_conflict() -> None:
    # resolve -> POST messages == 409 ticket_resolved; graph.stream_calls == []

def test_message_during_pending_review_is_safe_conflict() -> None:
    # pending human_review -> POST messages == 409 review_pending; graph.stream_calls == []

def test_second_message_while_run_active_is_safe_conflict() -> None:
    # first message blocked inside stream; second == 409 ticket_run_in_progress; stream_calls == 1

def test_resolve_waits_for_active_message_run() -> None:
    # resolve thread does not complete while stream blocked; after release both succeed

def test_notes_wait_for_active_message_run() -> None:
    # notes thread does not complete while stream blocked; after release both succeed

```

In `tests/ui_api/test_streaming.py`, add `test_async_bridge_on_done_waits_for_blocked_producer`: consume one chunk from a producer blocked on an event, `aclose()` the stream, assert `on_done` was not called while blocked, release the producer, and assert `on_done` fires exactly once after the worker exits. (Transport-level close in TestClient/httpx ASGI waits for graceful completion and cannot simulate abrupt disconnect deterministically; the bridge seam is the correct test level.)

- [ ] **Step 2: Run the new tests and verify RED**

Run: `python -m pytest tests/ui_api/test_api_workflows.py -k "message_after_resolution or message_during_pending_review or second_message_while_run_active or resolve_waits or notes_wait" -q`

Expected: FAIL because messages currently return `200` and overlap lifecycle mutations.

- [ ] **Step 3: Add the execution semaphore to `TicketRegistry`**

In `support_api/registry.py`, add a per-ticket `threading.Semaphore(1)` created under the registry lock. Implement `execution_lock`, `try_acquire_execution`, and `release_execution` with the signatures above. Leave the existing metadata `_lock` and `lifecycle_lock` behavior unchanged.

- [ ] **Step 4: Enforce admission and serialization in `support_api/app.py`**

In `send_message`:

1. Call `tickets.require(ticket_id)` first.
2. Call `try_acquire_execution`; on `False`, raise `TicketConflictError("ticket_run_in_progress", "Another run is already in progress for this ticket.")`.
3. While holding execution, reject `ticket.resolved` with `ticket_resolved` and `review_pending(ticket_id)` with `review_pending`; release execution before re-raising.
4. Add an optional `on_done: Callable[[], None] | None` parameter to `async_sse_bytes` in `support_api/streaming.py`, invoked exactly once via a concurrent-future done callback (not an asyncio task callback, which fires on cancel while the worker thread is still blocked). Pass `functools.partial(tickets.release_execution, ticket.id)` from the route; the producer itself must not release. This covers normal completion, producer failure, and disconnect, and does not release while an abandoned worker is still blocked inside `graph.stream`.

Wrap resolve, feedback, escalate, review, and supervisor-notes mutations in `tickets.execution_lock(ticket_id)` as the outer lock; keep the existing `lifecycle_lock` inner lock where present. Notes gains the execution lock around `graph.update_state` and `snapshot_for`.

- [ ] **Step 5: Run the focused and full backend suites**

Run: `python -m pytest tests/ui_api/test_api_workflows.py -q`

Run: `python -m pytest tests/ui_api tests/test_retry_evaluator.py -q`

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add support_api/registry.py support_api/app.py support_api/streaming.py tests/ui_api/fakes.py tests/ui_api/test_api_workflows.py tests/ui_api/test_streaming.py
git commit -m "fix: serialize SupportOS ticket execution"
```

### Task 2: Agent-controlled transfer-to-human tool call for technical escalation

**Files:**
- Create: `support_api/technical_contract.py`
- Modify: `main.py` technical node, escalation-notes preservation, imports, and `technical` edges
- Modify: `support_api/streaming.py:65-85`
- Test: `tests/ui_api/test_technical_contract.py`
- Test: `tests/ui_api/test_streaming.py`

**Interfaces:**
- Consumes: raw LLM response from `technical_agent_node`; existing `SupportState.requires_human_approval` and `escalation_notes`.
- Produces:
  - `TRANSFER_TO_HUMAN_TOOL` — function tool `transfer_to_human(reason)` bound in the technical node.
  - `transfer_reason_from_response(response: Any) -> str | None` — non-empty reason when the agent called that tool, the default reason for an empty reason, else `None`. No substring/regex matching on answer text.
  - `invoke_technical_agent(llm, messages)` — invokes with tools bound, falling back to a plain invoke when the provider rejects tool binding.
  - `route_after_technical(state: Mapping[str, Any]) -> Literal["respond", "escalation"]` — `"escalation"` only when `state.get("requires_human_approval") is True`.

- [ ] **Step 1: Write the failing contract and streaming tests**

In `tests/ui_api/test_technical_contract.py`: a fake `AIMessage` with a `transfer_to_human` tool call returns its reason and routes to escalation; a plain prose answer containing “No escalation is needed” returns `None` and routes to respond; an empty reason uses the default; an unrelated tool does not transfer; a provider whose `bind_tools` raises falls back to plain invoke; a supported provider receives the tool.

In `tests/ui_api/test_streaming.py`: a technical update containing `{"requires_human_approval": true}` emits `nextNode == "escalation"`.

- [ ] **Step 2: Run the new tests and verify RED**

Run: `python -m pytest tests/ui_api/test_technical_contract.py tests/ui_api/test_streaming.py -q`

Expected: FAIL because the transfer-tool contract does not exist and technical routing is not flag-driven.

- [ ] **Step 3: Create the transfer-tool contract**

Create `support_api/technical_contract.py` with `TRANSFER_TO_HUMAN_TOOL`, `transfer_reason_from_response`, `invoke_technical_agent`, and `route_after_technical` exactly as specified above. Do not import `main`, Presidio, Pinecone, or provider packages.

- [ ] **Step 4: Use the tool call in `main.py`**

In `technical_agent_node`, invoke through `invoke_technical_agent`. If `transfer_reason_from_response` returns a reason, return `requires_human_approval=True` and `escalation_notes=<reason>`; otherwise return the prose resolution with `requires_human_approval=False`. Remove substring matching entirely. Preserve a supplied `escalation_notes` value in the escalation node’s existing-flag branch.

Replace `workflow.add_edge("technical", "respond")` with conditional edges using `route_after_technical`. Do not change triage fallback, prompts’ answer format, or state keys.

- [ ] **Step 5: Align streaming node translation**

In `support_api/streaming.py`, import `route_after_technical` and return it for the `technical` node in `_next_node`; keep all other node mappings unchanged.

- [ ] **Step 6: Run focused and full backend tests**

Run: `python -m pytest tests/ui_api/test_technical_contract.py tests/ui_api/test_streaming.py -q`

Run: `python -m pytest tests/ui_api tests/test_retry_evaluator.py -q`

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add support_api/technical_contract.py support_api/streaming.py main.py tests/ui_api/test_technical_contract.py tests/ui_api/test_streaming.py
git commit -m "fix: use agent transfer tool for technical escalation"
```

### Task 3: Make manual human handoff create pending review

**Files:**
- Modify: `support_api/app.py:173-189`
- Modify: `tests/ui_api/fakes.py:71-86`
- Test: `tests/ui_api/test_api_workflows.py:74-99,153-162`

**Interfaces:**
- Consumes: Task 1 execution serialization; existing `graph.update_state`, `graph.invoke`, `snapshot_for`, and `review_pending` helpers.
- Produces: `POST /api/tickets/{ticket_id}/escalate` returns a snapshot with `orchestration.awaitingReview == true` and `ticket.status == "review"` after entering the existing `human_review` interrupt.

- [ ] **Step 1: Update the failing escalation test**

Replace the intent-only expectation in `test_escalation_and_notes_use_the_existing_state_updates` with assertions that escalate:

- calls `graph.update_state(config, values, as_node="escalation")` where `values` contains `requires_human_approval=True`, `is_approved=False`, `escalation_notes="Customer requested a human representative."`, the existing transfer resolution/message, and
- calls `graph.invoke(None, config)` exactly once, and
- returns `awaitingReview is True` and `ticket.status == "review"`.

Keep the existing resolved and already-pending escalation conflict tests; both must still show no update/invoke calls.

- [ ] **Step 2: Run the escalation tests and verify RED**

Run: `python -m pytest tests/ui_api/test_api_workflows.py -k escalation -q`

Expected: FAIL because the current route only updates `intent` to `technical_issue` and returns `awaitingReview == False`.

- [ ] **Step 3: Extend `FakeGraph` to mimic the real graph operations**

In `tests/ui_api/fakes.py`:

- In `update_state`, append `values["messages"]` to the existing message list instead of replacing it, matching LangGraph `add_messages`.
- When `as_node == "escalation"` and `values.get("requires_human_approval")` is true, set `state.next = ("human_review",)`.
- In `invoke`, when `command is None`, record the call, set `state.next = ("human_review",)`, and return `state.values`; preserve existing `Command` resume behavior.

- [ ] **Step 4: Enter the existing escalation interrupt from the route**

In the escalate handler, after the existing resolved/review guards, call:

```python
graph.update_state(
    config_for(ticket_id),
    {
        "requires_human_approval": True,
        "escalation_notes": "Customer requested a human representative.",
        "is_approved": False,
        "resolution": TRANSFER_MESSAGE,
        "messages": [AIMessage(content=TRANSFER_MESSAGE)],
    },
    as_node="escalation",
)
graph.invoke(None, config_for(ticket_id))
return snapshot_for(ticket)
```

Use the existing transfer wording beginning “I have flagged this for our customer executive.” Import `AIMessage` from `langchain_core.messages`. Do not change the frontend threshold (`messages.length >= 8`).

- [ ] **Step 5: Run focused and full backend tests**

Run: `python -m pytest tests/ui_api/test_api_workflows.py -k escalation -q`

Run: `python -m pytest tests/ui_api tests/test_retry_evaluator.py -q`

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add support_api/app.py tests/ui_api/fakes.py tests/ui_api/test_api_workflows.py
git commit -m "fix: create human review on manual handoff"
```

### Task 4: Add controller retry, reconciliation, and action sequencing

**Files:**
- Modify: `frontend/hooks/useTicketController.ts:52-310`
- Modify: `frontend/hooks/useTicketController.test.tsx`
- Modify test doubles: `frontend/components/chat/CustomerStudio.test.tsx:20-42`, `frontend/components/operations/OperationsDashboard.test.tsx` controller helper

**Interfaces:**
- Consumes: existing `create`, `reload`, `sendMessage`, and generic `perform` operations; existing `getTicket` API.
- Produces:
  - `reload(options?: { silent?: boolean }): Promise<void>` — silent reloads do not toggle `loading` and do not replace the current error on failure.
  - `retry(): Promise<void>` — retries the last failed create/send/perform action.
  - `canRetry: boolean` — true only when a failed action is stored.
  - `actionPending: boolean` — true while one `perform` action is in flight.
  - Internal `perform(action, options?: { committed?: (snapshot: TicketSnapshot) => boolean })` for resolve/feedback/escalate/notes/review reconciliation.

- [ ] **Step 1: Write the failing controller tests**

Add or extend tests in `useTicketController.test.tsx`:

```tsx
it("retries ticket creation after an initial creation failure", async () => {
  // createTicket rejects once, then resolves; await retry(); createTicket calls == 2; ticketId set; canRetry false
});

it("does not restore a prompt already present in an authoritative snapshot", async () => {
  // snapshot event contains submitted user+assistant messages, then sendMessage rejects;
  // draft == ""; messages remain authoritative; getTicket called; canRetry false
});

it("reloads after a lost feedback response and does not offer duplicate retry", async () => {
  // submitFeedback rejects; getTicket returns feedbackSubmitted=true;
  // submitFeedback() resolves after reconciliation; snapshot.ticket.feedbackSubmitted true; canRetry false
});

it("retries a non-committed lifecycle action after reloading", async () => {
  // saveNotes rejects once; getTicket returns unchanged snapshot; canRetry true;
  // retry() calls saveNotes again and applies its snapshot
});

it("does not start a second lifecycle action while one is pending", async () => {
  // first saveNotes deferred; second saveNotes returns without another API call;
  // resolve first; final notes are from the first action; actionPending false
});
```

Update the mocked-controller helpers in `CustomerStudio.test.tsx` and `OperationsDashboard.test.tsx` with `actionPending: false`, `canRetry: false`, and `retry: vi.fn().mockResolvedValue(undefined)` so the new required return fields typecheck.

- [ ] **Step 2: Run the controller tests and verify RED**

Run: `npm --prefix frontend test -- hooks/useTicketController.test.tsx`

Expected: FAIL because `retry`, `canRetry`, `actionPending`, silent reload, and reconciliation do not exist yet.

- [ ] **Step 3: Add failed-action state and silent reconciliation**

In `useTicketController`:

- Add a `FailedAction` state: `{ kind: "create" } | { kind: "send"; text: string } | { kind: "perform"; action: (id: string) => Promise<TicketSnapshot> }`, plus `canRetry` derived from it.
- Keep a `snapshotRef` updated by `applySnapshot`.
- Refactor reload around an internal reconcile helper that fetches, validates ticket ID, applies the snapshot, and returns `TicketSnapshot | null`. Public `reload({ silent })` uses it; silent mode does not set `loading` and does not overwrite `error` when fetch fails.
- In `create()` failure, store `{ kind: "create" }` for the current generation. On success, clear failed action.
- Define `retry()` after `create`, `sendMessage`, and `perform`; it clears the stored action first, then dispatches to `create()`, `sendMessage(text)`, or `perform(action)` by kind.

- [ ] **Step 4: Make accepted stream outcomes reconcile before retry**

In `sendMessage`, track `snapshotApplied` when a valid snapshot event is applied. On `run_failed` or a thrown stream error:

- Track whether an applied snapshot itself contains the submitted user content. If it does, never call `restoreDraft` — even if the reconciliation reload fails — clear failed action, and leave the authoritative messages intact.
- Otherwise restore the optimistic-message removal/draft behavior and store `{ kind: "send", text: content }`.
- Preserve the existing pre-acceptance failure test: draft restored, optimistic message removed, error visible.

- [ ] **Step 5: Sequence and reconcile `perform` actions**

Add an action sequence ref and in-flight guard. A second `perform` while `actionPending` is true must not call its API action. Only the latest sequence for the current generation/ticket may apply a snapshot or set error/failed-action state.

On perform failure for the current ticket:

1. Reconcile with silent reload.
2. If the wrapper’s `committed` predicate matches the reconciled snapshot, clear error/failed action and return without rethrowing.
3. Otherwise set the original error, store `{ kind: "perform", action }`, and rethrow the original reason.

Pass predicates from wrappers: resolve `ticket.isResolved`, feedback `ticket.feedbackSubmitted`, escalate `orchestration.awaitingReview`, review `!orchestration.awaitingReview`, notes `orchestration.supervisorNotes === notes`.

- [ ] **Step 6: Run focused frontend tests**

Run: `npm --prefix frontend test -- hooks/useTicketController.test.tsx components/chat/CustomerStudio.test.tsx components/operations/OperationsDashboard.test.tsx`

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add frontend/hooks/useTicketController.ts frontend/hooks/useTicketController.test.tsx frontend/components/chat/CustomerStudio.test.tsx frontend/components/operations/OperationsDashboard.test.tsx
git commit -m "fix: reconcile uncertain SupportOS actions"
```

### Task 5: Hold the composer during review, poll for decisions, and wire true retry

**Files:**
- Modify: `frontend/components/chat/CustomerStudio.tsx:44-179`
- Modify: `frontend/components/chat/Composer.tsx:6-44`
- Modify: `frontend/components/chat/ResolutionPanel.tsx:8-49`
- Modify: `frontend/components/operations/NotesPanel.tsx:6-47`
- Modify: `frontend/components/operations/ReviewPanel.tsx:6-58`
- Modify: `frontend/components/operations/OperationsDashboard.tsx:25-110`
- Test: `frontend/components/chat/CustomerStudio.test.tsx`, `frontend/components/operations/OperationsDashboard.test.tsx`, `frontend/e2e/network-errors.spec.ts`, `frontend/e2e/supportos.spec.ts`

**Interfaces:**
- Consumes: Task 4 `retry`, `canRetry`, `actionPending`, `reload({ silent })`, and `snapshot.orchestration.awaitingReview`.
- Produces:
  - `ComposerProps.onRetry: () => void`, `ComposerProps.canRetry: boolean`, `ComposerProps.disabled?: boolean`.
  - Optional `disabled?: boolean` on `ResolutionPanel`, `NotesPanel`, and `ReviewPanel`, combined with their local `busy` state.
  - Customer Studio polls every 3 seconds only while `awaitingReview` is true.

- [ ] **Step 1: Write the failing UI and browser tests**

Update/add tests asserting:

```tsx
// CustomerStudio.test.tsx
it("disables the composer while human review is pending", () => {
  // awaitingReview snapshot -> textbox disabled; Send disabled; resolve/escalate absent
});

it("polls silently only while human review is pending", () => {
  // fake timers: render awaitingReview controller; advance 3000ms;
  // expect reload called with { silent: true }; rerender awaitingReview=false; advance; no new call
});

it("uses controller retry for Try again", async () => {
  // failed run + canRetry=true + retry mock; click Try again; expect retry once, sendMessage not called by button
});
```

Change the resolved heading assertion to `getByRole("heading", { name: "This conversation is resolved", level: 1 })`.

Extend `frontend/e2e/network-errors.spec.ts` with a creation-retry journey: abort only the first `POST /api/tickets`, allow the retry to reach the existing mocked API, click **Try again**, and expect the ticket URL/welcome screen with no `pageerror`.

Extend `frontend/e2e/supportos.spec.ts` pending-review coverage: on Customer Studio, the textbox and Send button are disabled while `awaitingReview` is true.

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `npm --prefix frontend test -- components/chat/CustomerStudio.test.tsx components/operations/OperationsDashboard.test.tsx`

Run: `npm --prefix frontend run test:e2e -- e2e/network-errors.spec.ts`

Expected: FAIL because polling, disabled review composer, true retry wiring, and the resolved `h1` are not implemented.

- [ ] **Step 3: Wire Composer retry and disabled state**

In `Composer.tsx`, add `onRetry`, `canRetry`, and `disabled` props. Render **Try again** only when `canRetry` is true and call `onRetry` from it. Disable the textarea and Send button when `disabled` is true; preserve all current styling and copy.

- [ ] **Step 4: Add pending-review hold and polling to Customer Studio**

In `CustomerStudio.tsx`:

- Destructure `actionPending`, `canRetry`, and `retry` from the controller.
- Add an effect: when `ticketId && awaitingReview`, set a 3000ms interval calling `void reload({ silent: true })`; clear it on cleanup/dependency change.
- Pass `disabled={awaitingReview || actionPending}` and `canRetry`/`onRetry={() => void retry().catch(() => undefined)}` to `Composer`.
- Disable resolve/escalate buttons with `actionPending`.
- Pass `disabled={actionPending}` to `ResolutionPanel`.
- Do not change `AgentRoute`, route colors, navigation sizing, or any CSS.

- [ ] **Step 5: Propagate action-pending disabling in Operations and feedback**

Add optional `disabled` props to `ResolutionPanel`, `NotesPanel`, and `ReviewPanel`; combine into every relevant button/textarea/input disabled calculation. In `OperationsDashboard`, pass `disabled={actionPending}` to notes and review panels.

In `ResolutionPanel`, change the title element from `h2` to `h1` and suppress its local error paragraph when `feedbackSubmitted` is true.

- [ ] **Step 6: Run focused unit and browser tests**

Run: `npm --prefix frontend test -- components/chat/CustomerStudio.test.tsx components/operations/OperationsDashboard.test.tsx hooks/useTicketController.test.tsx`

Run: `npm --prefix frontend run test:e2e -- e2e/network-errors.spec.ts e2e/supportos.spec.ts e2e/hydration.spec.ts`

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add frontend/components/chat/CustomerStudio.tsx frontend/components/chat/Composer.tsx frontend/components/chat/ResolutionPanel.tsx frontend/components/operations/NotesPanel.tsx frontend/components/operations/ReviewPanel.tsx frontend/components/operations/OperationsDashboard.tsx frontend/components/chat/CustomerStudio.test.tsx frontend/components/operations/OperationsDashboard.test.tsx frontend/e2e/network-errors.spec.ts frontend/e2e/supportos.spec.ts
git commit -m "fix: hold conversations during human review"
```

### Task 6: Record the decisions and run the full verification gates

**Files:**
- Modify: `Advanced_apps/SupportAI_Core/docs/superpowers/specs/2026-12-01-supportos-ui-redesign-design.md`
- Modify: `Advanced_apps/SupportAI_Core/README.md` only if the implemented lifecycle text differs from the current limitation wording

**Interfaces:**
- Consumes: Tasks 1–5 behavior and tests.
- Produces: an explicit dated remediation-decision record so future readers do not reintroduce regex escalation, visible route-error work, visual changes, or triage-failure propagation as “missing” requirements.

- [ ] **Step 1: Add the remediation decision record to the spec**

Append a dated “Review Remediation Decisions (2026-12-11)” subsection stating:

- Resolved means customer-closed/feedback-ready; review is a temporary hold and approval/rejection returns the ticket to active.
- Same-ticket execution/mutations are serialized server-side; different tickets remain independent within one process.
- Manual handoff creates pending review; technical escalation uses structured `requires_human_approval`, never text matching.
- Uncertain accepted requests reconcile from authoritative snapshots before retry.
- Intentional non-changes: current visuals/targets/colors, triage-to-inquiry fallback, no new visible route Error state, no auth/deployment/durable-storage scope.

- [ ] **Step 2: Run every deterministic gate**

From `Advanced_apps/SupportAI_Core` with the project Python environment active:

Run: `python -m pytest tests/ui_api tests/test_retry_evaluator.py -q`

Run: `npm --prefix frontend test`

Run: `npm --prefix frontend run typecheck`

Run: `npm --prefix frontend run lint`

Run: `npm --prefix frontend run build`

Run: `npm --prefix frontend run test:e2e`

Expected: all pass. Inspect the generated desktop/tablet/mobile screenshots for the pending-review hold, resolved heading, feedback, and retry states; do not substitute mocked browser evidence for a real-provider smoke test.

- [ ] **Step 3: Verify branch hygiene**

Run: `git diff --check && git status --short`

Run: `git diff --stat master...HEAD -- main.py streamlit_app.py` to record the intended narrow `main.py` technical-escalation change, and `git diff --exit-code master...HEAD -- streamlit_app.py` to confirm the legacy Streamlit entry point remains unchanged.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/specs/2026-12-01-supportos-ui-redesign-design.md README.md
git commit -m "docs: record SupportOS remediation decisions"
```

## Self-Review

- **Spec coverage:** Lifecycle admission/serialization is Task 1; structured technical escalation is Task 2; manual handoff is Task 3; creation/message/perform retry and accepted-request reconciliation are Task 4; pending-review hold/polling, disabled actions, and resolved `h1` are Task 5; intentional non-changes and final gates are Task 6.
- **Intentional exclusions:** current colors/target sizes, triage fallback, visible route Error addition, auth/deployment/durable storage, provider selection, and the three optional duplication refactors are explicitly deferred or rejected by product decision.
- **Type consistency:** `retry`, `canRetry`, `actionPending`, `reload({ silent })`, `TRANSFER_TO_HUMAN_TOOL`, `transfer_reason_from_response`, `invoke_technical_agent`, `route_after_technical`, `execution_lock`, `try_acquire_execution`, and `release_execution` are defined once and reused with those names in later tasks.
- **Review Focus:** each of the five focus lines has a named backend, controller, component, or browser test in its owning task.
- **Real-graph note:** Task 3’s `update_state(..., as_node="escalation")` followed by `graph.invoke(None, ...)` was verified against LangGraph semantics: it enters `human_review`, leaves `next=("human_review",)`, and a later `Command(resume=...)` completes the decision.
