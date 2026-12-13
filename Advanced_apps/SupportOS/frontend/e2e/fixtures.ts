import { expect, type Page, type TestInfo } from "@playwright/test";

import type { TicketSnapshot } from "../lib/ticket";
import { makeSnapshot } from "../tests/fixtures";

interface ApiFixtureOptions {
  snapshot?: TicketSnapshot;
  failStream?: boolean;
  delayStream?: boolean;
}

function event(name: string, data: unknown): string {
  return `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`;
}

export async function mockSupportApi(page: Page, options: ApiFixtureOptions = {}) {
  let state = structuredClone(options.snapshot ?? makeSnapshot());
  const ticketId = state.ticket.id;
  const answer = "I can help with that. I’m checking the details now.";
  let releaseDelayedStream: (() => void) | undefined;
  let streamAborted = false;

  function finalizeStream() {
    state = makeSnapshot({
      id: ticketId,
      ticket: state.ticket,
      messages: [
        { id: "user-1", role: "user", content: "Checkout fails" },
        { id: "ai-1", role: "assistant", content: answer },
      ],
      intelligence: {
        intent: "inquiry",
        priority: "medium",
        sentiment: "neutral",
        issueDescription: "Checkout payment issue",
      },
    });
  }

  page.on("requestfailed", (request) => {
    if (options.delayStream && new URL(request.url()).pathname.endsWith("/messages")) {
      streamAborted = true;
      finalizeStream();
      releaseDelayedStream?.();
    }
  });

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const method = request.method();
    const json = (body: unknown, status = 200) =>
      route.fulfill({
        status,
        contentType: "application/json",
        body: JSON.stringify(body),
      });

    if (path === "/api/tickets" && method === "POST") {
      return json(state);
    }
    if (path === `/api/tickets/${ticketId}/messages` && method === "POST") {
      if (options.failStream) {
        return route.fulfill({
          status: 200,
          contentType: "text/event-stream",
          body:
            event("run_started", { ticketId, runId: "run-1" }) +
            event("run_failed", {
              ticketId,
              runId: "run-1",
              code: "graph_run_failed",
              message: "The support agent could not complete this run.",
              stage: "inquiry",
            }),
        });
      }
      finalizeStream();
      if (options.delayStream) {
        await new Promise<void>((resolve) => {
          releaseDelayedStream = resolve;
        });
      }
      return route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body:
          event("run_started", { ticketId, runId: "run-1" }) +
          event("node", {
            node: "triage",
            status: "complete",
            label: "Intent: inquiry",
            nextNode: "inquiry",
          }) +
          event("node", {
            node: "inquiry",
            status: "active",
            label: "Inquiry specialist",
            nextNode: null,
          }) +
          event("token", { delta: "I can help with that. " }) +
          event("token", { delta: "I’m checking the details now." }) +
          event("node", {
            node: "inquiry",
            status: "complete",
            label: "Inquiry specialist",
            nextNode: "respond",
          }) +
          event("node", {
            node: "respond",
            status: "complete",
            label: "Response ready",
            nextNode: null,
          }) +
          event("snapshot", { snapshot: state }) +
          event("run_completed", {
            ticketId,
            runId: "run-1",
            status: "complete",
            answer,
          }),
      }).catch(() => undefined);
    }
    if (path === `/api/tickets/${ticketId}/resolve` && method === "POST") {
      state.ticket = { ...state.ticket, isResolved: true, status: "resolved" };
      return json(state);
    }
    if (path === `/api/tickets/${ticketId}/feedback` && method === "POST") {
      state.ticket = { ...state.ticket, feedbackSubmitted: true };
      return json(state);
    }
    if (path === `/api/tickets/${ticketId}/escalate` && method === "POST") {
      state.intelligence = { ...state.intelligence, intent: "technical_issue" };
      return json(state);
    }
    if (path === `/api/tickets/${ticketId}/supervisor-notes` && method === "POST") {
      state.orchestration = {
        ...state.orchestration,
        supervisorNotes: request.postDataJSON().notes,
      };
      return json(state);
    }
    if (path === `/api/tickets/${ticketId}/review` && method === "POST") {
      state.orchestration = { ...state.orchestration, awaitingReview: false, next: [] };
      state.ticket = { ...state.ticket, status: "active" };
      return json(state);
    }
    if (path === `/api/tickets/${ticketId}/raw-state` && method === "GET") {
      return json({ intent: state.intelligence.intent, supervisor_notes: "Checked" });
    }
    if (path === `/api/tickets/${ticketId}` && method === "GET") {
      return json(state);
    }
    return json({ error: { code: "not_found", message: "Not found." } }, 404);
  });

  return {
    getSnapshot: () => state,
    releaseStream: () => releaseDelayedStream?.(),
    streamAborted: () => streamAborted,
  };
}

export function watchConsole(page: Page): string[] {
  const errors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") {
      errors.push(message.text());
    }
  });
  return errors;
}

export async function expectNoOverflow(page: Page) {
  const dimensions = await page.evaluate(() => ({
    viewport: window.innerWidth,
    content: document.documentElement.scrollWidth,
  }));
  expect(dimensions.content).toBeLessThanOrEqual(dimensions.viewport);
}

export async function capture(page: Page, testInfo: TestInfo, name: string) {
  await page.locator(".page-loading").waitFor({ state: "hidden" });
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({
    path: testInfo.outputPath(`${name}.png`),
    fullPage: true,
    animations: "disabled",
  });
}
