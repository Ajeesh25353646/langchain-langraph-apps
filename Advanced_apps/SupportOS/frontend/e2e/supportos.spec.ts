import { expect, test } from "@playwright/test";

import { makeMessages, makeSnapshot } from "../tests/fixtures";
import {
  capture,
  expectNoOverflow,
  mockSupportApi,
  watchConsole,
} from "./fixtures";

const ticketId = "11111111-1111-4111-8111-111111111111";
const viewports = [
  { width: 1440, height: 1000, name: "desktop" },
  { width: 768, height: 1024, name: "tablet" },
  { width: 390, height: 844, name: "mobile" },
];

for (const viewport of [...viewports, { width: 320, height: 740, name: "narrow" }]) {
  test(`welcome stays usable at ${viewport.name} width`, async ({ page }, testInfo) => {
    const errors = watchConsole(page);
    await mockSupportApi(page);
    await page.setViewportSize(viewport);
    await page.goto("/");

    await expect(page.getByRole("heading", { name: "What can we sort out today?" })).toBeVisible();
    await expect(page.getByRole("button", { name: "New conversation" })).toBeVisible();
    await expect(page.getByRole("textbox", { name: "Tell us what happened" })).toBeVisible();
    await expectNoOverflow(page);
    await capture(page, testInfo, `welcome-${viewport.name}`);
    expect(errors).toEqual([]);
  });
}

for (const viewport of viewports) {
  test(`a prompt streams into one authoritative conversation at ${viewport.name} width`, async ({ page }, testInfo) => {
    const errors = watchConsole(page);
    await mockSupportApi(page);
    await page.setViewportSize(viewport);
    await page.goto(`/?ticket=${ticketId}`);

    const input = page.getByRole("textbox", { name: "Tell us what happened" });
    await input.fill("Checkout fails");
    await page.getByRole("button", { name: "Send", exact: true }).click();

    await expect(page.getByText("I can help with that. I’m checking the details now.")).toBeVisible();
    await expect(page.getByText("I can help with that. I’m checking the details now.")).toHaveCount(1);
    for (const stage of ["Safety check", "Understand", "Specialist", "Resolve"]) {
      await expect(page.getByRole("listitem", { name: `${stage}: Done` })).toBeVisible();
    }
    await expect(page.getByText("Complete", { exact: true })).toBeVisible();
    await expectNoOverflow(page);
    await capture(page, testInfo, `live-support-${viewport.name}`);
    expect(errors).toEqual([]);
  });
}

for (const viewport of viewports) {
  test(`resolution and negative feedback persist through refresh at ${viewport.name} width`, async ({ page }, testInfo) => {
    const errors = watchConsole(page);
    await mockSupportApi(page, {
      snapshot: makeSnapshot({ messages: makeMessages(4) }),
    });
    await page.setViewportSize(viewport);
    await page.goto(`/?ticket=${ticketId}`);

    await page.getByRole("button", { name: "Mark as resolved" }).click();
    await page.getByRole("button", { name: "Not satisfied" }).click();
    await page.getByRole("textbox", { name: "What went wrong?" }).fill("Too slow");
    await page.getByRole("button", { name: "Send feedback" }).click();

    await expect(page.getByText("Feedback recorded. Thank you.")).toBeVisible();
    await page.reload();
    await expect(page.getByText("Feedback recorded. Thank you.")).toBeVisible();
    await expect(page.getByText("This conversation is resolved")).toBeVisible();
    await expectNoOverflow(page);
    await capture(page, testInfo, `resolved-feedback-${viewport.name}`);
    expect(errors).toEqual([]);
  });
}

for (const viewport of viewports) {
  test(`monitoring has a useful no-ticket state at ${viewport.name} width`, async ({ page }, testInfo) => {
    const errors = watchConsole(page);
    await page.setViewportSize(viewport);
    await page.goto("/monitoring");

    await expect(page.getByRole("heading", { name: "No ticket selected" })).toBeVisible();
    await expect(page.getByRole("link", { name: "Start a conversation" })).toBeVisible();
    await expectNoOverflow(page);
    await capture(page, testInfo, `monitoring-empty-${viewport.name}`);
    expect(errors).toEqual([]);
  });
}

test("legacy operations links redirect to monitoring with the ticket", async ({ page }) => {
  await mockSupportApi(page);
  await page.goto(`/operations?ticket=${ticketId}`);

  await expect(page).toHaveURL(new RegExp(`/monitoring\\?ticket=${ticketId}`));
  await expect(page.getByRole("link", { name: "Monitoring" })).toHaveAttribute(
    "aria-current",
    "page",
  );
  await expect(page.getByRole("heading", { name: "One ticket. Full context." })).toBeVisible();
});

for (const viewport of viewports) {
  test(`a supervisor can approve a pending refund at ${viewport.name} width`, async ({ page }, testInfo) => {
    const errors = watchConsole(page);
    await mockSupportApi(page, {
      snapshot: makeSnapshot({
        messages: makeMessages(2),
        ticket: { status: "review" },
        intelligence: {
          intent: "refund",
          priority: "high",
          sentiment: "frustrated",
          refundAmount: 1250,
        },
        orchestration: {
          awaitingReview: true,
          next: ["human_review"],
          escalationNotes: "Refund exceeds the autonomous limit.",
        },
      }),
    });
    await page.setViewportSize(viewport);
    await page.goto(`/monitoring?ticket=${ticketId}`);

    await expect(page.getByText("Your decision is needed")).toBeVisible();
    await expect(page.getByText("Paused at review")).toBeVisible();
    await expect(page.getByRole("listitem", { name: "Resolve: Review" })).toBeVisible();
    await expect(page.getByRole("listitem", { name: "Safety check: Done" })).toBeVisible();
    await expect(page.getByRole("listitem", { name: "Understand: Done" })).toBeVisible();
    await expect(page.getByRole("listitem", { name: "Specialist: Done" })).toBeVisible();
    await expect(page.getByText("supportos-demo")).toBeVisible();
    await expectNoOverflow(page);
    await capture(page, testInfo, `monitoring-review-${viewport.name}`);
    await page.getByRole("textbox", { name: "Decision note" }).fill("Verified");
    await page.getByRole("button", { name: "Approve refund" }).click();
    await expect(page.getByText("Your decision is needed")).toHaveCount(0);
    await expect(page.getByRole("listitem", { name: "Resolve: Done" })).toBeVisible();

    await page.getByText("Raw state", { exact: true }).click();
    await expect(page.getByText(/"intent": "refund"/)).toBeVisible();
    expect(errors).toEqual([]);
  });
}

test("customer composer is disabled while human review is pending", async ({ page }) => {
  const errors = watchConsole(page);
  await mockSupportApi(page, {
    snapshot: makeSnapshot({
      messages: makeMessages(2),
      ticket: { status: "review" },
      orchestration: { awaitingReview: true, next: ["human_review"] },
    }),
  });
  await page.goto(`/?ticket=${ticketId}`);

  await expect(page.getByRole("textbox", { name: "Add more detail" })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Send", exact: true })).toBeDisabled();
  expect(errors).toEqual([]);
});

test("a failed run restores the customer draft", async ({ page }) => {
  const errors = watchConsole(page);
  await mockSupportApi(page, { failStream: true });
  await page.goto(`/?ticket=${ticketId}`);

  await page.getByRole("textbox", { name: "Tell us what happened" }).fill("Keep this draft");
  await page.getByRole("button", { name: "Send", exact: true }).click();

  await expect(
    page.getByRole("alert").filter({ hasText: "The support agent could not complete this run." }),
  ).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Tell us what happened" })).toHaveValue(
    "Keep this draft",
  );
  await expect(page.getByRole("button", { name: "Try again" })).toBeVisible();
  expect(errors).toEqual([]);
});

test("long content, keyboard focus, and reduced motion remain usable on mobile", async ({ page }, testInfo) => {
  const errors = watchConsole(page);
  const longAnswer = "A".repeat(700);
  await mockSupportApi(page, {
    snapshot: makeSnapshot({
      messages: [
        { id: "ai-long", role: "assistant", content: longAnswer },
      ],
    }),
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto(`/?ticket=${ticketId}`);

  const newConversation = page.getByRole("button", { name: "New conversation" });
  await newConversation.focus();
  await expect(newConversation).toBeFocused();
  expect(await newConversation.evaluate((element) => getComputedStyle(element).outlineStyle)).toBe("solid");
  expect(await newConversation.evaluate((element) => getComputedStyle(element).transitionDuration)).toBe("1e-05s");
  await expectNoOverflow(page);
  await capture(page, testInfo, "long-content-mobile-reduced-motion");
  expect(errors).toEqual([]);
});

test("navigating during a delayed run aborts it and reconciles monitoring", async ({ page }) => {
  const errors = watchConsole(page);
  const api = await mockSupportApi(page, { delayStream: true });
  await page.goto(`/?ticket=${ticketId}`);
  await page.getByRole("textbox", { name: "Tell us what happened" }).fill("Checkout fails");
  const streamRequest = page.waitForRequest(
    (request) => request.url().endsWith("/messages") && request.method() === "POST",
  );
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await streamRequest;

  await page.getByRole("link", { name: "Monitoring" }).click();

  await expect(page.getByRole("heading", { name: "One ticket. Full context." })).toBeVisible();
  await expect(page.getByText("I can help with that. I’m checking the details now.")).toBeVisible();
  expect(api.streamAborted()).toBe(true);
  expect(errors).toEqual([]);
});
