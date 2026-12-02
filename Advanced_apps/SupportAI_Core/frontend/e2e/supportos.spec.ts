import { expect, test } from "@playwright/test";

import { makeMessages, makeSnapshot } from "../tests/fixtures";
import {
  capture,
  expectNoOverflow,
  mockSupportApi,
  watchConsole,
} from "./fixtures";

const ticketId = "11111111-1111-4111-8111-111111111111";

for (const viewport of [
  { width: 1440, height: 1000, name: "desktop" },
  { width: 768, height: 1024, name: "tablet" },
  { width: 390, height: 844, name: "mobile" },
]) {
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

test("a prompt streams into one authoritative conversation", async ({ page }, testInfo) => {
  const errors = watchConsole(page);
  await mockSupportApi(page);
  await page.goto(`/?ticket=${ticketId}`);

  const input = page.getByRole("textbox", { name: "Tell us what happened" });
  await input.fill("Checkout fails");
  await page.getByRole("button", { name: "Send", exact: true }).click();

  await expect(page.getByText("I can help with that. I’m checking the details now.")).toBeVisible();
  await expect(page.getByText("I can help with that. I’m checking the details now.")).toHaveCount(1);
  await expect(page.locator(".route-node-copy").getByText("Response ready")).toBeVisible();
  await capture(page, testInfo, "live-support-desktop");
  expect(errors).toEqual([]);
});

test("resolution persists through negative feedback", async ({ page }, testInfo) => {
  await mockSupportApi(page, {
    snapshot: makeSnapshot({ messages: makeMessages(4) }),
  });
  await page.goto(`/?ticket=${ticketId}`);

  await page.getByRole("button", { name: "Mark as resolved" }).click();
  await page.getByRole("button", { name: "Not satisfied" }).click();
  await page.getByRole("textbox", { name: "What went wrong?" }).fill("Too slow");
  await page.getByRole("button", { name: "Send feedback" }).click();

  await expect(page.getByText("Feedback recorded. Thank you.")).toBeVisible();
  await capture(page, testInfo, "resolved-feedback-desktop");
});

test("operations has a useful no-ticket state", async ({ page }, testInfo) => {
  await page.goto("/operations");

  await expect(page.getByRole("heading", { name: "No ticket selected" })).toBeVisible();
  await expect(page.getByRole("link", { name: "Start a conversation" })).toBeVisible();
  await capture(page, testInfo, "operations-empty-desktop");
});

test("a supervisor can approve a pending refund and inspect raw state", async ({ page }, testInfo) => {
  await mockSupportApi(page, {
    snapshot: makeSnapshot({
      messages: makeMessages(2),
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
  await page.goto(`/operations?ticket=${ticketId}`);

  await expect(page.getByText("Your decision is needed")).toBeVisible();
  await capture(page, testInfo, "operations-review-desktop");
  await page.getByRole("textbox", { name: "Decision note" }).fill("Verified");
  await page.getByRole("button", { name: "Approve refund" }).click();
  await expect(page.getByText("Your decision is needed")).toHaveCount(0);

  await page.getByText("Raw state").click();
  await expect(page.getByText(/"intent": "refund"/)).toBeVisible();
});

test("a failed run restores the customer draft", async ({ page }) => {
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
});

test("long content, keyboard focus, and reduced motion remain usable on mobile", async ({ page }, testInfo) => {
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
});
