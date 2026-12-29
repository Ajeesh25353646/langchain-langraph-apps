import { expect, test, type Page } from "@playwright/test";

import { mockSupportApi } from "./fixtures";

function watchPageErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  return errors;
}

async function abortTicketCreation(page: Page) {
  await page.route("**/api/tickets", async (route) => {
    if (route.request().method() === "POST") return route.abort("failed");
    return route.fallback();
  });
}

test("automatic ticket creation reports failures without an unhandled rejection", async ({ page }) => {
  const errors = watchPageErrors(page);
  await abortTicketCreation(page);

  await page.goto("/");

  await expect(page.getByRole("alert").filter({ hasText: "Failed to fetch" })).toBeVisible();
  expect(errors).toEqual([]);
});

test("Try again retries ticket creation after a failure", async ({ page }) => {
  const errors = watchPageErrors(page);
  await mockSupportApi(page);
  let attempts = 0;
  await page.route("**/api/tickets", async (route) => {
    if (route.request().method() === "POST" && attempts++ === 0) {
      return route.abort("failed");
    }
    return route.fallback();
  });

  await page.goto("/");
  await expect(page.getByRole("alert").filter({ hasText: "Failed to fetch" })).toBeVisible();

  await page.getByRole("button", { name: "Try again" }).click();

  await page.waitForURL("**/?ticket=*");
  await expect(page.getByRole("heading", { name: "What can we sort out today?" })).toBeVisible();
  expect(attempts).toBe(2);
  expect(errors).toEqual([]);
});

test("new conversation reports creation failures without an unhandled rejection", async ({ page }) => {
  const errors = watchPageErrors(page);
  await mockSupportApi(page);
  await page.goto("/");
  await page.waitForURL("**/?ticket=*");
  await abortTicketCreation(page);

  await page.getByRole("button", { name: "New conversation" }).click();

  await expect(page.getByRole("alert").filter({ hasText: "Failed to fetch" })).toBeVisible();
  expect(errors).toEqual([]);
});

test("a stale ticket link recovers into a fresh conversation", async ({ page }) => {
  const errors = watchPageErrors(page);
  const ticketId = "11111111-1111-4111-8111-111111111111";
  await mockSupportApi(page);
  const requests: string[] = [];
  page.on("request", (request) => {
    if (request.url().includes("/api/tickets")) {
      requests.push(`${request.method()} ${new URL(request.url()).pathname}`);
    }
  });

  await page.goto("/?ticket=00000000-0000-4000-8000-000000000000");

  await expect(page).toHaveURL(new RegExp(`ticket=${ticketId}`));
  await expect(page.getByRole("heading", { name: "What can we sort out today?" })).toBeVisible();
  await expect(page.locator(".inline-error")).toHaveCount(0);
  await expect(page.getByText("Ticket not found.")).toHaveCount(0);
  await expect(page.locator(".ticket-pill strong")).toContainText("1111-1111");
  expect(requests.filter((item) => item === "POST /api/tickets")).toHaveLength(1);
  expect(errors).toEqual([]);
});
