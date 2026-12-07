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
