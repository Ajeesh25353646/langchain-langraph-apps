import { expect, test, type Page } from "@playwright/test";

import { mockSupportApi } from "./fixtures";

async function expectFixedShell(page: Page, viewportHeight: number) {
  await mockSupportApi(page);
  await page.goto("/");
  await expect(page.locator("#support-message")).toBeVisible();

  const operations = page.getByRole("link", { name: /Operations/ });
  const opsBox = await operations.boundingBox();
  expect(opsBox).not.toBeNull();
  expect(opsBox!.y).toBeGreaterThanOrEqual(0);
  expect(opsBox!.y + opsBox!.height).toBeLessThanOrEqual(viewportHeight + 1);

  const composerBox = await page.locator(".composer-box").boundingBox();
  expect(composerBox).not.toBeNull();
  expect(composerBox!.y + composerBox!.height).toBeLessThanOrEqual(viewportHeight + 1);

  const pageScrolls = await page.evaluate(
    () => document.documentElement.scrollHeight > window.innerHeight + 1,
  );
  expect(pageScrolls).toBe(false);
}

test.describe("customer shell fits the viewport", () => {
  test.use({ viewport: { width: 1280, height: 720 } });

  test("laptop viewport keeps Operations and composer visible without page scroll", async ({ page }) => {
    await expectFixedShell(page, 720);
  });
});

test.describe("customer shell fits mobile viewport", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test("mobile viewport keeps Operations and composer visible without page scroll", async ({ page }) => {
    await expectFixedShell(page, 844);
  });
});
