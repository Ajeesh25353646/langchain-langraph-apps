import { expect, test, type Page } from "@playwright/test";

import { mockSupportApi } from "./fixtures";

async function expectFixedShell(page: Page, viewportHeight: number) {
  await mockSupportApi(page);
  await page.goto("/");
  await expect(page.locator("#support-message")).toBeVisible();
  await page.waitForFunction(() => new URLSearchParams(window.location.search).has("ticket"));
  const monitoring = page.getByRole("link", { name: /Monitoring/ });
  await expect(monitoring).toBeVisible();
  await expect(page.locator(".composer-box")).toBeVisible();

  const opsBox = await monitoring.boundingBox();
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

  test("laptop viewport keeps Monitoring and composer visible without page scroll", async ({ page }) => {
    await expectFixedShell(page, 720);
  });
});

test.describe("customer shell fits mobile viewport", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test("mobile viewport keeps Monitoring and composer visible without page scroll", async ({ page }) => {
    await expectFixedShell(page, 844);
  });
});

async function readWelcomeGeometry(page: Page) {
  return page.evaluate(() => {
    const cards = [...document.querySelectorAll<HTMLElement>(".prompt-card")].map((card) => {
      const title = card.querySelector("strong")!;
      const quote = card.querySelector("small")!;
      const box = card.getBoundingClientRect();
      const titleBox = title.getBoundingClientRect();
      const quoteBox = quote.getBoundingClientRect();
      let top = 0;
      let bottom = window.innerHeight;
      for (let node = card.parentElement; node; node = node.parentElement) {
        if (getComputedStyle(node).overflowY !== "visible") {
          const rect = node.getBoundingClientRect();
          top = Math.max(top, rect.top);
          bottom = Math.min(bottom, rect.bottom);
        }
      }
      return {
        title: title.textContent,
        titleBox: [titleBox.top, titleBox.bottom],
        quoteBox: [quoteBox.top, quoteBox.bottom],
        box: [box.top, box.bottom],
        visibleTop: top,
        visibleBottom: bottom,
      };
    });
    const composer = document.querySelector<HTMLElement>(".composer-box")!.getBoundingClientRect();
    const route = document.querySelector<HTMLElement>(".route-panel")!.getBoundingClientRect();
    const routeNote = document.querySelector<HTMLElement>(".route-panel .route-note")!.getBoundingClientRect();
    const routeNodes = [...document.querySelectorAll<HTMLElement>(".route-panel .route-node")].map(
      (node) => node.getBoundingClientRect().bottom,
    );
    return {
      cards,
      composerTop: composer.top,
      composerBottom: composer.bottom,
      routeTop: route.top,
      routeBottom: route.bottom,
      routeNoteTop: routeNote.top,
      routeNoteBottom: routeNote.bottom,
      routeNodes,
      pageScrolls: document.documentElement.scrollHeight > window.innerHeight + 1,
    };
  });
}

for (const viewport of [
  { width: 1440, height: 900 },
  { width: 1366, height: 768 },
  { width: 1366, height: 625 },
  { width: 1280, height: 720 },
  { width: 1280, height: 540 },
  { width: 1024, height: 768 },
  { width: 900, height: 650 },
  { width: 768, height: 640 },
  { width: 390, height: 844 },
  { width: 375, height: 667 },
]) {
  test.describe(`prompt cards at ${viewport.width}x${viewport.height}`, () => {
    test.use({ viewport });

    test("cards keep titles and quotes visible above the composer", async ({ page }) => {
      await mockSupportApi(page);
      await page.goto("/");
      await expect(page.locator("#support-message")).toBeVisible();
      await page.waitForFunction(() => new URLSearchParams(window.location.search).has("ticket"));
      await expect(page.locator(".composer-box")).toBeVisible();

      const geometry = await readWelcomeGeometry(page);
      for (const card of geometry.cards) {
        expect(card.titleBox[0], `${card.title} title starts inside clipping box`).toBeGreaterThanOrEqual(card.visibleTop - 1);
        expect(card.titleBox[1], `${card.title} title is not clipped`).toBeLessThanOrEqual(card.visibleBottom + 1);
        expect(card.quoteBox[0], `${card.title} quote starts inside clipping box`).toBeGreaterThanOrEqual(card.visibleTop - 1);
        expect(card.quoteBox[1], `${card.title} quote is not clipped`).toBeLessThanOrEqual(card.visibleBottom + 1);
        expect(card.quoteBox[1], `${card.title} quote sits above the composer`).toBeLessThanOrEqual(geometry.composerTop + 1);
      }
      expect(geometry.composerBottom).toBeLessThanOrEqual(viewport.height + 1);
      expect(geometry.routeNoteTop, "route note starts inside route panel").toBeGreaterThanOrEqual(geometry.routeTop - 1);
      expect(geometry.routeNoteBottom, "route note is not clipped by route panel").toBeLessThanOrEqual(geometry.routeBottom + 1);
      for (const bottom of geometry.routeNodes) {
        expect(bottom, "route step is not clipped by route panel").toBeLessThanOrEqual(geometry.routeBottom + 1);
      }
      expect(geometry.pageScrolls).toBe(false);
    });
  });
}

for (const viewport of [
  { width: 1366, height: 480 },
  { width: 360, height: 560 },
  { width: 320, height: 520 },
]) {
  test.describe(`short fallback at ${viewport.width}x${viewport.height}`, () => {
    test.use({ viewport });

    test("cards remain reachable without the composer covering them", async ({ page }) => {
      await mockSupportApi(page);
      await page.goto("/");
      await expect(page.locator("#support-message")).toBeVisible();
      await page.waitForFunction(() => new URLSearchParams(window.location.search).has("ticket"));
      await expect(page.locator(".composer-box")).toBeVisible();

      const cards = page.locator(".prompt-card");
      for (let i = 0; i < await cards.count(); i += 1) {
        const card = cards.nth(i);
        await card.scrollIntoViewIfNeeded();
        const geometry = await readWelcomeGeometry(page);
        const item = geometry.cards[i];
        expect(item.box[0], `card ${i} top is in the viewport`).toBeGreaterThanOrEqual(0);
        expect(item.quoteBox[1], `card ${i} quote is not overlaid by composer`).toBeLessThanOrEqual(geometry.composerTop + 1);
        expect(item.titleBox[1], `card ${i} title is fully readable`).toBeLessThanOrEqual(item.visibleBottom + 1);
        expect(item.quoteBox[1], `card ${i} quote is fully readable`).toBeLessThanOrEqual(item.visibleBottom + 1);
      }
      const geometry = await readWelcomeGeometry(page);
      expect(geometry.routeNoteTop, "route note starts inside route panel").toBeGreaterThanOrEqual(geometry.routeTop - 1);
      expect(geometry.routeNoteBottom, "route note is not clipped by route panel").toBeLessThanOrEqual(geometry.routeBottom + 1);
      for (const bottom of geometry.routeNodes) {
        expect(bottom, "route step is not clipped by route panel").toBeLessThanOrEqual(geometry.routeBottom + 1);
      }
    });
  });
}
