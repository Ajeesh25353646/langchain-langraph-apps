import { expect, test } from "@playwright/test";

import { mockSupportApi, watchConsole } from "./fixtures";

test("pre-hydration extension attributes do not disrupt the customer studio", async ({ page }) => {
  const errors = watchConsole(page);
  await mockSupportApi(page);
  await page.addInitScript(() => {
    const observed = new WeakSet<Element>();
    const mutate = (node: Node) => {
      if (!(node instanceof Element) || observed.has(node)) return;
      observed.add(node);
      if (node.tagName === "DIV") node.setAttribute("bis_skin_checked", "1");
      if (node.tagName === "BODY") {
        node.setAttribute("__processed_58ac9c06-724c-4c21-b721-3dc474b1e025__", "true");
        node.setAttribute("bis_register", "W3sibWFzdGVyIjp0cnVlfQ==");
      }
    };

    const observer = new MutationObserver((records) => {
      for (const record of records) {
        for (const node of record.addedNodes) {
          if (!(node instanceof Element)) continue;
          mutate(node);
          node.querySelectorAll("div, body").forEach(mutate);
        }
      }
    });
    observer.observe(document, { childList: true, subtree: true });
  });

  await page.goto("/");

  await expect(page.getByRole("heading", { name: "What can we sort out today?" })).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Tell us what happened" })).toBeVisible();
  expect(errors).toEqual([]);
});
