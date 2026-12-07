/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// @ts-check
const { test, expect } = require('@playwright/test');

/**
 * Minimal smoke test: the real production App.tsx (not the scripted CloudXRComponentTest.tsx
 * harness), running against MockCloudXR via the build-time @nvidia/cloudxr alias
 * (webpack.app-mock.js, :8082), under IWER emulation (no headset). Just proves the app loads
 * and a session can be connected - the foundation the client-UI-state tests (passthrough-only,
 * missing-panel, stale-tab, certificate, client-not-loaded) build on top of.
 */

test('opens the real app against MockCloudXR and connects', async ({ page }) => {
  const consoleLines = [];
  page.on('console', msg => consoleLines.push(msg.text()));

  await page.goto('http://localhost:8082/');

  await page.click('#startButton', { timeout: 15000 });

  // CloudXRComponent itself logs this unconditionally in onStreamStarted, before calling
  // onStatusChange(true, 'Connected') - the same signal-of-record used throughout this
  // repo's other Playwright coverage (CloudXRComponentTest.spec.js).
  await expect
    .poll(() => consoleLines.some(l => l.includes('CloudXR stream started')), {
      timeout: 15000,
      message: () => `never saw a stream start; console so far:\n${consoleLines.join('\n')}`,
    })
    .toBe(true);
});

// Inspect the real App's XR store through React's test-only DevTools hook. This
// catches effects replacing the initial options after createXRStore has run.
test('controller visibility updates preserve the video-masked pointing rays', async ({ page }) => {
  await page.addInitScript(() => {
    window.__testXRStores = new Set();
    window.__REACT_DEVTOOLS_GLOBAL_HOOK__ = {
      supportsFiber: true,
      inject: () => 1,
      onCommitFiberUnmount() {},
      onCommitFiberRoot(_id, root) {
        const visit = fiber => {
          if (!fiber) return;
          let hook = fiber.memoizedState;
          while (hook && Object.prototype.hasOwnProperty.call(hook, 'memoizedState')) {
            const state = hook.memoizedState;
            for (const value of Array.isArray(state) ? state : [state]) {
              if (value && typeof value.setController === 'function') {
                window.__testXRStores.add(value);
              }
            }
            hook = hook.next;
          }
          visit(fiber.child);
          visit(fiber.sibling);
        };
        visit(root.current);
      },
    };
  });
  await page.goto('http://localhost:8082/?controllerVideoPriority=true');
  // The URL setting reaches the settings panel, which is what the app's config reads.
  await expect(page.locator('#controllerVideoPriority')).toHaveValue('true');
  const options = () =>
    page.evaluate(() => {
      const stores = [...window.__testXRStores];
      const controller = stores.at(-1)?.getState().controller;
      const Material = controller?.rayPointer?.rayModel?.materialClass;
      const material = Material && new Material();
      const masked = material?.userData.controllerPointerVideoMask === true;
      material?.dispose();
      return { model: controller?.model, masked };
    });
  await expect.poll(options).toEqual({ model: true, masked: true });
  // Dispatch the actual settings event even when the advanced section is folded.
  for (const [value, model] of [
    ['hide', false],
    ['show', true],
  ]) {
    await page.locator('#controllerModelVisibility').evaluate((element, value) => {
      element.value = value;
      element.dispatchEvent(new Event('change', { bubbles: true }));
    }, value);
    await expect.poll(options).toEqual({ model, masked: true });
  }
});
