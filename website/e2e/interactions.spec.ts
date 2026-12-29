import { test, expect } from '@playwright/test';

test('paper and resource actions hold their position through hover and press', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 956 });
  for (const colorScheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
    await page.goto('en/');
    const action = page.locator('a.site-control--action').first();
    const resource = page.locator('a.site-control--compact').first();

    for (const control of [action, resource]) {
      await control.scrollIntoViewIfNeeded();
      await page.mouse.move(0, 0);
      const box = (await control.boundingBox())!;
      const icon = (await control.locator('.control-icon svg').boundingBox())!;
      expect(Math.min(box.width, box.height)).toBeGreaterThanOrEqual(32);
      expect(icon.y + icon.height / 2).toBeCloseTo(box.y + box.height / 2, 0);
      const background = () => control.evaluate(el => getComputedStyle(el).backgroundColor);
      const idle = await background();

      await control.hover();
      await expect.poll(background).not.toBe(idle);
      const hovered = await background();
      expect(await control.boundingBox()).toEqual(box);
      await control.evaluate(el => el.addEventListener('click', event => event.preventDefault(), { once: true }));
      await page.mouse.down();
      try {
        await expect.poll(background).not.toBe(hovered);
        expect(await control.boundingBox()).toEqual(box);
      } finally {
        await page.mouse.up();
      }
    }
    const transition = await action.evaluate(el => getComputedStyle(el).transitionDuration);
    expect(transition.split(',').every(value => parseFloat(value) <= 0.00001)).toBe(true);
  }
});

test('keyboard focus and theme state survive the language switch', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' });
  await page.goto('en/');
  const theme = page.getByRole('button', { name: 'Dark theme' });
  await expect(theme).toBeEnabled();
  await page.keyboard.press('Tab');
  await theme.focus();
  await expect(theme).toBeFocused();
  await expect(theme).toHaveCSS('outline-style', 'solid');
  await expect(theme).toHaveCSS('outline-width', '2px');
  await expect(theme).toHaveAttribute('aria-pressed', 'false');
  await page.keyboard.press('Space');
  await expect(theme).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('html')).toHaveClass(/dark/);

  await page.getByRole('link', { name: /Switch language: 中文/ }).click();
  await expect(page).toHaveURL(/\/zh\/$/);
  const translated = page.getByRole('button', { name: '深色模式' });
  await expect(translated).toBeEnabled();
  await expect(translated).toHaveAttribute('aria-pressed', 'true');
  await translated.click();
  await expect(translated).toHaveAttribute('aria-pressed', 'false');
  await expect(page.locator('html')).not.toHaveClass(/dark/);
});

test.describe('touch page settings', () => {
  test.use({ hasTouch: true, colorScheme: 'light', viewport: { width: 440, height: 956 } });

  test('tappable controls fit the phone and either side of the desktop breakpoint', async ({ page }) => {
    await page.goto('zh/reprod/', { waitUntil: 'domcontentloaded' });
    const settings = page.getByRole('navigation', { name: '页面设置' });
    const theme = settings.getByRole('button');
    const language = settings.getByRole('link');
    for (const width of [440, 640, 768, 1023, 1024]) {
      await page.setViewportSize({ width, height: 956 });
      const button = (await theme.boundingBox())!;
      const link = (await language.boundingBox())!;
      expect(Math.min(button.width, button.height, link.width, link.height)).toBeGreaterThanOrEqual(40);
      expect(button.y + button.height / 2).toBeCloseTo(link.y + link.height / 2, 0);
      expect(link.x - (button.x + button.width)).toBeGreaterThanOrEqual(8);
      expect(link.x + link.width).toBeLessThan(width);
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width + 1);
      if (width < 1024) {
        const heading = (await page.getByRole('heading', { level: 1 }).boundingBox())!;
        expect(link.y + link.height).toBeLessThan(heading.y);
      }
    }
    await page.setViewportSize({ width: 440, height: 956 });
    await theme.tap();
    await expect(theme).toHaveAttribute('aria-pressed', 'true');
    await language.tap();
    await expect(page).toHaveURL(/\/en\/reprod\/$/);
    await expect(page.getByRole('button', { name: 'Dark theme' })).toHaveAttribute('aria-pressed', 'true');
  });
});

declare global {
  interface Window {
    clipboardTest: { text: string; complete: (success: boolean) => void };
  }
}

test('BibTeX copy acknowledges the real clipboard outcome and keeps its space', async ({ page }) => {
  await page.setViewportSize({ width: 440, height: 956 });
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', {
      value: {
        writeText(text: string) {
          return new Promise<void>((resolve, reject) => {
            window.clipboardTest = { text, complete: success => success ? resolve() : reject(new Error('Denied')) };
          });
        },
      },
    });
  });
  await page.goto('en/');
  const citation = page.locator('#BibTeX');
  const copy = citation.getByRole('button', { name: 'Copy BibTeX' });
  const code = citation.locator('#bibtex-content');
  const status = citation.getByRole('status');
  await copy.scrollIntoViewIfNeeded();
  const width = (await copy.boundingBox())!.width;
  await expect(copy).toHaveAttribute('data-copy-state', 'idle');
  await copy.click();
  await expect(copy).toBeDisabled();
  await expect(status).toBeEmpty();
  expect(await page.evaluate(() => window.clipboardTest.text)).toBe(await code.textContent());

  await page.evaluate(() => window.clipboardTest.complete(true));
  await expect(status).toHaveText('Copied!');
  await expect(copy.locator('[data-copy-face="success"]')).toBeVisible();
  expect((await copy.boundingBox())!.width).toBe(width);

  await copy.click();
  await page.evaluate(() => window.clipboardTest.complete(false));
  await expect(status).toHaveText('Copy failed');
  await expect(copy.locator('[data-copy-face="error"]')).toBeVisible();
  expect((await copy.boundingBox())!.width).toBe(width);
  await expect(copy).toHaveAttribute('data-copy-state', 'idle');
  await expect(status).toBeEmpty();

  await page.emulateMedia({ media: 'print' });
  await expect(copy).toBeHidden();
  await expect(code).toBeVisible();
});
