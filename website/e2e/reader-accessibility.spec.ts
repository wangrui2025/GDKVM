import { expect, test } from '@playwright/test';

test('paper action links and BibTeX remain readable and keyboard accessible', async ({ page }) => {
  await page.goto('en/');
  await page.locator('#bibtex-content').waitFor();
  const pre = page.locator('pre:has(#bibtex-content)');
  await expect(pre).toHaveAttribute('tabindex', '0');
  await pre.focus();
  await expect(pre).toBeFocused();
  for (const dark of [false, true]) {
    await page.evaluate(d => document.documentElement.classList.toggle('dark', d), dark);
    await page.waitForTimeout(250);
    const results = await page.locator('[data-paper-action], .copy-btn').evaluateAll(nodes => {
      const canvas = document.createElement('canvas');
      canvas.width = canvas.height = 1;
      const ctx = canvas.getContext('2d')!;
      function luminance(color: string) {
        ctx.clearRect(0, 0, 1, 1);
        ctx.fillStyle = color;
        ctx.fillRect(0, 0, 1, 1);
        return Array.from(ctx.getImageData(0, 0, 1, 1).data.slice(0, 3))
          .map(c => c / 255)
          .map(c => c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4)
          .reduce((sum, c, i) => sum + c * [0.2126, 0.7152, 0.0722][i], 0);
      }
      return nodes.filter(n => n.getClientRects().length > 0).map(n => {
        const s = getComputedStyle(n);
        const fg = luminance(s.color), bg = luminance(s.backgroundColor);
        return { contrast: (Math.max(fg, bg) + 0.05) / (Math.min(fg, bg) + 0.05), opacity: s.opacity, foreground:s.color, background:s.backgroundColor, target:n.className, label:n.textContent?.trim().slice(0,60) };
      });
    });
    expect(results.length).toBeGreaterThan(1);
    for (const result of results) {
      expect(result.opacity).toBe('1');
      expect(result.contrast, JSON.stringify(result)).toBeGreaterThanOrEqual(4.5);
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 2)).toBe(true);
  }
});

test('the paper BibTeX block copies both entries, OSA first', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText: async (value: string) => { document.body.dataset.copiedText = value; } },
    });
  });
  const groups = [
    ['@InProceedings{Wang_CVPR26_OSA,', '@InProceedings{Wang_ICCV25_GDKVM,'],
  ];
  for (const lang of ['en', 'zh']) {
    await page.goto(`${lang}/`);
    const entries = page.locator('article:has(button[data-copy-target])');
    await expect(entries).toHaveCount(groups.length);
    await expect(entries.locator('pre')).toHaveCount(groups.length);
    await expect(page.locator('#bibtex-websites')).toHaveCount(0);
    await expect(page.locator('article:has(button[data-copy-target])')).not.toContainText('@misc');
    for (const [i, headers] of groups.entries()) {
      const entry = entries.nth(i);
      const value = await entry.locator('pre code').innerText();
      expect(value.split('\n\n').map(text => text.split('\n')[0])).toEqual(headers);
      const button = entry.getByRole('button');
      await button.press('Enter');
      await expect(page.locator('body')).toHaveAttribute('data-copied-text', value);
      await expect(button).toHaveAttribute('data-copied', '');
    }
  }
});

for (const lang of ['en', 'zh']) {
  test(`Tab and Enter reach the visible paper title in ${lang}`, async ({ page }) => {
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.goto(lang + '/');
    await page.evaluate(() => document.fonts.ready);
    await page.keyboard.press('Tab');
    await expect(page.locator('a[href="#main-content"]').first()).toBeFocused();
    await page.keyboard.press('Enter');
    await expect(page.locator('main#main-content')).toBeFocused();
    const heading = page.locator('main h1').first();
    await expect(heading).toBeInViewport();
    await expect.poll(() => heading.evaluate(el => {
      const rect = el.getBoundingClientRect();
      return rect.top >= 0 && el.contains(document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2));
    })).toBe(true);
  });
}
