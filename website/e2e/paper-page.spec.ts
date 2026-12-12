import { test, expect } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { citations } from '../src/content/homepage/citations';

for (const lang of ['en', 'zh'] as const) {
  test(`paper resources and citations remain accessible in ${lang}`, async ({ page }) => {
    const paper = JSON.parse(readFileSync(`src/content/homepage/${lang}.json`, 'utf8'));
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.goto(lang + '/');
    await page.evaluate(() => document.fonts.ready);
    const header = page.locator('[data-paper-header]');
    const nav = header.getByRole('navigation', { name: paper.resourcesTitle });
    const links = nav.getByRole('link');
    await expect(header.getByRole('heading', { level: 1 })).toHaveText(paper.publicationTitle);
    await expect(links).toHaveCount(6);
    const targets = await links.evaluateAll(nodes => nodes.map(node => node.getAttribute('href')));
    const root = new URL(page.url()).pathname;
    expect(targets.slice(0, 3)).toEqual([
      expect.stringMatching(/^https:\/\/openaccess\.thecvf\.com\/content\//),
      expect.stringMatching(/^https:\/\/arxiv\.org\/abs\//),
      expect.stringMatching(/^https:\/\/github\.com\//),
    ]);
    if (root.startsWith('/osa/')) {
      expect(targets.slice(3)).toEqual([root + 'poster/', root + 'slides/', '#bibtex']);
    } else {
      expect(targets.slice(3)).toEqual([root + 'reprod/', expect.stringMatching(/^https:\/\/iccv\.thecvf\.com\//), '#BibTeX']);
      await expect(page.locator('aside a[href="' + root + 'tool/"]')).toHaveCount(1);
      await expect(page.locator('aside a[href^="https://huggingface.co/collections/"]')).toHaveCount(1);
    }

    for (const dark of [false, true]) {
      await page.evaluate(value => document.documentElement.classList.toggle('dark', value), dark);
      const logo = await header.locator('img').boundingBox();
      const title = await header.locator('h1').boundingBox();
      expect(logo!.y + logo!.height).toBeLessThan(title!.y);
      await expect(header.locator('h1')).toHaveCSS('font-size', '36px');
      await expect(page.locator('figure figcaption').first()).toHaveCSS('font-size', '14px');
      const geometry = () => links.evaluateAll(nodes => nodes.map(link => {
        const { x, y, width, height } = link.getBoundingClientRect();
        return { x, y, width, height };
      }));
      const resting = await geometry();
      for (const [i, link] of (await links.all()).entries()) {
        expect(resting[i].height).toBeGreaterThanOrEqual(44);
        expect(resting[i].y + resting[i].height).toBeLessThan(page.viewportSize()!.height);
        await expect(link).toHaveAccessibleName(/\S/);
        await link.hover();
        expect(await geometry()).toEqual(resting);
      }
    }
    await links.nth(4).focus();
    await page.keyboard.press('Tab');
    await expect(links.last()).toBeFocused();
    await expect(links.last()).toHaveCSS('outline-style', 'solid');
    await page.keyboard.press('Enter');
    await expect(page.locator('#bibtex-content')).toBeInViewport();
    for (const { id, bibtex } of citations(lang)) await expect(page.locator('#' + id)).toHaveJSProperty('textContent', bibtex);
  });
}
