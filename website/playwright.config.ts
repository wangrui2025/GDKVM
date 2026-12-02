import { defineConfig } from '@playwright/test';

const port = Number(process.env.PLAYWRIGHT_TEST_PORT || 3333);
const previewOrigin = 'http://localhost:' + port;

export default defineConfig({
  testDir: './e2e',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  workers: process.env.CI ? 1 : undefined,
  reporter: [['list'], ['html', { open: 'never' }]],
  use: {
    baseURL: previewOrigin + '/GDKVM/',
    trace: 'on-first-retry',
  },
  projects: [
    {name:'chromium-desktop',use:{browserName:'chromium',channel:process.env.CI?undefined:'chrome',viewport:{width:1440,height:900}}},
    {name:'webkit-tablet',use:{browserName:'webkit',viewport:{width:1376,height:1032},deviceScaleFactor:2,isMobile:true,hasTouch:true}},
    {name:'webkit-mobile',use:{browserName:'webkit',viewport:{width:440,height:956},deviceScaleFactor:3,isMobile:true,hasTouch:true}},
  ],
  webServer: {
    command: 'npx astro preview --port ' + port,
    url: previewOrigin + '/GDKVM/',
    reuseExistingServer: !process.env.CI,
    env: { ASTRO_PREVIEW_BACKGROUND: '0' },
  },
});
