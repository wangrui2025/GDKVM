# Website development and acceptance

This page routes maintenance to the existing website implementation; it does not
replace the paper, source data, or design specification.

| Area | Local owner and acceptance |
| --- | --- |
| Agent reading | Source-derived localized guide, llms.txt, agent/site.json and agent/SKILL.md; `scripts/check-agent-reader.mjs` validates the built files. Follow the cited paper and project source before claiming scientific results. |
| Design language | [DESIGN.md](DESIGN.md), `src/styles/tokens.css`, shared components and existing design guards; preserve the paper/poster/print roles. |
| Responsive | Use the measured desktop viewport when available. For isolated tests use the single Chromium profile at 1280×800 CSS pixels, DPR 2. Record simulation separately from physical observations. Check both languages, keyboard navigation, themes, overflow, and copy behavior. |
| Human expression | Localized content and paper source are authoritative. Preserve evidence, dates, figures, reproducibility limitations and the scientific distinction between examples and results. |
| Engineering | From the site root run `pnpm install --frozen-lockfile && pnpm build`. Reuse the current lockfile, framework and output checks. |
| CI/release | Existing GitHub Actions and Pages workflow own validation and main publication; verify the exact candidate and actual served version before claiming release. No second provider. |
| Public output | Use approved public paper and project materials only. Do not add account credentials, private data, or inaccessible sources to published output. |
| Accessibility/performance | Existing design/browser suite plus `e2e/reader-accessibility.spec.ts` verifies contrast and keyboard access of paper controls. Check relevant page-level accessibility and loading behavior, and distinguish unrun checks. |
| Governance | Repository AGENTS, local design and this development route locate the actual code and tests. Check active PRs and current branch before making changes. |

This is an implementation map, not a blanket PASS; current test and deployment
evidence must be obtained for each change. Real device and independent-reader
behavior are separate from browser simulation and build results.

Feature-level goals and protected semantics: [Feature Design](../docs/design/features/README.md). This file retains its existing ownership and history.

## Paper template and regression checks

Use Node 22.23.4 or later. Keep TypeScript within the peer range of `@astrojs/check`. Install the locked dependencies using the command above. After building, run `npx playwright install --only-shell chromium`, `npx playwright test` and `npm run test:agent-reader`. Use the bundled headless engine. The test runner manages its own preview process.

`src/components/HomePage.astro` supplies the localized publication data, routes and project-specific sections. Edit paper text in `src/content/homepage/{en,zh}.json`. Keep the shared resource order, figure, abstract and citation rendering in `PaperPage.astro`.

Each build checks the SHA-256 of the shared components, citation source and browser test. For a template change, compare the two checked-out website roots with `node scripts/check-paper-template.mjs <other-site-root>` before updating the expected digest in both scripts. The comparison reads only the listed files. Review the paired changes and rerun both builds and browser suites. Neither deployment depends on reaching the other repository.

`e2e/paper-page.spec.ts` checks the logo's clearance above the title, real destinations, stable hover geometry, keyboard focus, and the text of the paper BibTeX group. `e2e/reader-accessibility.spec.ts` checks contrast and copied text. Confirm the actual Pages URLs and publication metadata on release.

### Small citation and copy edits

For small localized content or citation edits, keep local verification proportional: run `npm run build` and the affected Playwright specs (for example `npx playwright test e2e/paper-page.spec.ts e2e/reader-accessibility.spec.ts`), then rely on automatic PR checks and the post-merge main deployment's full browser suite as the final hosted evidence. Do not add a manual branch validation dispatch for low-risk copy edits. When the change touches a shared paper-template file, still apply the matching change in the peer repository and update the expected digest as described above.

## Recurring engineering and performance review

Every **30 calendar days**, review current reliability, duplicated work, loading and interaction performance, media transfer, and build/maintenance costs; every **90 days**, deepen the review with representative user journeys and comparable measurements. Investigate confirmed regressions promptly. Implement only evidence-backed improvements; preserve content accuracy, accessibility, privacy, existing tests and release gates. Record measured results (or a justified no-change outcome) and next review date separately from delivered changes. Do not force code changes, new dependencies, hosted builds or deployments merely to satisfy the cadence.

## Owner-facing visual review

When asking the owner to judge appearance, show the images directly or provide one HTML file with all review images embedded. For a comparison, put before and after side by side under the same content, viewport, theme and interaction state. Label both views, the device or simulated viewport, and the theme, and identify the baseline and candidate.

Open the delivered entry point and confirm that the images are visible to the intended recipient within the existing access permissions. Use Markdown links as an evidence index. A link-only index does not complete visual review. Record functional checks and release acceptance separately.
