/**
 * Shared delegated click handlers for theme toggle and copy-to-clipboard
 * buttons. Bound to `document` via Layout.astro's inline `<script>` so the
 * handlers work after every view transition (Astro <ClientRouter />).
 *
 * Why a module script (not inline): the inline body is large enough that
 * extracting it keeps `Layout.astro` focused on layout/SEO concerns and
 * makes the handler unit-testable in isolation.
 */

const copyResetTimers = new WeakMap<HTMLButtonElement, number>();

async function copyText(button: HTMLButtonElement) {
  if (button.getAttribute('aria-disabled') === 'true') return;

  const text = document.getElementById(button.dataset.copyTarget ?? '')?.textContent;
  const status = button.nextElementSibling;
  if (!status) return;

  window.clearTimeout(copyResetTimers.get(button));
  button.dataset.copyState = 'idle';
  button.setAttribute('aria-disabled', 'true');
  status.textContent = '';

  let outcome: 'success' | 'error' = 'error';
  try {
    if (text != null && navigator.clipboard) {
      await navigator.clipboard.writeText(text);
      outcome = 'success';
    }
  } catch {
    // A denied clipboard write still needs visible and announced feedback.
  }

  button.removeAttribute('aria-disabled');
  if (!button.isConnected) return;
  button.dataset.copyState = outcome;
  status.textContent = (outcome === 'success' ? button.dataset.copySuccess : button.dataset.copyError) ?? '';
  copyResetTimers.set(button, window.setTimeout(() => {
    button.dataset.copyState = 'idle';
    status.textContent = '';
    copyResetTimers.delete(button);
  }, 3000));
}

function syncThemeControl() {
  const button = document.querySelector<HTMLButtonElement>('[data-action="theme-toggle"]');
  if (!button) return;
  button.setAttribute('aria-pressed', String(document.documentElement.classList.contains('dark')));
  button.disabled = false;
}

export function initDelegatedClickHandlers() {
  syncThemeControl();
  document.addEventListener('astro:after-swap', syncThemeControl);
  document.addEventListener('click', (e: Event) => {
    if (!(e.target instanceof Element)) return;

    const themeBtn = e.target.closest('[data-action="theme-toggle"]');
    if (themeBtn) {
      const html = document.documentElement;
      const isDark = html.classList.toggle('dark');
      syncThemeControl();
      try {
        localStorage.setItem('theme', isDark ? 'dark' : 'light');
      } catch {}
      // Update both light and dark theme-color meta tags so the browser
      // chrome (Android, iOS Safari) reflects the new scheme.
      document
        .querySelectorAll('meta[name="theme-color"]')
        .forEach((m) => m.setAttribute('content', isDark ? '#111827' : '#ffffff'));
      return;
    }

    const copyBtn = e.target.closest<HTMLButtonElement>('button[data-copy-target]');
    if (copyBtn) void copyText(copyBtn);
  });
}
