// Inspect the final HTML after all build transforms. No network or running server.
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { join, relative, sep } from 'node:path';
import { parse } from 'parse5';

function inspect(html) {
  const page = { ids: new Map(), refs: [] };
  function visit(node) {
    const tag = node.tagName;
    if (tag) {
      const a = Object.fromEntries(node.attrs.map(x => [x.name, x.value]));
      if (tag === 'base' && a.href !== undefined) page.base ??= a.href;
      if (tag === 'html') page.lang = a.lang?.trim();
      if (tag === 'title' && node.parentNode.tagName === 'head')
        page.title = node.childNodes.some(c => c.value?.trim());
      for (const id of new Set([a.id, tag === 'a' && a.name])) {
        if (!id) continue;
        if (page.ids.has(id)) page.ids.set(id, 'duplicate');
        else page.ids.set(id, { tag, a });
      }
      const ref = (url, link = false) => {
        if (url !== undefined) page.refs.push({ tag, url, link });
      };
      if (tag === 'a' && a.href !== undefined) {
        page.first ??= a;
        ref(a.href, true);
      }
      if (tag === 'meta' && a['http-equiv']?.toLowerCase() === 'refresh') {
        ref(a.content?.match(/;\s*url\s*=\s*['"]?([^'"]+)/i)?.[1]?.trim(), true);
      }
      if (tag === 'link' && /\b(stylesheet|modulepreload|preload|icon|manifest)\b/i.test(a.rel)) ref(a.href);
      if (['script', 'img', 'source', 'video', 'audio', 'track', 'iframe'].includes(tag)) ref(a.src);
      if (tag === 'video') ref(a.poster);
      if (tag === 'astro-island') {
        ref(a['component-url']);
        ref(a['renderer-url']);
      }
    }
    // Inert template contents live in node.content, outside the active document.
    for (const child of node.childNodes ?? []) visit(child);
  }
  visit(parse(html));
  return page;
}

function audit(files, read, { home, skip, runtime = () => false }) {
  const root = new URL(home);
  assert.ok(root.pathname.endsWith('/'), 'Use a directory URL for the site root');
  const pages = new Map();
  const errors = [];
  const stats = { pages: 0, links: 0, assets: 0, fragments: 0, skips: 0 };
  for (const file of files) if (file.endsWith('.html')) pages.set(file, inspect(read(file)));
  stats.pages = pages.size;
  if (!pages.has('index.html')) errors.push('Missing dist/index.html. Build the site before running lint.');
  for (const [file, page] of pages) {
    const fail = message => errors.push(file + ' — ' + message);
    if (!page.lang || !page.title) fail('Set the document language and a nonempty head title.');
    for (const [id, target] of page.ids)
      if (target === 'duplicate') fail('Duplicate anchor #' + id + '. Give each target a unique id.');
    const id = skip?.(file);
    if (id) {
      stats.skips++;
      const target = page.ids.get(id);
      if (page.first?.href !== '#' + id || Number(page.first.tabindex) < 0 || 'hidden' in page.first)
        fail('Restore the first keyboard link to #' + id + '.');
      if (!target?.a || 'disabled' in target.a || 'hidden' in target.a ||
          (!('tabindex' in target.a) && !['input','button','select','textarea'].includes(target.tag)))
        fail('Make #' + id + ' focusable, for example with tabindex="-1".');
    }
    const source = new URL(file.replace(/(^|\/)index\.html$/, '$1'), root);
    const base = page.base === undefined ? source : new URL(page.base, source);
    for (const { tag, url, link } of page.refs) {
      const problem = reason => fail('<' + tag + '> ' + url.split('?')[0].slice(0, 165) + ' — ' + reason);
      let path, hash, dest;
      try {
        dest = new URL(url, base);
        if (dest.origin !== root.origin) continue;
        if (!dest.pathname.startsWith(root.pathname)) {
          if (!/^(?:https?:)?\/\//i.test(url)) problem('Include the site base path ' + root.pathname);
          continue;
        }
        path = decodeURIComponent(dest.pathname.slice(root.pathname.length));
        hash = decodeURIComponent(dest.hash.slice(1).split(':~:')[0]);
      } catch {
        problem('Invalid URL or percent encoding.');
        continue;
      }
      if (runtime(path, tag, dest)) continue;
      const candidates = !path || path.endsWith('/')
        ? [path + 'index.html']
        : [path, path + '/index.html', path + '.html'];
      const key = candidates.find(p => files.has(p));
      if (!key) {
        problem('Missing local output. Fix the path or publish the referenced file.');
        continue;
      }
      if (link) stats.links++;
      else stats.assets++;
      if (!link || !hash || !pages.has(key) || hash.toLowerCase() === 'top') continue;
      stats.fragments++;
      if (!pages.get(key).ids.has(hash)) problem('Missing #' + hash.slice(0, 100) + ' in ' + key + '. Link to a rendered section.');
    }
  }
  if (stats.skips === 0 && skip)
    errors.push('No pages matched the keyboard navigation check. Check the routes and output directory.');
  return { errors, stats };
}

// Negative controls keep a broken detector from accepting an empty result.
function checkDetector() {
  const page = '<html lang="en"><title>Test</title><a href="#main">Read</a>' +
    '<main id="main" tabindex="-1"><a href="next/#%E4%B8%AD">Next</a><img src="art.png"></main>';
  const files = new Set(['index.html', 'next/index.html', 'art.png']);
  const check = markup => audit(files, f => f === 'index.html' ? markup :
    '<html lang="zh"><title>Next</title><p id="中"></p><template><div id="ghost"></div></template>',
    { home: 'https://example.org/sub/', skip: f => f === 'index.html' && 'main' }).errors;
  assert.deepEqual(check(page), []);
  for (const [from, to, reason] of [
    ['#main', '#gone', 'first keyboard'],
    ['tabindex', 'data-unused', 'focusable'],
    ['next/', 'missing/', 'Missing local'],
    ['%E4%B8%AD', 'ghost', 'Missing #ghost'],
    ['art.png', 'gone.png', 'Missing local'],
    ['</main>', '<i id="main"></i></main>', 'Duplicate anchor'],
  ]) assert.ok(check(page.replace(from, to)).some(error => error.includes(reason)), 'Detector missed ' + reason);
}

function lint(options) {
  const dir = 'dist';
  const files = new Set(readdirSync(dir, { recursive: true, withFileTypes: true })
    .filter(e => e.isFile()).map(e => relative(dir, join(e.parentPath, e.name)).split(sep).join('/')));
  checkDetector();
  const { errors, stats } = audit(files, file => readFileSync(join(dir, file), 'utf8'), options);
  console.log('Built HTML lint', JSON.stringify(stats));
  if (errors.length) {
    for (const error of errors.slice(0, 25)) console.error(error);
    throw new Error(errors.length + ' built HTML violation(s). Fix the source and rebuild.');
  }
}

lint({
  home: 'https://wangrui2025.github.io/GDKVM/',
  skip: file => /^(en|zh)\//.test(file) ? 'main-content' : null,
});
