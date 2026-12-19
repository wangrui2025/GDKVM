import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { strict as assert } from 'node:assert';

// Each site builds independently. An explicit second site root also checks
// the actual checked-out sources without fetching or executing a peer project.
const shared = [
  'src/components/PaperPage.astro',
  'src/components/ActionButton.astro',
  'src/components/Section.astro',
  'src/content/homepage/citations.ts',
  'e2e/paper-page.spec.ts',
];
const peer = process.argv[2];
const digest = createHash('sha256');
for (const file of shared) {
  const source = readFileSync(file, 'utf8').replaceAll('\r\n', '\n');
  if (peer) assert.equal(source, readFileSync(join(peer, file), 'utf8').replaceAll('\r\n', '\n'), file);
  digest.update(file).update('\0').update(source).update('\0');
}
const actual = digest.digest('hex');
const expected = 'dcfbec70e116ce745b10e1d874b88dcc00956a98bcdcaf30689667eb9e884d96';
console.log('Paper template SHA-256', actual);
assert.equal(actual, expected, 'Review both sites together before updating the paper template digest');
