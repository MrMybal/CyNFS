import { execFileSync } from 'node:child_process';
import { copyFile, readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const command = process.argv[2] ?? 'build';
if (!['build', 'check'].includes(command)) throw new Error('Expected build or check');
const workspace = fileURLToPath(new URL('.', import.meta.url));
const pkg = JSON.parse(await readFile(new URL('node_modules/cydoc/package.json', import.meta.url), 'utf8'));
if (pkg.version !== '0.2.0') throw new Error(`CyDoc 0.2.0 is required; found ${pkg.version}`);
execFileSync(process.execPath, ['node_modules/cydoc/tools/cli.mjs', command, 'cydoc.config.json'], {
  cwd: workspace, stdio: 'inherit'
});
// CyDoc 0.2.0 ships a generic HTML shell with a demo favicon reference.
// Keep the real reader/bootstrap and provide application-owned metadata from source.
await copyFile(new URL('reader.html', import.meta.url), new URL('../Documentation/Documentation.html', import.meta.url));
