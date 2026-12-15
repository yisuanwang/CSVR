import { access, mkdir, readFile, rename, writeFile, open } from 'node:fs/promises';
import { join } from 'node:path';
import { createInterface } from 'node:readline/promises';
import { setTimeout as sleep } from 'node:timers/promises';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright-core';

const { values } = parseArgs({
  options: {
    out: { type: 'string' },
    frames: { type: 'string', default: '97' },
    view: { type: 'string', default: 'A' },
    chromium: { type: 'string' },
    url: { type: 'string', default: 'http://127.0.0.1:8000' },
    actions: { type: 'string' },
    rendered: { type: 'string' },
    interactive: { type: 'boolean' },
  },
});
const count = Number(values.frames);
const actions = new Set(['arm', 'release', 'retry', 'confirm', 'cross']);
if (
  !values.out ||
  !values.chromium ||
  !Number.isInteger(count) ||
  count < 1 ||
  !['A', 'B'].includes(values.view)
) {
  throw Error('Supply --out DIR --chromium PATH [--view A|B] [--frames positive-integer]');
}
if (values.interactive && !values.rendered) throw Error('--interactive requires --rendered DIR');
const schedule = values.actions ? JSON.parse(await readFile(values.actions, 'utf8')) : {};
for (const [tick, commands] of Object.entries(schedule)) {
  if (!/^\d+$/.test(tick) || !Array.isArray(commands) || commands.some((a) => !actions.has(a))) {
    throw Error('Invalid action schedule at frame ' + tick);
  }
}
async function waitUntilFile(path) {
  const end = Date.now() + 600_000;
  while (Date.now() < end) {
    try {
      await access(path);
      return;
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
    }
    await sleep(100);
  }
  throw Error('Timed out waiting for ' + path);
}
await mkdir(values.out, { recursive: false });
const target = new URL(values.url);
target.searchParams.set('manual', '1');
const browser = await chromium.launch({
  executablePath: values.chromium,
  headless: true,
  args: [
    '--disable-dev-shm-usage',
    '--use-gl=angle',
    '--use-angle=swiftshader',
    '--enable-unsafe-swiftshader',
  ],
});
const input = values.interactive
  ? createInterface({ input: process.stdin, output: process.stdout })
  : null;
let log;
try {
  const page = await browser.newPage();
  await page.goto(target.toString());
  await page.waitForFunction(() => typeof window.liveGorge === 'function');
  log = await open(join(values.out, 'state.jsonl'), 'wx');
  if (values.rendered) await waitUntilFile(join(values.rendered, 'ready'));
  const seat = values.view === 'A' ? 0 : 1;
  let pending = [];
  let chunk = 0;
  for (let i = 0; i < count; i++) {
    const commands = [...(schedule[i] || []), ...pending];
    pending = [];
    const { image, state } = await page.evaluate(
      ({ i, commands, seat }) => {
        const frame = window.liveGorge(i, commands, true);
        return { state: frame.state, image: frame.images[seat] };
      },
      { i, commands, seat },
    );
    const path = join(values.out, 'frame_' + String(i).padStart(6, '0') + '.jpg');
    await writeFile(path + '.tmp', Buffer.from(image, 'base64'));
    await rename(path + '.tmp', path);
    await log.writeFile(JSON.stringify({ frame: i, commands, state }) + '\n');
    if ((i === 8 || (i > 8 && (i - 8) % 16 === 0)) && i + 1 < count && values.rendered) {
      await waitUntilFile(
        join(values.rendered, 'chunk_' + String(chunk++).padStart(4, '0') + '.mp4'),
      );
      if (input) {
        for (;;) {
          const line = await input.question(
            'After viewing this chunk, enter arm, release, confirm, cross, or Enter: ',
          );
          const typed = line.trim().split(/\s+/).filter(Boolean);
          if (typed.every((a) => actions.has(a))) {
            pending = typed;
            break;
          }
        }
      }
    }
  }
  console.log('Captured', count, 'frames from Player', values.view);
} finally {
  input?.close();
  await log?.close();
  await browser.close();
}
