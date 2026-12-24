/**
 * Drives the real page in a real browser and checks what it shows.
 *
 *   node web/uat/flows.mjs http://localhost:5183/ [desktop|phone] [folder for screenshots]
 *
 * Needs playwright-core (set PLAYWRIGHT to its path) and a Chrome install. ENGINE=webkit runs it in Safari's engine.
 */
import { createRequire } from 'node:module';
import { join } from 'node:path';

const engines = createRequire(import.meta.url)(process.env.PLAYWRIGHT ?? 'playwright-core');
const [url = 'http://localhost:5183/', mode = 'desktop', shots = ''] = process.argv.slice(2);
const phone = mode === 'phone';
const engine = process.env.ENGINE ?? 'chrome';
const browser = engine === 'chrome' ? await engines.chromium.launch({ channel: 'chrome' }) : await engines[engine].launch();
const context = await browser.newContext(phone
  ? { viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true }
  : { viewport: { width: 1440, height: 900 } });
const page = await context.newPage();
const trouble = [];
page.on('pageerror', (e) => trouble.push(e.message));
page.on('console', (m) => m.type() === 'error' && trouble.push(m.text()));

let failed = 0;
const check = (name, ok, detail = '') => {
  if (!ok) failed += 1;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? `  ${detail}` : ''}`);
};
const shot = (name) => shots && page.screenshot({ path: join(shots, `${mode}-${name}.png`) });
const view = () => page.evaluate(() => window.arenapipe.player.now);
const shown = () => page.evaluate(() => document.querySelector('#screen').dataset.shown);
const settle = (camera, moment) => page.waitForFunction(([c, m]) => document.querySelector('#screen').dataset.shown === `${c}/${m}`, [camera, moment], { timeout: 20000 });

await page.goto(url, { waitUntil: 'load' });
await page.waitForFunction(() => document.querySelector('#screen')?.dataset.shown, null, { timeout: 30000 });
await page.waitForTimeout(3900);
check('opens on a frozen moment and ends its lap where it started', (await shown()) === '27/42', await shown());
check('nothing wider than the screen', (await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)) <= 0);
await shot('1-open');

// The same instant read from a camera file and from a moment file has to be the same picture.
const match = await page.evaluate(async () => {
  const { footage } = window.arenapipe;
  const never = new AbortController().signal;
  const pixels = (bitmap) => {
    const c = new OffscreenCanvas(160, 90);
    const x = c.getContext('2d');
    x.drawImage(bitmap, 0, 0, 160, 90);
    return x.getImageData(0, 0, 160, 90).data;
  };
  const gap = (a, b) => a.reduce((n, v, i) => n + Math.abs(v - b[i]), 0) / a.length;
  const out = [];
  for (const [camera, moment] of [[0, 0], [5, 49], [11, 50], [18, 77], [27, 42], [35, 149], [22, 100]]) {
    await footage.row(camera, Math.floor(moment / 50), never);
    const row = footage.rows.peek(`${camera}/${Math.floor(moment / 50)}`);
    await footage.column(moment, never);
    const column = footage.columns.peek(`${moment}`);
    const mine = pixels(row[moment % 50]);
    out.push({ camera, moment, same: gap(mine, pixels(column[camera])), nextCamera: gap(mine, pixels(column[(camera + 1) % 36])) });
  }
  return out;
});
for (const m of match) {
  check(`camera ${m.camera + 1} at moment ${m.moment} is the same picture both ways`, m.same < 6 && m.same * 4 < m.nextCamera,
    `difference ${m.same.toFixed(1)}, next camera ${m.nextCamera.toFixed(1)}`);
}

// Walking round, by hand and by keyboard.
await page.evaluate(() => window.arenapipe.player.seek(42));
await settle((await view()).camera, 42);
const box = await page.locator('#screen').boundingBox();
const before = (await view()).camera;
await page.mouse.move(box.x + box.width * 0.4, box.y + box.height / 2);
await page.mouse.down();
await page.mouse.move(box.x + box.width * 0.6, box.y + box.height / 2, { steps: 12 });
await page.waitForTimeout(250);
await page.mouse.up();
const after = (await view()).camera;
check('dragging a fifth of the picture walks about 4 cameras', Math.abs(((after - before + 36) % 36) - 4) <= 1, `${before} to ${after}`);
await page.locator('#screen').focus();
await page.keyboard.press('ArrowRight');
check('arrow keys walk too', (await view()).camera === (after + 1) % 36);
await page.locator('#ring').focus();
await page.keyboard.press('ArrowLeft');
check('the ring works from the keyboard', (await view()).camera === after);

// The headline number is the arithmetic for this moment.
for (const m of [0, 49, 50, 124]) {
  await page.evaluate((x) => window.arenapipe.player.seek(x), m);
  const text = await page.locator('#cost').textContent();
  check(`headline cost at moment ${m}`, Number(text.replace(/\D/g, '')) === 36 * ((m % 50) + 1), text);
}

// Both ways of getting a random moment.
for (const how of ['cameras', 'moment']) {
  await page.locator(`button[data-how="${how}"]`).click();
  await page.waitForFunction(() => !document.querySelector('.trial button').disabled, null, { timeout: 60000 });
  await shot(how === 'cameras' ? '2-from-camera-files' : '3-from-a-moment-file');
  const { moment } = await view();
  const [passed, used] = await page.evaluate(() => [window.arenapipe.map.count(1), window.arenapipe.map.count(2)]);
  const expected = how === 'cameras' ? 36 * (moment % 50) : 0;
  check(`${how}: the grid shows every frame that was decoded`, passed === expected && used === 36, `${passed} passed, ${used} used, moment ${moment}`);
}
console.log((await page.locator('#results').innerText()).replace(/\n/g, ' | '));
check('the verdict compares the same moment', (await page.locator('#verdict').textContent()).startsWith('Same 36 pictures'));

// Playing.
await page.evaluate(() => window.arenapipe.player.seek(10));
await page.locator('#play').click();
await page.waitForTimeout(600);
const t0 = await page.evaluate(() => [performance.now(), window.arenapipe.player.now.moment]);
await page.waitForTimeout(2000);
const t1 = await page.evaluate(() => [performance.now(), window.arenapipe.player.now.moment]);
const fps = ((t1[1] - t0[1] + 150) % 150) / ((t1[0] - t0[0]) / 1000);
check('plays at 25 frames a second', Math.abs(fps - 25) < 2, fps.toFixed(1));
await shot('4-playing');
await page.locator('#play').click();
const frozen = await view();
await settle(frozen.camera, frozen.moment);
await page.evaluate(() => window.arenapipe.player.turn(3));
await settle(3, frozen.moment);
check('freezing lets you walk round straight away', !frozen.playing && (await shown()) === `3/${frozen.moment}`);

// Picking a spot on the grid.
await page.locator('#map').scrollIntoViewIfNeeded();
const grid = await page.locator('#map').boundingBox();
await page.mouse.click(grid.x + (grid.width * 100.5) / 150, grid.y + (grid.height * 20.5) / 36);
await settle(20, 100);
check('clicking the grid goes to that camera and moment', (await shown()) === '20/100');

// Checking the visitor's own files. The expected numbers come from the Python index.
const fixtures = join(import.meta.dirname, '..', 'test', 'fixtures');
await page.locator('#files').setInputFiles(['h264.mp4', 'hevc-open-gop.mp4', 'expected.json'].map((f) => join(fixtures, f)));
await page.waitForFunction(() => document.querySelectorAll('#report tbody tr').length === 2);
const report = await page.locator('#report').innerText();
check('two camera files are read in the browser', /6\.5\b/.test(report) && /12\.2\b/.test(report), report.split('\n')[0]);
check('a file that is no video says so', /expected\.json\. This isn't an MP4 or MOV file/.test(report));
await page.locator('#report').scrollIntoViewIfNeeded();
await shot('5-checked-files');

check('no errors along the way', trouble.length === 0, trouble.join(' / '));
await browser.close();
process.exit(failed ? 1 : 0);
