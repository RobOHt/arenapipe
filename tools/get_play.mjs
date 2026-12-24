/** Copies the play from the live site into web/public/play, so the page runs locally without the 9.6 GB dataset. */
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';

const site = process.argv[2] ?? 'https://arenapipe.robinzhongsh2.workers.dev';
const out = join(import.meta.dirname, '..', 'web', 'public', 'play');

async function save(path) {
  const res = await fetch(`${site}/play/${path}`);
  if (!res.ok) throw new Error(`${path} came back with ${res.status}`);
  const data = Buffer.from(await res.arrayBuffer());
  await mkdir(dirname(join(out, path)), { recursive: true });
  await writeFile(join(out, path), data);
  return data;
}

const play = JSON.parse(await save('play.json'));
const windows = play.moments / play.window;
const todo = [
  ...Array.from({ length: play.cameras * windows }, (_, i) => `cam/${Math.floor(i / windows)}-${i % windows}.bin`),
  ...Array.from({ length: play.moments }, (_, m) => `moment/${m}.bin`),
  ...(play.hd ? Array.from({ length: play.moments }, (_, m) => `hd/${m}.bin`) : []),
].map((f) => `${play.files}/${f}`);
const total = todo.length;
let bytes = 0;
await Promise.all(Array.from({ length: 8 }, async () => {
  for (let f = todo.pop(); f; f = todo.pop()) bytes += (await save(f)).length;
}));
console.log(`${total} files, ${(bytes / 1e6).toFixed(0)} MB in ${out}`);
