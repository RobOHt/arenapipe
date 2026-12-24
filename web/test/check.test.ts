import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { checkFile, type Bytes } from '../src/check';
import { findings, headline } from '../src/checker';
import { fileCost, formatBytes, momentCost } from '../src/cost';
import { packetSizes, unpack } from '../src/pack';
import expected from './fixtures/expected.json';

const here = join(import.meta.dirname, 'fixtures');

function file(name: string, data: Uint8Array): Bytes {
  return { name, size: data.byteLength, slice: (a, b) => ({ arrayBuffer: async () => data.slice(a, b).buffer as ArrayBuffer }) };
}

const load = (name: string) => file(name, new Uint8Array(readFileSync(join(here, `${name}.mp4`))));

describe('reading real files gives the same numbers as the Python index', () => {
  for (const [name, want] of Object.entries(expected)) {
    it(name, async () => {
      const got = await checkFile(load(name));
      expect(got.cost.frames).toBe(want.frames);
      expect(got.cost.keyframes).toBe(want.keyframes);
      expect(got.cost.decodedPerRead).toBeCloseTo(want.decodedPerRead, 9);
      expect(got.cost.worstRead).toBe(want.worstRead);
      expect(got.cost.bytes).toBe(want.bytes);
      expect(got.cost.bytesPerRead).toBeCloseTo(want.bytesPerRead, 6);
      expect([got.width, got.height]).toEqual([want.width, want.height]);
      expect(got.fps).toBeCloseTo(30, 0);
    });
  }
});

describe('files that can\'t be read say why', () => {
  it('not a video', async () => {
    await expect(checkFile(file('notes.txt', new TextEncoder().encode('hello '.repeat(500))))).rejects.toThrow(/MP4 or MOV/);
  });
  it('empty', async () => {
    await expect(checkFile(file('empty.mp4', new Uint8Array(0)))).rejects.toThrow(/MP4 or MOV/);
  });
  it('cut off before the frame table', async () => {
    const whole = new Uint8Array(readFileSync(join(here, 'h264-index-at-end.mp4')));
    await expect(checkFile(file('cut.mp4', whole.slice(0, whole.length / 2)))).rejects.toThrow(/MP4 or MOV/);
  });
});

describe('cost rules', () => {
  const frames = (n: number, gop: number) => Array.from({ length: n }, (_, i) => ({ pts: i, size: i % gop ? 100 : 1000, key: i % gop === 0 }));

  it('averages half a group plus a half', () => {
    expect(fileCost(frames(250, 250)).decodedPerRead).toBe(125.5);
    expect(fileCost(frames(700, 50)).decodedPerRead).toBe(25.5);
    expect(fileCost(frames(40, 1)).decodedPerRead).toBe(1);
  });
  it('leaves a short last group out of the spacing', () => {
    expect(fileCost(frames(55, 10)).spacing).toEqual({ min: 10, median: 10, max: 10 });
  });
  it('counts the bytes from the keyframe on', () => {
    expect(fileCost(frames(4, 4)).bytesPerRead).toBe((1000 + 1100 + 1200 + 1300) / 4);
  });
  it('prices one moment over all cameras', () => {
    expect(momentCost(42, 50, 36)).toBe(1548);
    expect(momentCost(50, 50, 36)).toBe(36);
    const all = Array.from({ length: 150 }, (_, m) => momentCost(m, 50, 36));
    expect(all.reduce((a, b) => a + b) / 150).toBe(918);
  });
  it('refuses a file with nothing to start from', () => {
    expect(() => fileCost([])).toThrow(/no frames/);
    expect(() => fileCost([{ pts: 0, size: 1, key: false }])).toThrow(/keyframe/);
  });
});

describe('words around the numbers', () => {
  it('formats sizes', () => {
    expect([0, 999, 1000, 663_000, 7_680_000, 99_960_000, 7_553_000_000].map(formatBytes))
      .toEqual(['0 B', '999 B', '1 KB', '663 KB', '7.68 MB', '100 MB', '7.55 GB']);
  });
  it('sums up files and points at the odd one out', async () => {
    const a = await checkFile(load('h264'));
    const b = await checkFile(load('h264-one-keyframe'));
    expect(headline([a])).toMatch(/^One random frame takes 6\.5 decoded frames .* 8 views takes about 52\.$/);
    expect(findings([a])).toEqual([]);
    expect(findings([a, b]).join(' ')).toMatch(/same number of frames.*aren't spaced the same.*single keyframe/);
    expect(headline([await checkFile(load('h264-every-frame-key'))])).toBe('One random frame takes one decoded frame.');
  });
});

describe('the packed footage', () => {
  const pack = (parts: number[][]) => {
    const head = new Uint8Array(2 + 4 * parts.length);
    const view = new DataView(head.buffer);
    view.setUint16(0, parts.length, true);
    parts.forEach((p, i) => view.setUint32(2 + 4 * i, p.length, true));
    return new Uint8Array([...head, ...parts.flat()]);
  };
  const bytes = pack([[1, 2, 3], [4], [5, 6]]);

  it('comes apart into its packets', () => {
    expect(packetSizes(bytes)).toEqual([3, 1, 2]);
    expect(unpack(bytes).map((p) => [[...p.data], p.key])).toEqual([[[1, 2, 3], true], [[4], false], [[5, 6], false]]);
  });
  it('can be read from only its first bytes', () => {
    expect(unpack(bytes.slice(0, bytes.length - 2), 2)).toHaveLength(2);
    expect(() => unpack(bytes.slice(0, bytes.length - 2))).toThrow(/cut short/);
    expect(() => packetSizes(bytes.slice(0, 5))).toThrow(/cut short/);
  });
});
