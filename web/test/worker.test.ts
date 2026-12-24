import { describe, expect, it } from 'vitest';
import worker, { parseRange } from '../../worker/index';

const bytes = new Uint8Array(100).map((_, i) => i);
const env = {
  ASSETS: {
    fetch: async (r: Request) =>
      new URL(r.url).pathname.includes('missing')
        ? new Response(null, { status: 404 })
        : new Response(r.method === 'HEAD' ? null : bytes, { headers: { ETag: '"x"', 'Content-Length': '100' } }),
  },
};
const ask = (path: string, init?: RequestInit) => worker.fetch(new Request(`https://example.com${path}`, init), env);
const footage = '/play/0655f428/cam/3-1.bin';

describe('the worker in front of the footage', () => {
  it('sends the first part of a file when asked', async () => {
    const res = await ask(footage, { headers: { Range: 'bytes=0-9' } });
    expect(res.status).toBe(206);
    expect(res.headers.get('Content-Range')).toBe('bytes 0-9/100');
    expect([...new Uint8Array(await res.arrayBuffer())]).toEqual([...bytes.slice(0, 10)]);
  });
  it('sends the whole file otherwise, cached for a year', async () => {
    const res = await ask(footage);
    expect(res.status).toBe(200);
    expect(res.headers.get('Cache-Control')).toContain('immutable');
    expect((await res.arrayBuffer()).byteLength).toBe(100);
  });
  it('answers odd ranges sensibly', async () => {
    expect((await ask(footage, { headers: { Range: 'bytes=100-120' } })).status).toBe(416);
    expect((await ask(footage, { headers: { Range: 'bytes=0-1,5-6' } })).status).toBe(200);
    const open = await ask(footage, { headers: { Range: 'bytes=90-' } });
    expect(open.headers.get('Content-Range')).toBe('bytes 90-99/100');
    expect(parseRange('bytes=5-900', 100)).toEqual([5, 99]);
    expect(parseRange('bytes=9-3', 100)).toBeNull();
  });
  it('leaves everything else alone', async () => {
    expect((await ask('/', { headers: { Range: 'bytes=0-9' } })).status).toBe(200);
    expect((await ask('/play/play.json')).headers.get('Cache-Control')).toBeNull();
  });
  it('never lets a browser keep a missing file', async () => {
    for (const path of ['/play/0655f428/cam/missing.bin', '/assets/missing.js']) {
      const res = await ask(path);
      expect(res.status).toBe(404);
      expect(res.headers.get('Cache-Control')).toBe('no-store');
    }
    expect((await ask('/assets/index-abc.js')).headers.get('Cache-Control')).toContain('immutable');
  });
});
