/**
 * Serves the page, and does two things Cloudflare's static files don't.
 *
 * It answers requests for part of a file, because the page counts the bytes it needs. And it
 * lets browsers keep files for a year only when there was a file. A rule in `_headers` also
 * marks "not found" replies that way, so anyone who loaded the page in the middle of a deploy
 * kept the missing stylesheet.
 */
export interface Env {
  ASSETS: { fetch(request: Request): Promise<Response> };
}

/** First and last byte of a plain `bytes=a-b` request, or null for anything else. */
export function parseRange(header: string | null, size: number): [number, number] | 'outside' | null {
  const match = /^bytes=(\d+)-(\d*)$/.exec(header ?? '');
  if (!match) return null;
  const first = Number(match[1]);
  const last = match[2] ? Math.min(Number(match[2]), size - 1) : size - 1;
  if (match[2] && Number(match[2]) < first) return null;
  return first >= size ? 'outside' : [first, last];
}

/** Names under these folders come from what's inside the files, so a name never changes its contents. */
const LASTING = /^\/(play\/[0-9a-f]{8}|assets)\//;

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    if (!LASTING.test(url.pathname) || (request.method !== 'GET' && request.method !== 'HEAD')) return env.ASSETS.fetch(request);

    const file = await env.ASSETS.fetch(new Request(url, { method: request.method, headers: { 'If-None-Match': request.headers.get('If-None-Match') ?? '' } }));
    const headers = new Headers(file.headers);
    if (file.status !== 200 && file.status !== 304) {
      headers.set('Cache-Control', 'no-store');
      return new Response(file.body, { status: file.status, headers });
    }
    headers.set('Cache-Control', 'public, max-age=31536000, immutable');
    headers.set('Accept-Ranges', 'bytes');
    const asked = request.headers.get('Range');
    if (file.status === 304) return new Response(null, { status: 304, headers });
    if (!asked || request.method === 'HEAD') return new Response(file.body, { status: 200, headers });

    const body = await file.arrayBuffer();
    const range = parseRange(asked, body.byteLength);
    if (range === null) return new Response(body, { status: 200, headers });
    if (range === 'outside') {
      headers.set('Content-Range', `bytes */${body.byteLength}`);
      headers.delete('Content-Length');
      return new Response(null, { status: 416, headers });
    }
    const [first, last] = range;
    headers.set('Content-Range', `bytes ${first}-${last}/${body.byteLength}`);
    headers.set('Content-Length', String(last - first + 1));
    return new Response(body.slice(first, last + 1), { status: 206, headers });
  },
};
