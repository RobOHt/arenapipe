import type { PlayPresetId } from '../../shared/types';
import {
  PLAY_PRESETS,
  TOTAL_SEGMENTS,
  encodeSplatSegmentWithTiming,
} from '../../shared/splat-codec';
import { DEFAULT_DATALOADER_REPORT } from '../../shared/sla-model';
import { ArenaSessionDO } from './arena-do';

export { ArenaSessionDO };

export interface Env {
  ARENA_SESSION: DurableObjectNamespace;
  ASSETS: Fetcher;
}

const CORS_HEADERS: Record<string, string> = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
  'Access-Control-Allow-Headers': 'Content-Type, If-None-Match',
  'Access-Control-Expose-Headers':
    'Server-Timing, ETag, Cache-Control, X-ArenaPipe-Bytes, X-ArenaPipe-Splats, X-ArenaPipe-Colo',
};

function withCors(res: Response): Response {
  const headers = new Headers(res.headers);
  for (const [k, v] of Object.entries(CORS_HEADERS)) {
    headers.set(k, v);
  }
  return new Response(res.body, {
    status: res.status,
    statusText: res.statusText,
    headers,
  });
}

function apiJson(data: unknown, status = 200, extraHeaders?: Record<string, string>): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      ...CORS_HEADERS,
      ...(extraHeaders ?? {}),
    },
  });
}

function getColo(request: Request): string {
  const cf = (request as unknown as { cf?: { colo?: string } }).cf;
  return cf?.colo || 'LOCAL';
}

function getSessionId(url: URL): string {
  const raw = url.searchParams.get('session') || 'default-arena';
  const cleaned = raw.replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 48);
  return cleaned || 'default-arena';
}

async function forwardToDO(
  request: Request,
  env: Env,
  doPath: string,
  colo: string,
): Promise<Response> {
  const url = new URL(request.url);
  const sessionId = getSessionId(url);
  const id = env.ARENA_SESSION.idFromName(sessionId);
  const stub = env.ARENA_SESSION.get(id);

  const targetUrl = new URL(`https://arena-do${doPath}`);
  // Preserve query parameters (such as ?venue=...)
  url.searchParams.forEach((value, key) => {
    targetUrl.searchParams.set(key, value);
  });

  const headers = new Headers();
  const ct = request.headers.get('Content-Type');
  if (ct) headers.set('Content-Type', ct);
  headers.set('X-Session-Id', sessionId);
  headers.set('X-Server-Colo', colo);

  const init: RequestInit = {
    method: request.method,
    headers,
  };
  if (request.method !== 'GET' && request.method !== 'HEAD') {
    init.body = await request.text();
  }

  const doRes = await stub.fetch(targetUrl.toString(), init);
  return withCors(doRes);
}

function handleSplatSegment(request: Request, segmentIdxStr: string, colo: string): Response {
  const segmentIndex = Number.parseInt(segmentIdxStr, 10);
  if (
    !Number.isFinite(segmentIndex) ||
    String(segmentIndex) !== segmentIdxStr ||
    segmentIndex < 0 ||
    segmentIndex >= TOTAL_SEGMENTS
  ) {
    return apiJson(
      { error: `Invalid segment index "${segmentIdxStr}" (expected 0..${TOTAL_SEGMENTS - 1})` },
      400,
    );
  }

  const url = new URL(request.url);
  const rawPlay = url.searchParams.get('play') || 'baseline-block';
  if (!Object.prototype.hasOwnProperty.call(PLAY_PRESETS, rawPlay)) {
    return apiJson({ error: `Invalid play preset "${rawPlay}"` }, 400);
  }
  const playId = rawPlay as PlayPresetId;

  const qualityParam = url.searchParams.get('quality') || 'full';
  const quality: 'full' | 'proxy' = qualityParam === 'proxy' ? 'proxy' : 'full';

  const degradedParam = url.searchParams.get('degraded') || '0';
  const baselineDegraded = degradedParam === '1' || degradedParam === 'true';

  const psnrParam = Number.parseFloat(url.searchParams.get('psnr') || '');
  const psnrDb = Number.isFinite(psnrParam)
    ? Math.max(15, Math.min(45, Math.round(psnrParam * 10) / 10))
    : baselineDegraded
      ? 32.1
      : 36.4;

  const etag = `"arnp-v1-${playId}-s${segmentIndex}-${quality}-${baselineDegraded ? 'deg' : 'ok'}-${Math.round(psnrDb * 10)}"`;
  const ifNoneMatch = request.headers.get('If-None-Match');
  if (ifNoneMatch) {
    const normalized = ifNoneMatch.replace(/^W\//, '').trim();
    if (normalized === etag || normalized === '*') {
      return new Response(null, {
        status: 304,
        headers: {
          ETag: etag,
          'Cache-Control': 'public, max-age=31536000, immutable',
          'X-ArenaPipe-Colo': colo,
          ...CORS_HEADERS,
        },
      });
    }
  }

  const encoded = encodeSplatSegmentWithTiming({
    playId,
    segmentIndex,
    quality,
    baselineDegraded,
    psnrDb,
  });

  return new Response(request.method === 'HEAD' ? null : encoded.buffer, {
    status: 200,
    headers: {
      'Content-Type': 'application/octet-stream',
      'Content-Length': String(encoded.byteLength),
      'Cache-Control': 'public, max-age=31536000, immutable',
      ETag: etag,
      'Server-Timing': `synth;dur=${encoded.synthMs.toFixed(2)}, encode;dur=${encoded.encodeMs.toFixed(2)}`,
      'X-ArenaPipe-Bytes': String(encoded.byteLength),
      'X-ArenaPipe-Splats': String(encoded.totalSplats),
      'X-ArenaPipe-Colo': colo,
      ...CORS_HEADERS,
    },
  });
}

export default {
  async fetch(request: Request, env: Env, _ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);
    const pathname = url.pathname;
    const colo = getColo(request);

    if (pathname.startsWith('/api/')) {
      if (request.method === 'OPTIONS') {
        return new Response(null, { status: 204, headers: CORS_HEADERS });
      }

      if (request.method === 'GET' && pathname === '/api/health') {
        return apiJson({
          ok: true,
          service: 'arenapipe',
          version: '1.0.0',
          colo,
          timestampMs: Date.now(),
          bindings: {
            durableObject: Boolean(env.ARENA_SESSION),
            assets: Boolean(env.ASSETS),
          },
        });
      }

      if (request.method === 'GET' && pathname === '/api/state') {
        return forwardToDO(request, env, '/state', colo);
      }

      if (request.method === 'POST' && pathname === '/api/venue') {
        return forwardToDO(request, env, '/venue', colo);
      }

      if (request.method === 'POST' && pathname === '/api/jobs') {
        return forwardToDO(request, env, '/jobs', colo);
      }

      if (request.method === 'POST' && pathname === '/api/jobs/tick') {
        return forwardToDO(request, env, '/jobs/tick', colo);
      }

      if (request.method === 'POST' && pathname === '/api/faults') {
        return forwardToDO(request, env, '/faults', colo);
      }

      const camMatch = /^\/api\/cameras\/([^/]+)$/.exec(pathname);
      if (request.method === 'POST' && camMatch) {
        return forwardToDO(request, env, `/cameras/${camMatch[1]}`, colo);
      }

      const segMatch = /^\/api\/segments\/([^/]+)\/splat$/.exec(pathname);
      if ((request.method === 'GET' || request.method === 'HEAD') && segMatch) {
        return handleSplatSegment(request, segMatch[1], colo);
      }

      if (request.method === 'GET' && pathname === '/api/benchmarks/dataloader') {
        return apiJson(DEFAULT_DATALOADER_REPORT, 200, {
          'Cache-Control': 'public, max-age=60',
          'X-ArenaPipe-Colo': colo,
        });
      }

      return apiJson({ error: `API endpoint not found: ${request.method} ${pathname}` }, 404);
    }

    // Fall through to static SPA assets binding for all non-API paths
    if (env.ASSETS) {
      return env.ASSETS.fetch(request);
    }

    return new Response('Static assets binding not configured', { status: 404 });
  },
};
