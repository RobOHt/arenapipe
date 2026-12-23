import type {
  ArenaSessionState,
  CloudBackendId,
  DataLoaderBenchmarkReport,
  DataLoaderMode,
  DecodedSplatSegment,
  FaultAction,
  PlayPresetId,
  VenueId,
} from '@shared/types';
import { decodeSplatSegment } from '@shared/splat-codec';

export interface SegmentFetchResult {
  segment: DecodedSplatSegment;
  transferBytes: number;
  fetchMs: number;
  decodeMs: number;
  serverTiming: string;
  cacheControl: string;
  colo: string;
  etag: string;
}

const SESSION_KEY = 'arenapipe_session_id_v1';

export function getSessionId(): string {
  const existing = window.localStorage.getItem(SESSION_KEY);
  if (existing && /^[a-zA-Z0-9_-]{6,48}$/.test(existing)) return existing;
  const generated = `arena_${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`;
  window.localStorage.setItem(SESSION_KEY, generated);
  return generated;
}

async function apiJson<T>(path: string, init?: RequestInit): Promise<{ data: T; rttMs: number }> {
  const t0 = performance.now();
  const res = await fetch(path, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  const rttMs = Math.round((performance.now() - t0) * 10) / 10;
  if (!res.ok) {
    const msg = await res.text().catch(() => res.statusText);
    throw new Error(`API ${res.status}: ${msg}`);
  }
  const data = (await res.json()) as T;
  return { data, rttMs };
}

export async function fetchSessionState(sessionId: string, venue?: VenueId) {
  const qs = new URLSearchParams({ session: sessionId });
  if (venue) qs.set('venue', venue);
  return apiJson<ArenaSessionState>(`/api/state?${qs.toString()}`);
}

export async function switchVenue(sessionId: string, venueId: VenueId) {
  return apiJson<ArenaSessionState>(`/api/venue?session=${encodeURIComponent(sessionId)}`, {
    method: 'POST',
    body: JSON.stringify({ venueId }),
  });
}

export async function startReplayJob(
  sessionId: string,
  payload: { playId: PlayPresetId; backendId: CloudBackendId; dataLoaderMode: DataLoaderMode },
) {
  return apiJson<ArenaSessionState>(`/api/jobs?session=${encodeURIComponent(sessionId)}`, {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export async function tickReplayJob(sessionId: string) {
  return apiJson<ArenaSessionState>(`/api/jobs/tick?session=${encodeURIComponent(sessionId)}`, {
    method: 'POST',
    body: JSON.stringify({}),
  });
}

export async function applyFaultAction(sessionId: string, action: FaultAction) {
  return apiJson<ArenaSessionState>(`/api/faults?session=${encodeURIComponent(sessionId)}`, {
    method: 'POST',
    body: JSON.stringify({ action }),
  });
}

export async function mutateCamera(
  sessionId: string,
  camId: string,
  action: 'toggle_offline' | 'inject_drift' | 'recalibrate' | 'quarantine',
) {
  return apiJson<ArenaSessionState>(
    `/api/cameras/${encodeURIComponent(camId)}?session=${encodeURIComponent(sessionId)}`,
    {
      method: 'POST',
      body: JSON.stringify({ action }),
    },
  );
}

export async function fetchDataLoaderBenchmarks() {
  return apiJson<DataLoaderBenchmarkReport>('/api/benchmarks/dataloader');
}

const segmentCache = new Map<string, SegmentFetchResult>();

export async function fetchBinarySplatSegment(opts: {
  playId: PlayPresetId;
  segmentIndex: number;
  quality: 'full' | 'proxy';
  degraded: boolean;
  psnrDb: number;
}): Promise<SegmentFetchResult> {
  const psnrRounded = Math.round(opts.psnrDb * 10) / 10;
  const key = `${opts.playId}:${opts.segmentIndex}:${opts.quality}:${opts.degraded ? 1 : 0}:${psnrRounded}`;
  const cached = segmentCache.get(key);
  if (cached) return cached;

  const qs = new URLSearchParams({
    play: opts.playId,
    quality: opts.quality,
    degraded: opts.degraded ? '1' : '0',
    psnr: String(psnrRounded),
  });
  const t0 = performance.now();
  const res = await fetch(`/api/segments/${opts.segmentIndex}/splat?${qs.toString()}`);
  if (!res.ok) {
    throw new Error(`Splat chunk ${opts.segmentIndex} failed: ${res.status}`);
  }
  const buf = await res.arrayBuffer();
  const fetchMs = Math.round((performance.now() - t0) * 10) / 10;

  const d0 = performance.now();
  const segment = decodeSplatSegment(buf);
  const decodeMs = Math.round((performance.now() - d0) * 10) / 10;

  const result: SegmentFetchResult = {
    segment,
    transferBytes: buf.byteLength,
    fetchMs,
    decodeMs,
    serverTiming: res.headers.get('server-timing') ?? 'n/a',
    cacheControl: res.headers.get('cache-control') ?? 'n/a',
    colo: res.headers.get('x-arenapipe-colo') ?? 'EDGE',
    etag: res.headers.get('etag') ?? '',
  };
  segmentCache.set(key, result);
  return result;
}
