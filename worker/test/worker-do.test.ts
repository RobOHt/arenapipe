import { describe, expect, it } from 'vitest';
import type { ArenaSessionState } from '../../shared/types';
import { decodeSplatSegment } from '../../shared/splat-codec';
import worker, { ArenaSessionDO, type Env } from '../src/index';

/** Lightweight in-memory SQLite kv_state mock matching Cloudflare SqlStorage surface */
function createMockDOState(): DurableObjectState {
  const kv = new Map<string, string>();
  const sql = {
    exec(query: string, ...bindings: unknown[]) {
      const q = query.trim().toUpperCase();
      if (q.startsWith('CREATE TABLE')) {
        return { toArray: () => [] };
      }
      if (q.startsWith('SELECT')) {
        const key = String(bindings[0]);
        const val = kv.get(key);
        return { toArray: () => (val !== undefined ? [{ v: val }] : []) };
      }
      if (q.startsWith('INSERT')) {
        const key = String(bindings[0]);
        const val = String(bindings[1]);
        kv.set(key, val);
        return { toArray: () => [] };
      }
      return { toArray: () => [] };
    },
  };

  return {
    blockConcurrencyWhile: async <T>(cb: () => Promise<T>) => cb(),
    storage: { sql },
  } as unknown as DurableObjectState;
}

function createMockEnv(): Env {
  const instances = new Map<string, ArenaSessionDO>();
  const ARENA_SESSION = {
    idFromName(name: string) {
      return name as unknown as DurableObjectId;
    },
    get(id: DurableObjectId) {
      const key = String(id);
      let inst = instances.get(key);
      if (!inst) {
        inst = new ArenaSessionDO(createMockDOState(), {});
        instances.set(key, inst);
      }
      return {
        fetch: (input: RequestInfo | URL, init?: RequestInit) =>
          inst!.fetch(new Request(input, init)),
      };
    },
  } as unknown as DurableObjectNamespace;

  const ASSETS = {
    fetch: async (req: Request) =>
      new Response(`SPA:${new URL(req.url).pathname}`, { status: 200 }),
  } as unknown as Fetcher;

  return { ARENA_SESSION, ASSETS };
}

describe('Worker & ArenaSessionDO integration', () => {
  const execCtx = {} as ExecutionContext;

  it('serves /api/health, initial completed /api/state, CORS, and static asset fallback', async () => {
    const env = createMockEnv();

    const healthRes = await worker.fetch(new Request('https://arenapipe.dev/api/health'), env, execCtx);
    expect(healthRes.status).toBe(200);
    expect(healthRes.headers.get('Access-Control-Allow-Origin')).toBe('*');
    const health = (await healthRes.json()) as { ok: boolean; colo: string };
    expect(health.ok).toBe(true);
    expect(health.colo).toBe('LOCAL');

    const stateRes = await worker.fetch(
      new Request('https://arenapipe.dev/api/state?session=test1'),
      env,
      execCtx,
    );
    expect(stateRes.status).toBe(200);
    const state = (await stateRes.json()) as ArenaSessionState;
    expect(state.cameras.length).toBe(40);
    expect(state.activeJob.status).toBe('completed');
    expect(state.activeJob.segments.every((s) => s.state === 'published')).toBe(true);

    // Static asset fallback
    const spaRes = await worker.fetch(new Request('https://arenapipe.dev/dashboard'), env, execCtx);
    expect(spaRes.status).toBe(200);
    expect(await spaRes.text()).toBe('SPA:/dashboard');
  });

  it('serves binary ARNP splat segments with ETag/304, Server-Timing, and immutable cache headers', async () => {
    const env = createMockEnv();
    const url =
      'https://arenapipe.dev/api/segments/5/splat?play=baseline-block&quality=full&degraded=0&psnr=36.4';

    const res = await worker.fetch(new Request(url), env, execCtx);
    expect(res.status).toBe(200);
    expect(res.headers.get('Content-Type')).toBe('application/octet-stream');
    expect(res.headers.get('Cache-Control')).toContain('immutable');
    expect(res.headers.get('Server-Timing')).toMatch(/synth;dur=.*encode;dur=/);
    expect(res.headers.get('X-ArenaPipe-Bytes')).toBe('166832');
    expect(res.headers.get('X-ArenaPipe-Splats')).toBe('10800');
    const etag = res.headers.get('ETag')!;
    expect(etag).toBeTruthy();

    const buf = await res.arrayBuffer();
    const decoded = decodeSplatSegment(buf);
    expect(decoded.segmentIndex).toBe(5);
    expect(decoded.frames[15].frameIndex).toBe(165);

    // Conditional request with matching ETag -> 304 Not Modified
    const cachedRes = await worker.fetch(
      new Request(url, { headers: { 'If-None-Match': etag } }),
      env,
      execCtx,
    );
    expect(cachedRes.status).toBe(304);
  });

  it('runs live job ticking with spot preemption segment-only failover and camera/fault mutations', async () => {
    const env = createMockEnv();
    const sid = 'tick_test';

    // Arm spot preemption fault
    await worker.fetch(
      new Request(`https://arenapipe.dev/api/faults?session=${sid}`, {
        method: 'POST',
        body: JSON.stringify({ action: 'preempt_spot_gpu' }),
      }),
      env,
      execCtx,
    );

    // Start fresh live job
    const startRes = await worker.fetch(
      new Request(`https://arenapipe.dev/api/jobs?session=${sid}`, {
        method: 'POST',
        body: JSON.stringify({
          playId: 'fast-break-oop',
          backendId: 'hybrid-edge-spot',
          dataLoaderMode: 'sharded-nvdec',
        }),
      }),
      env,
      execCtx,
    );
    let state = (await startRes.json()) as ArenaSessionState;
    expect(state.activeJob.status).toBe('running');
    expect(state.activeJob.segments[0].state).toBe('ingesting');

    // Tick until completion; observe segment 4 preempting and failing over to standby!
    let sawPreempted = false;
    let sawRetrying = false;
    for (let t = 0; t < 20; t++) {
      const tickRes = await worker.fetch(
        new Request(`https://arenapipe.dev/api/jobs/tick?session=${sid}`, {
          method: 'POST',
          body: '{}',
        }),
        env,
        execCtx,
      );
      state = (await tickRes.json()) as ArenaSessionState;
      if (state.activeJob.segments[4].state === 'preempted') sawPreempted = true;
      if (state.activeJob.segments[4].state === 'retrying') sawRetrying = true;
      if (state.activeJob.status !== 'running') break;
    }

    expect(sawPreempted).toBe(true);
    expect(sawRetrying).toBe(true);
    expect(state.activeJob.segments.every((s) => s.state === 'published')).toBe(true);
    expect(state.activeJob.segments[4].assignedPool).toBe('gcp-standby-a3');
    expect(state.activeJob.segments[4].retryCount).toBe(1);

    // Camera drift injection -> auto-quarantine -> recalibrate
    const driftRes = await worker.fetch(
      new Request(`https://arenapipe.dev/api/cameras/CAM-01?session=${sid}`, {
        method: 'POST',
        body: JSON.stringify({ action: 'inject_drift' }),
      }),
      env,
      execCtx,
    );
    state = (await driftRes.json()) as ArenaSessionState;
    expect(state.cameras[0].status).toBe('quarantined');

    const recalRes = await worker.fetch(
      new Request(`https://arenapipe.dev/api/cameras/CAM-01?session=${sid}`, {
        method: 'POST',
        body: JSON.stringify({ action: 'recalibrate' }),
      }),
      env,
      execCtx,
    );
    state = (await recalRes.json()) as ArenaSessionState;
    expect(state.cameras[0].status).toBe('healthy');
  });

  it('resets segments 0..7 on spot preemption when segmentOnlyRetry=false and caps events at 40', async () => {
    const env = createMockEnv();
    const sid = 'full_restart_test';

    // Switch to monolithic full-clip restart mode
    await worker.fetch(
      new Request(`https://arenapipe.dev/api/faults?session=${sid}`, {
        method: 'POST',
        body: JSON.stringify({ action: 'toggle_retry_strategy' }),
      }),
      env,
      execCtx,
    );
    // Inject preemption on completed job -> segment 4 becomes preempted
    const preemptRes = await worker.fetch(
      new Request(`https://arenapipe.dev/api/faults?session=${sid}`, {
        method: 'POST',
        body: JSON.stringify({ action: 'preempt_spot_gpu' }),
      }),
      env,
      execCtx,
    );
    let state = (await preemptRes.json()) as ArenaSessionState;
    expect(state.faults.segmentOnlyRetry).toBe(false);
    expect(state.activeJob.segments[4].state).toBe('preempted');

    // Next tick triggers full-clip reset of all 8 segments (0..1 ingesting, 2..7 queued)
    const tickRes = await worker.fetch(
      new Request(`https://arenapipe.dev/api/jobs/tick?session=${sid}`, {
        method: 'POST',
        body: '{}',
      }),
      env,
      execCtx,
    );
    state = (await tickRes.json()) as ArenaSessionState;
    expect(state.activeJob.segments[0].state).toBe('ingesting');
    expect(state.activeJob.segments[2].state).toBe('queued');
    expect(state.activeJob.segments[7].state).toBe('queued');
    expect(state.activeJob.segments[4].retryCount).toBe(1);

    // Event log capping check (> 45 actions should stay capped at 40)
    for (let i = 0; i < 45; i++) {
      const r = await worker.fetch(
        new Request(`https://arenapipe.dev/api/faults?session=${sid}`, {
          method: 'POST',
          body: JSON.stringify({ action: 'throttle_uplink' }),
        }),
        env,
        execCtx,
      );
      state = (await r.json()) as ArenaSessionState;
    }
    expect(state.events.length).toBe(40);
  });
});
