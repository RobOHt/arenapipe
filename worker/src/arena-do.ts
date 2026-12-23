import type {
  ArenaSessionState,
  CameraNode,
  CloudBackendId,
  DataLoaderMode,
  FaultAction,
  FaultFlags,
  PipelineEvent,
  PlayPresetId,
  ReplayJob,
  ReplaySegment,
  VenueId,
} from '../../shared/types';
import { PLAY_PRESETS } from '../../shared/splat-codec';
import {
  SLA_BUDGET_MS,
  VENUE_CONFIG,
  buildReplayJob,
  computeSessionStats,
  createInitialCameras,
  evaluateSensorHealth,
} from '../../shared/sla-model';

export type CameraMutationAction =
  | 'toggle_offline'
  | 'inject_drift'
  | 'recalibrate'
  | 'quarantine';

const MAX_EVENTS = 40;
const VALID_VENUES = new Set<VenueId>(['qsla-toronto', 'summer-league-vegas']);
const VALID_BACKENDS = new Set<CloudBackendId>([
  'hybrid-edge-spot',
  'aws-p5-ondemand',
  'gcp-a3-spot',
  'neocloud-h100-r2',
]);
const VALID_LOADERS = new Set<DataLoaderMode>([
  'sharded-nvdec',
  'sharded-cpu',
  'naive-random-mp4',
]);

function isVenueId(v: unknown): v is VenueId {
  return typeof v === 'string' && VALID_VENUES.has(v as VenueId);
}

function isPlayPresetId(v: unknown): v is PlayPresetId {
  return typeof v === 'string' && Object.prototype.hasOwnProperty.call(PLAY_PRESETS, v);
}

function isCloudBackendId(v: unknown): v is CloudBackendId {
  return typeof v === 'string' && VALID_BACKENDS.has(v as CloudBackendId);
}

function isDataLoaderMode(v: unknown): v is DataLoaderMode {
  return typeof v === 'string' && VALID_LOADERS.has(v as DataLoaderMode);
}

function defaultFaults(): FaultFlags {
  return {
    baselineCamsDropped: false,
    ptpDriftInjected: false,
    spotPreempted: false,
    uplinkThrottled: false,
    dataLoaderStalled: false,
    segmentOnlyRetry: true,
  };
}

function makeEvent(
  tsMs: number,
  level: PipelineEvent['level'],
  source: string,
  message: string,
  seq: number,
): PipelineEvent {
  return {
    id: `evt_${tsMs.toString(36)}_${seq}`,
    tsMs,
    level,
    source,
    message,
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
}

export class ArenaSessionDO implements DurableObject {
  private eventSeq = 0;

  constructor(
    private readonly ctx: DurableObjectState,
    _env: unknown,
  ) {
    this.ctx.blockConcurrencyWhile(async () => {
      this.ctx.storage.sql.exec(
        'CREATE TABLE IF NOT EXISTS kv_state (k TEXT PRIMARY KEY, v TEXT NOT NULL)',
      );
    });
  }

  private nextSeq(): number {
    this.eventSeq += 1;
    return this.eventSeq;
  }

  private loadState(): ArenaSessionState | null {
    const rows = this.ctx.storage.sql
      .exec<{ v: string }>('SELECT v FROM kv_state WHERE k = ?', 'session')
      .toArray();
    if (rows.length === 0) return null;
    try {
      return JSON.parse(rows[0].v) as ArenaSessionState;
    } catch {
      return null;
    }
  }

  private saveState(state: ArenaSessionState): void {
    this.ctx.storage.sql.exec(
      'INSERT OR REPLACE INTO kv_state (k, v) VALUES (?, ?)',
      'session',
      JSON.stringify(state),
    );
  }

  private appendEvent(
    state: ArenaSessionState,
    level: PipelineEvent['level'],
    source: string,
    message: string,
    tsMs: number = Date.now(),
  ): void {
    state.events.push(makeEvent(tsMs, level, source, message, this.nextSeq()));
    if (state.events.length > MAX_EVENTS) {
      state.events = state.events.slice(-MAX_EVENTS);
    }
  }

  private createDefaultSession(
    sessionId: string,
    venueId: VenueId,
    serverColo: string,
  ): ArenaSessionState {
    const nowMs = Date.now();
    const venue = VENUE_CONFIG[venueId];
    const cameras = evaluateSensorHealth(createInitialCameras(venueId));
    const faults = defaultFaults();

    // All 8 segments initially published/completed so the 3D replay works IMMEDIATELY on first load!
    const activeJob = buildReplayJob({
      venueId,
      playId: 'baseline-block',
      backendId: 'hybrid-edge-spot',
      dataLoaderMode: 'sharded-nvdec',
      cameras,
      faults,
      nowMs,
      initialState: 'completed',
    });

    const stats = computeSessionStats(cameras, activeJob);

    const state: ArenaSessionState = {
      sessionId,
      venueId,
      venueName: venue.name,
      serverColo,
      updatedAtMs: nowMs,
      cameras,
      faults,
      activeJob,
      events: [],
      stats,
    };

    this.appendEvent(
      state,
      'info',
      'edge-ingest',
      `Connected to ${venue.name}: 36 cameras + 4 LiDARs locked to PTP grandmaster (${stats.aggregateIngestGbps.toFixed(2)} Gbps).`,
      nowMs - 4000,
    );
    this.appendEvent(
      state,
      'info',
      'camera-check',
      `Preflight passed — mean reproj ${stats.meanReprojPx.toFixed(2)}px, max PTP ${stats.maxPtpOffsetUs}µs, 100% baseline coverage.`,
      nowMs - 2000,
    );
    this.appendEvent(
      state,
      'recovery',
      'r2-publisher',
      `Published ${activeJob.playTitle} (8 immutable ARNP v1 chunks) in ${(activeJob.estimatedTotalMs / 1000).toFixed(1)}s — SLA target ${(SLA_BUDGET_MS / 1000).toFixed(1)}s.`,
      nowMs,
    );

    this.saveState(state);
    return state;
  }

  private ensureState(sessionId: string, venueHint: VenueId | null, colo: string): ArenaSessionState {
    let state = this.loadState();
    if (!state) {
      return this.createDefaultSession(sessionId, venueHint ?? 'qsla-toronto', colo);
    }
    if (venueHint && venueHint !== state.venueId) {
      state = this.switchVenueInternal(state, venueHint, colo);
      return state;
    }
    if (state.serverColo !== colo) {
      state.serverColo = colo;
      this.saveState(state);
    }
    return state;
  }

  private syncJobWithState(
    state: ArenaSessionState,
    preserveSegmentStates: boolean,
    nowMs: number,
  ): void {
    const prev = state.activeJob;
    const allWerePublished = prev.segments.every((s) => s.state === 'published');
    const rebuilt = buildReplayJob({
      venueId: state.venueId,
      playId: prev.playId,
      backendId: prev.backendId,
      dataLoaderMode: state.faults.dataLoaderStalled ? 'naive-random-mp4' : prev.dataLoaderMode,
      cameras: state.cameras,
      faults: state.faults,
      nowMs,
      initialState: allWerePublished ? 'completed' : 'running',
    });

    // Keep original jobId/createdAtMs and optionally preserve live segment progression
    rebuilt.jobId = prev.jobId;
    rebuilt.createdAtMs = prev.createdAtMs;
    if (!state.faults.dataLoaderStalled) {
      rebuilt.dataLoaderMode = prev.dataLoaderMode;
    }

    if (preserveSegmentStates) {
      rebuilt.segments = rebuilt.segments.map((freshSeg, i) => {
        const oldSeg = prev.segments[i];
        if (!oldSeg) return freshSeg;
        let nextState = oldSeg.state;
        let nextError = oldSeg.lastError;
        if (state.faults.spotPreempted && i === 4 && oldSeg.retryCount === 0 && oldSeg.state === 'published') {
          nextState = 'preempted';
          nextError = freshSeg.lastError;
        } else if (!state.faults.spotPreempted && oldSeg.state === 'preempted') {
          nextState = 'published';
          nextError = undefined;
        }
        return {
          ...freshSeg,
          state: nextState,
          assignedPool: oldSeg.retryCount > 0 ? oldSeg.assignedPool : freshSeg.assignedPool,
          retryCount: oldSeg.retryCount,
          lastError: nextError,
        };
      });
    }

    const allPublished = rebuilt.segments.every((s) => s.state === 'published');
    rebuilt.status = !allPublished
      ? 'running'
      : rebuilt.estimatedTotalMs > rebuilt.slaBudgetMs || state.faults.baselineCamsDropped
        ? 'degraded'
        : 'completed';
    rebuilt.elapsedMs = allPublished
      ? rebuilt.estimatedTotalMs
      : Math.min(prev.elapsedMs, rebuilt.estimatedTotalMs);

    state.activeJob = rebuilt;
    state.stats = computeSessionStats(state.cameras, state.activeJob);
    state.updatedAtMs = nowMs;
  }

  private switchVenueInternal(
    state: ArenaSessionState,
    venueId: VenueId,
    colo: string,
  ): ArenaSessionState {
    const nowMs = Date.now();
    const venue = VENUE_CONFIG[venueId];
    const cameras = evaluateSensorHealth(createInitialCameras(venueId));
    const faults = defaultFaults();
    faults.segmentOnlyRetry = state.faults.segmentOnlyRetry;

    const activeJob = buildReplayJob({
      venueId,
      playId: state.activeJob.playId,
      backendId: state.activeJob.backendId,
      dataLoaderMode: state.activeJob.dataLoaderMode,
      cameras,
      faults,
      nowMs,
      initialState: 'completed',
    });

    const nextState: ArenaSessionState = {
      ...state,
      venueId,
      venueName: venue.name,
      serverColo: colo,
      updatedAtMs: nowMs,
      cameras,
      faults,
      activeJob,
      stats: computeSessionStats(cameras, activeJob),
    };

    this.appendEvent(
      nextState,
      'info',
      'venue-control',
      `Switched active venue to ${venue.name} (${venue.uplinkGbps.toFixed(1)} Gbps fiber, 36 cams + 4 LiDARs calibrated).`,
      nowMs,
    );
    this.saveState(nextState);
    return nextState;
  }

  private handleStartJob(
    state: ArenaSessionState,
    body: Record<string, unknown>,
  ): ArenaSessionState {
    const nowMs = Date.now();
    const playId: PlayPresetId = isPlayPresetId(body.playId)
      ? body.playId
      : state.activeJob.playId;
    const backendId: CloudBackendId = isCloudBackendId(body.backendId)
      ? body.backendId
      : state.activeJob.backendId;
    const dataLoaderMode: DataLoaderMode = isDataLoaderMode(body.dataLoaderMode)
      ? body.dataLoaderMode
      : state.activeJob.dataLoaderMode;

    const job = buildReplayJob({
      venueId: state.venueId,
      playId,
      backendId,
      dataLoaderMode,
      cameras: state.cameras,
      faults: state.faults,
      nowMs,
      initialState: 'running',
    });

    // When starting a fresh live job with spotPreempted armed, let segment 4 start queued
    // so /jobs/tick hits preemption dynamically when segment 4 enters reconstructing!
    if (state.faults.spotPreempted) {
      job.segments[4].state = 'queued';
      job.segments[4].retryCount = 0;
      job.segments[4].lastError = undefined;
    }

    job.status = 'running';
    job.elapsedMs = Math.round(job.waterfall[0].durationMs * 0.25);

    state.activeJob = job;
    state.stats = computeSessionStats(state.cameras, job);
    state.updatedAtMs = nowMs;

    this.appendEvent(
      state,
      'info',
      'scheduler',
      `Dispatched live 8-segment replay job "${job.playTitle}" on ${backendId} (${job.dataLoaderMode}, est ${(job.estimatedTotalMs / 1000).toFixed(1)}s).`,
      nowMs,
    );

    this.saveState(state);
    return state;
  }

  private handleTickJob(state: ArenaSessionState): ArenaSessionState {
    const nowMs = Date.now();
    const job = state.activeJob;
    const allPublished = job.segments.every((s) => s.state === 'published');

    if (allPublished && job.status !== 'running') {
      return state;
    }

    const standbyPool =
      job.backendId === 'gcp-a3-spot' ? 'arena-edge-standby' : 'gcp-standby-a3';

    // Check if segment 4 is currently preempted and awaiting failover decision
    let justStartedRetry = false;
    const seg4 = job.segments[4];
    if (seg4 && seg4.state === 'preempted') {
      if (state.faults.segmentOnlyRetry) {
        // Resilient segment-only failover: recover ONLY segment 4 on standby GPU!
        seg4.state = 'retrying';
        seg4.retryCount += 1;
        seg4.assignedPool = standbyPool;
        seg4.reconMs += 2850;
        seg4.totalMs += 2850;
        seg4.lastError = undefined;
        justStartedRetry = true;

        this.appendEvent(
          state,
          'recovery',
          'spot-failover',
          `Segment-only failover active: migrated Seg 4 (frames 120–149) to ${standbyPool}. Preserved 7 segments & saved ${(job.fullRestartPenaltyMs / 1000).toFixed(1)}s vs full-clip restart!`,
          nowMs,
        );
      } else {
        // Monolithic full-clip restart: discard all 8 segments and restart from scratch!
        for (let i = 0; i < job.segments.length; i++) {
          const seg = job.segments[i];
          seg.state = i < 2 ? 'ingesting' : 'queued';
          seg.assignedPool = standbyPool;
          seg.lastError = undefined;
          if (i === 4) {
            seg.retryCount += 1;
          }
        }
        this.appendEvent(
          state,
          'warn',
          'spot-failover',
          `Monolithic full-clip restart triggered on ${standbyPool}: discarded 7 completed segments (+${(job.fullRestartPenaltyMs / 1000).toFixed(1)}s SLA penalty)!`,
          nowMs,
        );
        job.elapsedMs = Math.min(job.estimatedTotalMs, job.elapsedMs + 2200);
        job.updatedAtMs = nowMs;
        state.stats = computeSessionStats(state.cameras, job);
        state.updatedAtMs = nowMs;
        this.saveState(state);
        return state;
      }
    }

    // Advance active in-flight segments deterministically through pipeline stages
    const maxConcurrent = job.backendId === 'aws-p5-ondemand' ? 8 : 4;
    let activeCount = 0;

    for (const seg of job.segments) {
      if (justStartedRetry && seg.index === 4) {
        activeCount += 1;
        continue;
      }

      if (seg.state === 'retrying') {
        seg.state = 'published';
        seg.lastError = undefined;
        this.appendEvent(
          state,
          'recovery',
          'r2-publisher',
          `Recovered Seg ${seg.index} on ${seg.assignedPool} and published ARNP v1 chunk to R2 (${Math.round(seg.chunkBytes / 1024)} KB).`,
          nowMs,
        );
        continue;
      }

      if (seg.state === 'reconstructing') {
        if (state.faults.spotPreempted && seg.index === 4 && seg.retryCount === 0) {
          seg.state = 'preempted';
          seg.lastError =
            'Spot GPU interruption notice on segment 4 (frames 120–149); checkpoint persisted';
          this.appendEvent(
            state,
            'error',
            'spot-monitor',
            `Spot GPU preempted on Seg 4 (${seg.assignedPool}) during 4DGS pass! Checkpoint preserved at frame ${seg.startFrame}.`,
            nowMs,
          );
          activeCount += 1;
        } else {
          seg.state = 'published';
        }
      } else if (seg.state === 'decoding') {
        seg.state = 'reconstructing';
        activeCount += 1;
      } else if (seg.state === 'ingesting') {
        seg.state = 'decoding';
        activeCount += 1;
      }
    }

    // Promote queued segments into ingesting up to concurrency budget
    for (const seg of job.segments) {
      if (seg.state === 'queued' && activeCount < maxConcurrent) {
        seg.state = 'ingesting';
        activeCount += 1;
      }
    }

    // Compute realistic progress elapsed time
    const stageWeights: Record<ReplaySegment['state'], number> = {
      queued: 0,
      ingesting: 0.25,
      decoding: 0.5,
      reconstructing: 0.78,
      preempted: 0.65,
      retrying: 0.85,
      published: 1.0,
    };
    const progress =
      job.segments.reduce((acc, s) => acc + stageWeights[s.state], 0) / job.segments.length;

    const finishedNow = job.segments.every((s) => s.state === 'published');
    if (finishedNow) {
      job.elapsedMs = job.estimatedTotalMs;
      job.status =
        job.estimatedTotalMs > job.slaBudgetMs || state.faults.baselineCamsDropped
          ? 'degraded'
          : 'completed';
      this.appendEvent(
        state,
        job.status === 'completed' ? 'recovery' : 'warn',
        'sla-guard',
        job.status === 'completed'
          ? `Replay job completed in ${(job.estimatedTotalMs / 1000).toFixed(1)}s — PASSED ${(job.slaBudgetMs / 1000).toFixed(0)}s broadcast SLA!`
          : `Replay job finished in ${(job.estimatedTotalMs / 1000).toFixed(1)}s (DEGRADED — ${job.estimatedTotalMs > job.slaBudgetMs ? 'SLA exceeded' : 'reduced baseline coverage'}).`,
        nowMs,
      );
    } else {
      job.elapsedMs = Math.max(
        job.elapsedMs + 1150,
        Math.round(job.estimatedTotalMs * progress),
      );
      job.elapsedMs = Math.min(job.elapsedMs, Math.max(1000, job.estimatedTotalMs - 300));
      job.status = 'running';
    }

    job.updatedAtMs = nowMs;
    state.stats = computeSessionStats(state.cameras, job);
    state.updatedAtMs = nowMs;
    this.saveState(state);
    return state;
  }

  private handleFaultAction(state: ArenaSessionState, action: FaultAction): ArenaSessionState {
    const nowMs = Date.now();
    const freshDefaults = createInitialCameras(state.venueId);

    switch (action) {
      case 'drop_baseline_cams': {
        const nextVal = !state.faults.baselineCamsDropped;
        state.faults.baselineCamsDropped = nextVal;
        const dropIds = new Set(['CAM-02', 'CAM-03', 'CAM-04', 'CAM-05', 'CAM-06']);
        state.cameras = state.cameras.map((cam, i) => {
          if (!dropIds.has(cam.id)) return cam;
          if (nextVal) {
            return {
              ...cam,
              status: 'offline',
              droppedFrames: cam.droppedFrames + 240,
              quarantineReason: 'Baseline north trunk switch loss (PoE/fiber cut)',
            };
          }
          return {
            ...freshDefaults[i],
            status: 'healthy',
            quarantineReason: undefined,
          };
        });
        state.cameras = evaluateSensorHealth(state.cameras);
        this.syncJobWithState(state, true, nowMs);
        this.appendEvent(
          state,
          nextVal ? 'error' : 'recovery',
          'camera-mesh',
          nextVal
            ? `Dropped 5 baseline-north cameras (CAM-02..CAM-06). Baseline coverage fell to ${state.stats.baselineCoveragePct}% — estimated PSNR dropped to ${state.stats.estimatedPsnrDb} dB.`
            : `Restored baseline-north camera trunk. Baseline coverage back to ${state.stats.baselineCoveragePct}% (${state.stats.estimatedPsnrDb} dB PSNR).`,
          nowMs,
        );
        break;
      }

      case 'inject_ptp_drift': {
        const nextVal = !state.faults.ptpDriftInjected;
        state.faults.ptpDriftInjected = nextVal;
        const driftMap: Record<string, { ptp: number; reproj: number }> = {
          'CAM-07': { ptp: 685, reproj: 1.95 },
          'CAM-16': { ptp: 820, reproj: 0.72 },
          'CAM-24': { ptp: 540, reproj: 2.15 },
        };
        state.cameras = state.cameras.map((cam, i) => {
          const injected = driftMap[cam.id];
          if (!injected || cam.status === 'offline') return cam;
          if (nextVal) {
            return {
              ...cam,
              ptpOffsetUs: injected.ptp,
              reprojErrorPx: injected.reproj,
            };
          }
          return {
            ...freshDefaults[i],
            status: 'healthy',
            quarantineReason: undefined,
          };
        });
        state.cameras = evaluateSensorHealth(state.cameras);
        this.syncJobWithState(state, true, nowMs);
        this.appendEvent(
          state,
          nextVal ? 'warn' : 'recovery',
          'ptp-watchdog',
          nextVal
            ? 'Injected PTP grandmaster drift (>540µs) on CAM-07, CAM-16, CAM-24 -> Camera-Check auto-quarantined all 3 sensors to protect 4DGS triangulation.'
            : 'Re-locked PTP grandmaster sync on CAM-07, CAM-16, CAM-24 (<30µs) and returned sensors to active pool.',
          nowMs,
        );
        break;
      }

      case 'preempt_spot_gpu': {
        const nextVal = !state.faults.spotPreempted;
        state.faults.spotPreempted = nextVal;
        if (nextVal) {
          // Force segment 4 into preempted state so operator sees live recovery on next tick
          state.activeJob.segments[4].retryCount = 0;
          state.activeJob.segments[4].state = 'preempted';
          state.activeJob.segments[4].lastError =
            'Spot GPU interruption notice on segment 4 (frames 120–149); checkpoint persisted';
          state.activeJob.status = 'running';
        } else {
          state.activeJob.segments[4].state = 'published';
          state.activeJob.segments[4].lastError = undefined;
        }
        this.syncJobWithState(state, true, nowMs);
        this.appendEvent(
          state,
          nextVal ? 'error' : 'recovery',
          'spot-orchestrator',
          nextVal
            ? `EC2/GCP Spot preemption injected on Seg 4! ${
                state.faults.segmentOnlyRetry
                  ? `Segment-only failover ready (+2.9s; saves ${(state.activeJob.fullRestartPenaltyMs / 1000).toFixed(1)}s vs full restart).`
                  : `Monolithic restart mode active (+${(state.activeJob.fullRestartPenaltyMs / 1000).toFixed(1)}s SLA penalty!).`
              }`
            : 'Cleared spot GPU preemption fault — all segments healthy.',
          nowMs,
        );
        break;
      }

      case 'throttle_uplink': {
        const nextVal = !state.faults.uplinkThrottled;
        state.faults.uplinkThrottled = nextVal;
        this.syncJobWithState(state, true, nowMs);
        this.appendEvent(
          state,
          nextVal ? 'warn' : 'recovery',
          'wan-shaper',
          nextVal
            ? `Arena WAN uplink throttled to 1.2 Gbps! Full-res ingest stretched to ${(state.activeJob.waterfall[0].durationMs / 1000).toFixed(1)}s; proxy-first preview prioritized @ ${(state.activeJob.proxyReadyMs / 1000).toFixed(1)}s.`
            : `Arena WAN fiber restored to ${VENUE_CONFIG[state.venueId].uplinkGbps.toFixed(1)} Gbps — full ingest back to ${(state.activeJob.waterfall[0].durationMs / 1000).toFixed(1)}s.`,
          nowMs,
        );
        break;
      }

      case 'stall_dataloader': {
        const nextVal = !state.faults.dataLoaderStalled;
        state.faults.dataLoaderStalled = nextVal;
        if (!nextVal && state.activeJob.dataLoaderMode === 'naive-random-mp4') {
          state.activeJob.dataLoaderMode = 'sharded-nvdec';
        }
        this.syncJobWithState(state, true, nowMs);
        this.appendEvent(
          state,
          nextVal ? 'error' : 'recovery',
          'dataloader',
          nextVal
            ? `DataLoader regressed to naive-random-mp4: GPU SM utilization plunged to ${state.activeJob.gpuSmUtilPct}% and decode spiked to ${(state.activeJob.waterfall[2].durationMs / 1000).toFixed(1)}s!`
            : `Restored contiguous WebDataset shards + NVDEC prefetch — GPU SM utilization back to ${state.activeJob.gpuSmUtilPct}%.`,
          nowMs,
        );
        break;
      }

      case 'toggle_retry_strategy': {
        state.faults.segmentOnlyRetry = !state.faults.segmentOnlyRetry;
        this.syncJobWithState(state, true, nowMs);
        this.appendEvent(
          state,
          state.faults.segmentOnlyRetry ? 'recovery' : 'warn',
          'resilience-policy',
          state.faults.segmentOnlyRetry
            ? `Enabled Segment-Only Checkpoint Retry (saves ${(state.activeJob.fullRestartPenaltyMs / 1000).toFixed(1)}s on spot preemption).`
            : `Switched to Monolithic Full-Clip Restart (spot preemption now discards all 8 segments, adding +${(state.activeJob.fullRestartPenaltyMs / 1000).toFixed(1)}s).`,
          nowMs,
        );
        break;
      }

      case 'heal_all': {
        state.faults = defaultFaults();
        state.cameras = evaluateSensorHealth(createInitialCameras(state.venueId));
        state.activeJob = buildReplayJob({
          venueId: state.venueId,
          playId: state.activeJob.playId,
          backendId: state.activeJob.backendId,
          dataLoaderMode: 'sharded-nvdec',
          cameras: state.cameras,
          faults: state.faults,
          nowMs,
          initialState: 'completed',
        });
        state.stats = computeSessionStats(state.cameras, state.activeJob);
        state.updatedAtMs = nowMs;
        this.appendEvent(
          state,
          'recovery',
          'auto-healer',
          `All faults cleared: 40/40 sensors calibrated, uplink restored, sharded-nvdec active (${(state.activeJob.estimatedTotalMs / 1000).toFixed(1)}s turnaround, ${state.stats.estimatedPsnrDb} dB PSNR).`,
          nowMs,
        );
        break;
      }
    }

    this.saveState(state);
    return state;
  }

  private handleCameraMutation(
    state: ArenaSessionState,
    camId: string,
    action: CameraMutationAction,
  ): ArenaSessionState | null {
    const nowMs = Date.now();
    const idx = state.cameras.findIndex((c) => c.id === camId);
    if (idx === -1) return null;

    const defaults = createInitialCameras(state.venueId);
    const baselineDefault = defaults[idx];
    const current = state.cameras[idx];
    let updated: CameraNode = { ...current };
    let level: PipelineEvent['level'] = 'info';
    let msg = '';

    switch (action) {
      case 'toggle_offline': {
        if (current.status === 'offline') {
          updated = {
            ...baselineDefault,
            status: 'healthy',
            quarantineReason: undefined,
          };
          level = 'recovery';
          msg = `${camId} brought back online and synced to PTP (${updated.ptpOffsetUs}µs).`;
        } else {
          updated = {
            ...current,
            status: 'offline',
            droppedFrames: current.droppedFrames + 120,
            quarantineReason: 'Operator took sensor offline',
          };
          level = 'warn';
          msg = `${camId} (${current.zone}) taken offline by operator.`;
        }
        break;
      }

      case 'inject_drift': {
        updated = {
          ...current,
          status: current.status === 'offline' ? 'healthy' : current.status,
          ptpOffsetUs: 645,
          reprojErrorPx: 2.34,
          droppedFrames: current.droppedFrames + 18,
        };
        level = 'error';
        msg = `Injected PTP/calibration drift on ${camId} (645µs / 2.34px) -> auto-quarantined by Camera-Check.`;
        break;
      }

      case 'recalibrate': {
        updated = {
          ...baselineDefault,
          ptpOffsetUs: Math.min(18, baselineDefault.ptpOffsetUs),
          reprojErrorPx: Math.min(0.36, baselineDefault.reprojErrorPx),
          droppedFrames: 0,
          status: 'healthy',
          quarantineReason: undefined,
        };
        level = 'recovery';
        msg = `Recalibrated ${camId}: PTP ${updated.ptpOffsetUs}µs, reproj ${updated.reprojErrorPx.toFixed(2)}px — returned to healthy rig.`;
        break;
      }

      case 'quarantine': {
        if (current.status === 'quarantined') {
          updated = {
            ...baselineDefault,
            status: 'healthy',
            quarantineReason: undefined,
          };
          level = 'recovery';
          msg = `Released ${camId} from quarantine after passing health check.`;
        } else {
          updated = {
            ...current,
            status: 'quarantined',
            quarantineReason: 'Manual operator quarantine',
          };
          level = 'warn';
          msg = `Manually quarantined ${camId} (${current.zone}) from 4DGS triangulation.`;
        }
        break;
      }
    }

    state.cameras[idx] = updated;
    state.cameras = evaluateSensorHealth(state.cameras);

    // Sync baseline degradation flag naturally when baseline coverage falls below 65%
    const baselineCams = state.cameras.filter(
      (c) => c.kind === 'camera' && c.zone === 'baseline-north',
    );
    const healthyBaseline = baselineCams.filter((c) => c.status === 'healthy').length;
    state.faults.baselineCamsDropped = healthyBaseline / Math.max(1, baselineCams.length) < 0.65;

    this.syncJobWithState(state, true, nowMs);
    this.appendEvent(state, level, 'sensor-ops', msg, nowMs);
    this.saveState(state);
    return state;
  }

  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);
    const sessionId = request.headers.get('X-Session-Id') || 'default-arena';
    const colo = request.headers.get('X-Server-Colo') || 'LOCAL';
    const pathname = url.pathname;

    try {
      if (request.method === 'GET' && pathname === '/state') {
        const venueParam = url.searchParams.get('venue');
        const venueHint = isVenueId(venueParam) ? venueParam : null;
        const state = this.ensureState(sessionId, venueHint, colo);
        return jsonResponse(state);
      }

      if (request.method === 'POST' && pathname === '/venue') {
        const body = (await request.json().catch(() => ({}))) as Record<string, unknown>;
        if (!isVenueId(body.venueId)) {
          return jsonResponse({ error: 'Invalid venueId' }, 400);
        }
        const state = this.ensureState(sessionId, null, colo);
        const updated = this.switchVenueInternal(state, body.venueId, colo);
        return jsonResponse(updated);
      }

      if (request.method === 'POST' && pathname === '/jobs') {
        const body = (await request.json().catch(() => ({}))) as Record<string, unknown>;
        const state = this.ensureState(sessionId, null, colo);
        const updated = this.handleStartJob(state, body);
        return jsonResponse(updated);
      }

      if (request.method === 'POST' && pathname === '/jobs/tick') {
        const state = this.ensureState(sessionId, null, colo);
        const updated = this.handleTickJob(state);
        return jsonResponse(updated);
      }

      if (request.method === 'POST' && pathname === '/faults') {
        const body = (await request.json().catch(() => ({}))) as Record<string, unknown>;
        const action = body.action as FaultAction;
        const validActions: FaultAction[] = [
          'drop_baseline_cams',
          'inject_ptp_drift',
          'preempt_spot_gpu',
          'throttle_uplink',
          'stall_dataloader',
          'toggle_retry_strategy',
          'heal_all',
        ];
        if (!validActions.includes(action)) {
          return jsonResponse({ error: `Invalid fault action: ${String(action)}` }, 400);
        }
        const state = this.ensureState(sessionId, null, colo);
        const updated = this.handleFaultAction(state, action);
        return jsonResponse(updated);
      }

      const camMatch = /^\/cameras\/([^/]+)$/.exec(pathname);
      if (request.method === 'POST' && camMatch) {
        const camId = decodeURIComponent(camMatch[1]);
        const body = (await request.json().catch(() => ({}))) as Record<string, unknown>;
        const action = body.action as CameraMutationAction;
        const validCamActions: CameraMutationAction[] = [
          'toggle_offline',
          'inject_drift',
          'recalibrate',
          'quarantine',
        ];
        if (!validCamActions.includes(action)) {
          return jsonResponse({ error: `Invalid camera action: ${String(action)}` }, 400);
        }
        const state = this.ensureState(sessionId, null, colo);
        const updated = this.handleCameraMutation(state, camId, action);
        if (!updated) {
          return jsonResponse({ error: `Sensor ${camId} not found` }, 404);
        }
        return jsonResponse(updated);
      }

      return jsonResponse({ error: `Unknown DO route: ${request.method} ${pathname}` }, 404);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Internal DO error';
      return jsonResponse({ error: message }, 500);
    }
  }
}
