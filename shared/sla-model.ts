import type {
  ArenaSessionState,
  CameraNode,
  CameraZone,
  CloudBackendId,
  CloudFinOpsRow,
  DataLoaderBenchmarkReport,
  DataLoaderMode,
  FaultFlags,
  FinOpsInputs,
  PlayPresetId,
  ReplayJob,
  ReplaySegment,
  StageTiming,
  VenueId,
} from './types';
import {
  FRAMES_PER_SEGMENT,
  FULL_SPLATS_PER_FRAME,
  PLAY_PRESETS,
  TOTAL_SEGMENTS,
  getSegmentByteLength,
} from './splat-codec';

export const SLA_BUDGET_MS = 20000;
export const PTP_QUARANTINE_THRESHOLD_US = 400;
export const REPROJ_QUARANTINE_THRESHOLD_PX = 1.8;

export const VENUE_CONFIG: Record<
  VenueId,
  {
    id: VenueId;
    name: string;
    uplinkGbps: number;
    ptpBaseUs: number;
    reprojBasePx: number;
  }
> = {
  'qsla-toronto': {
    id: 'qsla-toronto',
    name: 'QSLA Volumetric Rig — Toronto',
    uplinkGbps: 10.0,
    ptpBaseUs: 10,
    reprojBasePx: 0.30,
  },
  'summer-league-vegas': {
    id: 'summer-league-vegas',
    name: 'NBA Summer League — Las Vegas',
    uplinkGbps: 8.5,
    ptpBaseUs: 16,
    reprojBasePx: 0.36,
  },
};

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function detFrac(seed: number): number {
  let x = (seed | 0) ^ 0x45d9f3b;
  x = Math.imul(x ^ (x >>> 16), 0x45d9f3b);
  x = (x ^ (x >>> 16)) >>> 0;
  return x / 4294967296;
}

/**
 * Generates 36 volumetric broadcast cameras + 4 corner LiDARs = 40 sensors
 * positioned around the regulation 28.65m x 15.24m NBA court.
 */
export function createInitialCameras(venueId: VenueId): CameraNode[] {
  const venue = VENUE_CONFIG[venueId];
  const venueSeed = venueId === 'qsla-toronto' ? 101 : 307;
  const sensors: CameraNode[] = [];
  let idx = 0;

  const pushSensor = (
    kind: 'camera' | 'lidar',
    zone: CameraZone,
    position: [number, number, number],
    lookAt: [number, number, number],
    fovDeg: number,
  ) => {
    const f1 = detFrac(venueSeed + idx * 31);
    const f2 = detFrac(venueSeed + idx * 73 + 7);
    const f3 = detFrac(venueSeed + idx * 113 + 19);

    const ptpOffsetUs =
      kind === 'lidar'
        ? Math.round(clamp(venue.ptpBaseUs + f1 * 14, 8, 32))
        : Math.round(clamp(venue.ptpBaseUs + f1 * 26, 8, 42));

    const reprojErrorPx =
      kind === 'lidar'
        ? round2(clamp(0.28 + f2 * 0.14, 0.28, 0.44))
        : round2(clamp(venue.reprojBasePx + f2 * 0.28, 0.28, 0.65));

    // 36 cameras @ ~95 Mbps + 4 LiDARs @ ~48 Mbps ≈ 3.61 Gbps aggregate
    const bitrateMbps =
      kind === 'lidar'
        ? round1(44 + f3 * 12)
        : round1(86 + f3 * 24);

    const numLabel =
      kind === 'lidar'
        ? `LIDAR-${String(idx - 35).padStart(2, '0')}`
        : `CAM-${String(idx + 1).padStart(2, '0')}`;

    sensors.push({
      id: numLabel,
      index: idx,
      kind,
      zone,
      position: [round2(position[0]), round2(position[1]), round2(position[2])],
      lookAt: [round2(lookAt[0]), round2(lookAt[1]), round2(lookAt[2])],
      fovDeg,
      ptpOffsetUs,
      reprojErrorPx,
      bitrateMbps,
      droppedFrames: 0,
      status: 'healthy',
    });
    idx += 1;
  };

  // 1) Baseline North (right hoop action end, x = +15.8m, 8 cameras: CAM-01..CAM-08)
  for (let i = 0; i < 8; i++) {
    const frac = i / 7;
    const z = -6.8 + frac * 13.6;
    const y = i % 2 === 0 ? 2.65 : 4.25;
    pushSensor('camera', 'baseline-north', [15.85, y, z], [11.4, 2.25, z * 0.18], 54);
  }

  // 2) Baseline South (left hoop end, x = -15.8m, 6 cameras: CAM-09..CAM-14)
  for (let i = 0; i < 6; i++) {
    const frac = i / 5;
    const z = -6.4 + frac * 12.8;
    const y = i % 2 === 0 ? 2.85 : 4.4;
    pushSensor('camera', 'baseline-south', [-15.85, y, z], [-9.2, 2.1, z * 0.22], 58);
  }

  // 3) Sideline East (z = +9.45m, 8 cameras: CAM-15..CAM-22)
  for (let i = 0; i < 8; i++) {
    const frac = i / 7;
    const x = -11.6 + frac * 23.2;
    const y = 3.2 + (i % 3) * 0.65;
    pushSensor('camera', 'sideline-east', [x, y, 9.45], [x * 0.78 + 2.2, 1.9, 0.2], 52);
  }

  // 4) Sideline West (z = -9.45m, 8 cameras: CAM-23..CAM-30)
  for (let i = 0; i < 8; i++) {
    const frac = i / 7;
    const x = -11.6 + frac * 23.2;
    const y = 3.2 + ((i + 1) % 3) * 0.65;
    pushSensor('camera', 'sideline-west', [x, y, -9.45], [x * 0.78 + 2.2, 1.9, -0.2], 52);
  }

  // 5) Upper Bowl Catwalk Ring (6 elevated cameras: CAM-31..CAM-36)
  const upperCoords: Array<[number, number, number, [number, number, number]]> = [
    [13.4, 9.8, 8.6, [10.8, 1.8, 0.4]],
    [13.4, 9.8, -8.6, [10.8, 1.8, -0.4]],
    [4.5, 10.6, 9.2, [6.2, 1.8, 0]],
    [4.5, 10.6, -9.2, [6.2, 1.8, 0]],
    [-7.5, 10.4, 8.8, [-4.0, 1.8, 0]],
    [-7.5, 10.4, -8.8, [-4.0, 1.8, 0]],
  ];
  for (const [x, y, z, look] of upperCoords) {
    pushSensor('camera', 'upper-bowl', [x, y, z], look, 64);
  }

  // 6) 4 Corner Metric LiDARs (LIDAR-01..LIDAR-04)
  const lidarCorners: Array<{ zone: CameraZone; pos: [number, number, number]; look: [number, number, number] }> = [
    { zone: 'baseline-north', pos: [15.4, 5.8, 8.9], look: [9.5, 1.6, 0] },
    { zone: 'baseline-north', pos: [15.4, 5.8, -8.9], look: [9.5, 1.6, 0] },
    { zone: 'baseline-south', pos: [-15.4, 5.8, 8.9], look: [-8.5, 1.6, 0] },
    { zone: 'baseline-south', pos: [-15.4, 5.8, -8.9], look: [-8.5, 1.6, 0] },
  ];
  for (const lc of lidarCorners) {
    pushSensor('lidar', lc.zone, lc.pos, lc.look, 120);
  }

  return sensors;
}

/**
 * Evaluates PTP sync and bundle-adjustment calibration thresholds across all sensors.
 * Any sensor with ptpOffsetUs > 400 or reprojErrorPx > 1.8 is automatically quarantined.
 */
export function evaluateSensorHealth(cameras: CameraNode[]): CameraNode[] {
  return cameras.map((cam) => {
    if (cam.status === 'offline') {
      return { ...cam };
    }

    const ptpBad = cam.ptpOffsetUs > PTP_QUARANTINE_THRESHOLD_US;
    const reprojBad = cam.reprojErrorPx > REPROJ_QUARANTINE_THRESHOLD_PX;

    if (ptpBad && reprojBad) {
      return {
        ...cam,
        status: 'quarantined',
        quarantineReason: `Auto-quarantined: PTP drift ${Math.round(cam.ptpOffsetUs)}µs (>400µs) & reproj ${cam.reprojErrorPx.toFixed(2)}px (>1.8px)`,
      };
    }

    if (ptpBad) {
      return {
        ...cam,
        status: 'quarantined',
        quarantineReason: `Auto-quarantined: PTP offset ${Math.round(cam.ptpOffsetUs)}µs exceeds 400µs genlock threshold`,
      };
    }

    if (reprojBad) {
      return {
        ...cam,
        status: 'quarantined',
        quarantineReason: `Auto-quarantined: reprojection error ${cam.reprojErrorPx.toFixed(2)}px exceeds 1.8px calibration threshold`,
      };
    }

    // Preserve explicit manual quarantine until recalibrated or toggled off
    if (cam.status === 'quarantined' && cam.quarantineReason?.startsWith('Manual')) {
      return { ...cam };
    }

    return {
      ...cam,
      status: 'healthy',
      quarantineReason: undefined,
    };
  });
}

function computePsnrFromCameras(cameras: CameraNode[]): number {
  const camNodes = cameras.filter((c) => c.kind === 'camera');
  const lidarNodes = cameras.filter((c) => c.kind === 'lidar');
  const healthyCams = camNodes.filter((c) => c.status === 'healthy');
  const healthyLidars = lidarNodes.filter((c) => c.status === 'healthy');

  const baselineCams = camNodes.filter((c) => c.zone === 'baseline-north');
  const healthyBaselineCams = baselineCams.filter((c) => c.status === 'healthy');
  const baselineFrac = baselineCams.length > 0 ? healthyBaselineCams.length / baselineCams.length : 1;

  const meanReproj =
    healthyCams.length > 0
      ? healthyCams.reduce((acc, c) => acc + c.reprojErrorPx, 0) / healthyCams.length
      : 1.5;

  const missingCams = camNodes.length - healthyCams.length;
  const missingLidars = lidarNodes.length - healthyLidars.length;

  // Baseline coverage is disproportionately important around the right hoop
  const baselinePenalty = (1 - baselineFrac) * 4.4;
  const camPenalty = missingCams * 0.14;
  const lidarPenalty = missingLidars * 0.45;
  const reprojPenalty = Math.max(0, meanReproj - 0.35) * 1.4;

  return round1(clamp(36.7 - baselinePenalty - camPenalty - lidarPenalty - reprojPenalty, 24.5, 38.2));
}

export function computeSessionStats(
  cameras: CameraNode[],
  job: ReplayJob,
): ArenaSessionState['stats'] {
  const camNodes = cameras.filter((c) => c.kind === 'camera');
  const lidarNodes = cameras.filter((c) => c.kind === 'lidar');
  const healthyCams = camNodes.filter((c) => c.status === 'healthy');
  const healthyLidars = lidarNodes.filter((c) => c.status === 'healthy');
  const onlineSensors = cameras.filter((c) => c.status !== 'offline');
  const healthySensors = cameras.filter((c) => c.status === 'healthy');

  const aggregateIngestGbps = round2(
    healthySensors.reduce((acc, c) => acc + c.bitrateMbps, 0) / 1000,
  );

  const reprojPool = healthySensors.length > 0 ? healthySensors : cameras;
  const meanReprojPx = round2(
    reprojPool.reduce((acc, c) => acc + c.reprojErrorPx, 0) / Math.max(1, reprojPool.length),
  );

  const maxPtpOffsetUs =
    onlineSensors.length > 0
      ? Math.round(Math.max(...onlineSensors.map((c) => c.ptpOffsetUs)))
      : 0;

  const baselineCams = camNodes.filter((c) => c.zone === 'baseline-north');
  const healthyBaselineCams = baselineCams.filter((c) => c.status === 'healthy');
  const baselineCoveragePct = Math.round(
    (healthyBaselineCams.length / Math.max(1, baselineCams.length)) * 100,
  );

  const estimatedPsnrDb = computePsnrFromCameras(cameras);

  const ratio = job.estimatedTotalMs / Math.max(1, job.slaBudgetMs);
  let slaPassRatePct: number;
  if (ratio <= 0.72) {
    slaPassRatePct = 99.6;
  } else if (ratio <= 0.88) {
    slaPassRatePct = round1(99.6 - (ratio - 0.72) * 18);
  } else if (ratio <= 1.0) {
    slaPassRatePct = round1(96.7 - (ratio - 0.88) * 55);
  } else {
    slaPassRatePct = round1(clamp(88.0 - (ratio - 1.0) * 145, 22.0, 88.0));
  }

  return {
    healthyCameras: healthyCams.length,
    totalCameras: camNodes.length,
    healthyLidars: healthyLidars.length,
    totalLidars: lidarNodes.length,
    aggregateIngestGbps,
    meanReprojPx,
    maxPtpOffsetUs,
    baselineCoveragePct,
    estimatedPsnrDb,
    slaPassRatePct,
  };
}

export interface BuildReplayJobParams {
  venueId: VenueId;
  playId: PlayPresetId;
  backendId: CloudBackendId;
  dataLoaderMode: DataLoaderMode;
  cameras: CameraNode[];
  faults: FaultFlags;
  nowMs: number;
  initialState?: 'running' | 'completed';
}

const BACKEND_PHYSICS: Record<
  CloudBackendId,
  {
    poolPrefix: string;
    edgeLocalIngestFactor: number;
    baseReconMs: number;
    parallelWorkers: number;
    baseCostPerReplayUsd: number;
  }
> = {
  'hybrid-edge-spot': {
    poolPrefix: 'aws-spot-h100',
    edgeLocalIngestFactor: 0.72,
    baseReconMs: 6900,
    parallelWorkers: 4,
    baseCostPerReplayUsd: 0.58,
  },
  'aws-p5-ondemand': {
    poolPrefix: 'aws-p5-h100',
    edgeLocalIngestFactor: 1.0,
    baseReconMs: 5350,
    parallelWorkers: 8,
    baseCostPerReplayUsd: 9.85,
  },
  'gcp-a3-spot': {
    poolPrefix: 'gcp-a3-spot',
    edgeLocalIngestFactor: 1.0,
    baseReconMs: 6250,
    parallelWorkers: 4,
    baseCostPerReplayUsd: 3.15,
  },
  'neocloud-h100-r2': {
    poolPrefix: 'neocloud-h100',
    edgeLocalIngestFactor: 0.94,
    baseReconMs: 5850,
    parallelWorkers: 4,
    baseCostPerReplayUsd: 1.92,
  },
};

const DATALOADER_PHYSICS: Record<
  DataLoaderMode,
  {
    gpuSmUtilPct: number;
    decodeMs: number;
    reconBubbleMs: number;
    label: string;
  }
> = {
  'sharded-nvdec': {
    gpuSmUtilPct: 91,
    decodeMs: 1450,
    reconBubbleMs: 0,
    label: 'Contiguous shards + NVDEC HW decode',
  },
  'sharded-cpu': {
    gpuSmUtilPct: 67,
    decodeMs: 3850,
    reconBubbleMs: 550,
    label: 'Contiguous shards + CPU FFmpeg pool',
  },
  'naive-random-mp4': {
    gpuSmUtilPct: 33,
    decodeMs: 10400,
    reconBubbleMs: 1850,
    label: 'Random-seek MP4 IOPS stall (GPU starved)',
  },
};

function stageStatus(durationMs: number, budgetMs: number): StageTiming['status'] {
  if (durationMs <= budgetMs) return 'ok';
  if (durationMs <= budgetMs * 1.25) return 'warn';
  return 'critical';
}

export function buildReplayJob(params: BuildReplayJobParams): ReplayJob {
  const {
    venueId,
    playId,
    backendId,
    dataLoaderMode,
    cameras,
    faults,
    nowMs,
    initialState = 'running',
  } = params;

  const preset = PLAY_PRESETS[playId];
  const venue = VENUE_CONFIG[venueId];
  const backend = BACKEND_PHYSICS[backendId];
  const effectiveLoaderMode: DataLoaderMode = faults.dataLoaderStalled
    ? 'naive-random-mp4'
    : dataLoaderMode;
  const loader = DATALOADER_PHYSICS[effectiveLoaderMode];

  const healthyCams = cameras.filter((c) => c.kind === 'camera' && c.status === 'healthy');
  const quarantinedSensors = cameras.filter((c) => c.status === 'quarantined');
  const offlineSensors = cameras.filter((c) => c.status === 'offline');
  const healthySensors = cameras.filter((c) => c.status === 'healthy');

  const rawBitrateGbps = round2(
    Math.max(0.4, healthySensors.reduce((acc, c) => acc + c.bitrateMbps, 0) / 1000),
  );
  const uplinkCapGbps = faults.uplinkThrottled ? 1.2 : venue.uplinkGbps;
  const effectiveBitrateGbps = round2(Math.min(rawBitrateGbps, uplinkCapGbps));

  // Total 4s clip payload in Gbits
  const clipGbits = rawBitrateGbps * preset.durationSec;

  // Stage 1: Edge Ingest
  const normalTransferMs = (clipGbits / venue.uplinkGbps) * 1000 * backend.edgeLocalIngestFactor + 520;
  const throttledTransferMs =
    (clipGbits / 1.2) * 1000 * (backendId === 'hybrid-edge-spot' ? 0.78 : 0.96) + 750;
  const ingestMs = Math.round(faults.uplinkThrottled ? throttledTransferMs : normalTransferMs);

  // Stage 2: Camera-Check Preflight (PTP sync + bundle adjustment + quarantine filter)
  const preflightMs = Math.round(
    480 + (quarantinedSensors.length + offlineSensors.length) * 45,
  );

  // Stage 3: Multi-View Decode
  const decodeScale = clamp(healthyCams.length / 36, 0.5, 1.05);
  const decodeMs = Math.round(loader.decodeMs * decodeScale);

  // Stage 4: 4DGS / LRM Reconstruction
  const baseReconMs = Math.round(backend.baseReconMs + loader.reconBubbleMs);
  // Preemption failover physics:
  // Segment-only retry replays just 1 segment (30 frames) on warm standby (+2,850 ms).
  // Full-clip restart discards all 8 segments and restarts decode + recon from frame 0!
  const segmentOnlyFailoverMs = 2850;
  const fullClipRestartOverheadMs = Math.round(decodeMs * 0.65 + baseReconMs * 1.15 + 1450);
  const fullRestartPenaltyMs = Math.max(
    4200,
    fullClipRestartOverheadMs - segmentOnlyFailoverMs,
  );

  let reconMs = baseReconMs;
  if (faults.spotPreempted) {
    reconMs += faults.segmentOnlyRetry ? segmentOnlyFailoverMs : fullClipRestartOverheadMs;
  }

  // Stage 5: Splat Quantize & R2 Push
  const publishMs = Math.round(920 + (faults.uplinkThrottled ? 460 : 0));

  const estimatedTotalMs = ingestMs + preflightMs + decodeMs + reconMs + publishMs;

  // Proxy-first preview readiness: prioritizes 1/8-bitrate proxy keyframes so directors can scrub fast even under 1.2 Gbps uplink throttling!
  const proxyReadyMs = Math.round(
    faults.uplinkThrottled
      ? 4780 + (faults.dataLoaderStalled ? 1150 : 0)
      : 3150 + (effectiveLoaderMode === 'naive-random-mp4' ? 1400 : 0),
  );

  const waterfall: StageTiming[] = [
    {
      id: 'ingest',
      label: 'Edge Ingest',
      durationMs: ingestMs,
      budgetMs: 3500,
      status: stageStatus(ingestMs, 3500),
      detail: faults.uplinkThrottled
        ? `WAN throttled to 1.2 Gbps (${rawBitrateGbps.toFixed(2)} Gbps rig -> proxy preview prioritized @ ${(proxyReadyMs / 1000).toFixed(1)}s)`
        : `${healthySensors.length}/40 streams @ ${effectiveBitrateGbps.toFixed(2)} Gbps over ${uplinkCapGbps.toFixed(1)} Gbps arena fiber`,
    },
    {
      id: 'preflight',
      label: 'Camera-Check Preflight',
      durationMs: preflightMs,
      budgetMs: 1000,
      status: stageStatus(preflightMs, 1000),
      detail:
        quarantinedSensors.length > 0 || offlineSensors.length > 0
          ? `${quarantinedSensors.length} auto-quarantined, ${offlineSensors.length} offline — recalibrated visibility mask`
          : 'All 40 sensors passed PTP (<400µs) & bundle-adjustment (<1.8px) gates',
    },
    {
      id: 'decode',
      label: 'Multi-View Decode',
      durationMs: decodeMs,
      budgetMs: 3000,
      status: stageStatus(decodeMs, 3000),
      detail: faults.dataLoaderStalled
        ? `FORCED STALL: ${loader.label} (${loader.gpuSmUtilPct}% GPU SM util)`
        : `${loader.label} (${loader.gpuSmUtilPct}% GPU SM util)`,
    },
    {
      id: 'reconstruct',
      label: '4DGS / LRM Reconstruction',
      durationMs: reconMs,
      budgetMs: 10500,
      status: stageStatus(reconMs, 10500),
      detail: faults.spotPreempted
        ? faults.segmentOnlyRetry
          ? `Seg 4 preempted -> standby segment-only failover (+${(segmentOnlyFailoverMs / 1000).toFixed(1)}s; saved ${(fullRestartPenaltyMs / 1000).toFixed(1)}s vs full restart)`
          : `Seg 4 preempted -> MONOLITHIC FULL-CLIP RESTART (+${(fullClipRestartOverheadMs / 1000).toFixed(1)}s penalty)`
        : `8x 30-frame segments across ${backend.parallelWorkers} parallel GPU workers`,
    },
    {
      id: 'publish',
      label: 'Splat Quantize & R2 Push',
      durationMs: publishMs,
      budgetMs: 2000,
      status: stageStatus(publishMs, 2000),
      detail: `8 immutable ARNP v1 chunks (${Math.round((getSegmentByteLength(FULL_SPLATS_PER_FRAME) * 8) / 1024)} KB total) -> R2 zero-egress edge`,
    },
  ];

  const basePsnr = computePsnrFromCameras(cameras);
  const chunkBytes = getSegmentByteLength(FULL_SPLATS_PER_FRAME, FRAMES_PER_SEGMENT);
  const segIngestBase = Math.round(ingestMs / 2.2);
  const segDecodeBase = Math.round(decodeMs / 2.4);
  const segReconBase = Math.round(baseReconMs / 1.55);
  const segPublishBase = Math.round(publishMs / 1.8);

  const segments: ReplaySegment[] = [];
  for (let i = 0; i < TOTAL_SEGMENTS; i++) {
    const startFrame = i * FRAMES_PER_SEGMENT;
    const endFrame = startFrame + FRAMES_PER_SEGMENT - 1;

    // Assign realistic edge/cloud pool per segment
    let assignedPool: string;
    if (backendId === 'hybrid-edge-spot') {
      assignedPool = i < 4 ? `arena-edge-l40s-${i % 2}` : `aws-spot-h100-${i % 2}`;
    } else {
      assignedPool = `${backend.poolPrefix}-${i % backend.parallelWorkers}`;
    }

    const segJitter = Math.round((detFrac(i * 47 + 13) - 0.5) * 180);
    const sIngest = Math.max(220, segIngestBase + Math.round(segJitter * 0.4));
    const sDecode = Math.max(260, segDecodeBase + Math.round(segJitter * 0.5));
    const sRecon = Math.max(1200, segReconBase + segJitter);
    const sPublish = Math.max(180, segPublishBase + Math.round(segJitter * 0.2));

    // Action peaks in segments 4..6 near right baseline
    const actionZoneDip = faults.baselineCamsDropped && i >= 4 && i <= 6 ? 0.9 : 0;
    const segPsnr = round1(basePsnr - actionZoneDip + (detFrac(i * 19 + 5) - 0.5) * 0.3);

    let state: ReplaySegment['state'];
    let lastError: string | undefined;

    if (faults.spotPreempted && i === 4) {
      state = 'preempted';
      lastError = 'Spot GPU interruption notice on segment 4 (frames 120–149); checkpoint persisted';
    } else if (initialState === 'completed') {
      state = 'published';
    } else {
      // Fresh running job starts actively ingesting initial wave while remaining segments queue
      state = i < 2 ? 'ingesting' : 'queued';
    }

    segments.push({
      index: i,
      startFrame,
      endFrame,
      state,
      assignedPool,
      retryCount: 0,
      ingestMs: sIngest,
      decodeMs: sDecode,
      reconMs: sRecon,
      publishMs: sPublish,
      totalMs: sIngest + sDecode + sRecon + sPublish,
      splatCount: FRAMES_PER_SEGMENT * FULL_SPLATS_PER_FRAME,
      chunkBytes,
      psnrDb: segPsnr,
      lastError,
    });
  }

  const allPublished = segments.every((s) => s.state === 'published');
  const status: ReplayJob['status'] = !allPublished
    ? 'running'
    : estimatedTotalMs > SLA_BUDGET_MS || faults.baselineCamsDropped
      ? 'degraded'
      : 'completed';

  const costMultiplier =
    (faults.spotPreempted && !faults.segmentOnlyRetry ? 1.85 : faults.spotPreempted ? 1.14 : 1.0) *
    (faults.dataLoaderStalled ? 1.25 : 1.0);
  const estimatedCostUsd = round2(backend.baseCostPerReplayUsd * costMultiplier);

  return {
    jobId: `job_${playId}_${nowMs.toString(36)}`,
    venueId,
    playId,
    playTitle: preset.title,
    backendId,
    dataLoaderMode: effectiveLoaderMode,
    durationSec: preset.durationSec,
    fps: preset.fps,
    totalFrames: Math.round(preset.durationSec * preset.fps),
    slaBudgetMs: SLA_BUDGET_MS,
    status,
    createdAtMs: nowMs,
    updatedAtMs: nowMs,
    elapsedMs: allPublished ? estimatedTotalMs : Math.round(ingestMs * 0.35),
    estimatedTotalMs,
    fullRestartPenaltyMs,
    activeCameraCount: healthyCams.length,
    quarantinedCameraCount: quarantinedSensors.length,
    effectiveBitrateGbps,
    gpuSmUtilPct: loader.gpuSmUtilPct,
    estimatedCostUsd,
    proxyReadyMs,
    segments,
    waterfall,
  };
}

export const DEFAULT_FINOPS_INPUTS: FinOpsInputs = {
  replaysPerGame: 35,
  gamesPerMonth: 18,
  clipDurationSec: 4.0,
  cameraCount: 36,
  viewerPlaysPerReplay: 12000,
  slaTargetSec: 20,
};

/**
 * Compares all 4 cloud/edge architectures across GPU compute, raw multi-view storage,
 * and viral second-screen viewer egress (CloudFront ~$0.085/GB vs Cloudflare R2 $0.00/GB).
 */
export function computeFinOpsComparison(inputs: FinOpsInputs): CloudFinOpsRow[] {
  const replaysPerGame = Math.max(1, inputs.replaysPerGame);
  const gamesPerMonth = Math.max(1, inputs.gamesPerMonth);
  const clipDurationSec = Math.max(1, inputs.clipDurationSec);
  const cameraCount = Math.max(4, inputs.cameraCount);
  const viewerPlaysPerReplay = Math.max(0, inputs.viewerPlaysPerReplay);
  const slaTargetSec = Math.max(5, inputs.slaTargetSec);

  const replaysPerMonth = replaysPerGame * gamesPerMonth;
  const clipScale = clipDurationSec / 4.0;
  const camScale = cameraCount / 36;

  // Raw multi-view ingest clip size (GB): ~100 Mbps per camera -> 0.0125 GB/s/cam
  const rawClipGb = cameraCount * 0.0125 * clipDurationSec;
  const monthlyRawStorageGb = replaysPerMonth * rawClipGb;

  // Broadcast 4DGS + audio + multi-LOD spatial package delivered per viewer play (~4.5 MB per 4s clip)
  const publishedStreamGbPerPlay = 0.0045 * clipScale;
  const monthlyViewerEgressGb = replaysPerMonth * viewerPlaysPerReplay * publishedStreamGbPerPlay;
  const monthlyPublishedStorageGb = replaysPerMonth * publishedStreamGbPerPlay;
  const totalMonthlyStorageGb = monthlyRawStorageGb + monthlyPublishedStorageGb;

  // Live broadcast window duration per game (~3.2 hours active)
  const liveWindowHoursPerGame = 3.2;

  const specs: Array<{
    backendId: CloudBackendId;
    name: string;
    gpuSpec: string;
    storageEgressStack: string;
    baseP50Sec: number;
    baseP99Sec: number;
    monthlyComputeUsd: number;
    storageRatePerGb: number;
    egressRatePerGb: number;
    notes: string;
  }> = [
    {
      backendId: 'hybrid-edge-spot',
      name: 'Hybrid Arena Edge + Spot Burst',
      gpuSpec: '4x L40S Arena Edge + 4x Spot H100 Burst',
      storageEgressStack: 'Edge NVMe Ring + Cloudflare R2 ($0.00/GB egress)',
      baseP50Sec: 11.3,
      baseP99Sec: 15.8,
      // Amortized arena edge rack ($520/mo) + per-replay burst spot H100 ($0.42/replay scaled)
      monthlyComputeUsd: 520 + replaysPerMonth * 0.42 * clipScale * camScale,
      storageRatePerGb: 0.015, // R2 standard storage
      egressRatePerGb: 0.0, // Cloudflare R2 zero egress!
      notes:
        'Lowest TCO & resilient to WAN congestion via local edge ingest, segment-only spot failover, and $0/GB R2 viral viewer egress.',
    },
    {
      backendId: 'aws-p5-ondemand',
      name: 'AWS P5 On-Demand + CloudFront',
      gpuSpec: 'p5.48xlarge (8x H100 80GB SXM5, On-Demand)',
      storageEgressStack: 'Amazon S3 + CloudFront ($0.085/GB egress)',
      baseP50Sec: 10.1,
      baseP99Sec: 12.6,
      // Dedicated warm p5.48xlarge during live game windows ($98.32/hr)
      monthlyComputeUsd: gamesPerMonth * liveWindowHoursPerGame * 98.32 * Math.max(0.75, camScale),
      storageRatePerGb: 0.023, // S3 Standard
      egressRatePerGb: 0.085, // CloudFront North America/EU blended
      notes:
        'Fastest p99 turnaround with zero preemption risk, but idle dedicated H100 windows and $0.085/GB CloudFront egress dominate monthly spend.',
    },
    {
      backendId: 'gcp-a3-spot',
      name: 'GCP A3 Spot + Cloud CDN',
      gpuSpec: 'a3-highgpu-8g (8x H100 Spot + Standby)',
      storageEgressStack: 'GCS Standard + Cloud CDN ($0.080/GB egress)',
      baseP50Sec: 12.1,
      baseP99Sec: 18.4,
      // Spot H100 (~$28.50/hr live windows) + lightweight warm standby reserve
      monthlyComputeUsd: gamesPerMonth * liveWindowHoursPerGame * 28.5 * Math.max(0.75, camScale) + 240,
      storageRatePerGb: 0.020, // GCS Standard
      egressRatePerGb: 0.080, // GCP Cloud CDN egress
      notes:
        '68% compute savings over on-demand H100 via spot instances, but viral highlight egress ($0.080/GB) still balloons as viewer plays scale.',
    },
    {
      backendId: 'neocloud-h100-r2',
      name: 'Neocloud H100 + Cloudflare R2',
      gpuSpec: '8x H100 SXM (Per-Minute Neocloud) + R2',
      storageEgressStack: 'Cloudflare R2 ($0.015/GB storage, $0.00/GB egress)',
      baseP50Sec: 11.6,
      baseP99Sec: 14.9,
      // Neocloud 8x H100 @ ~$21.50/hr per-minute game windows
      monthlyComputeUsd: gamesPerMonth * liveWindowHoursPerGame * 21.5 * Math.max(0.75, camScale),
      storageRatePerGb: 0.015, // R2 storage
      egressRatePerGb: 0.0, // Cloudflare R2 zero egress!
      notes:
        'Pure cloud alternative without arena rack hardware: competitive per-minute H100 compute paired with R2 zero-egress global replay distribution.',
    },
  ];

  return specs.map((s) => {
    const p50TurnaroundSec = round1(s.baseP50Sec * (0.45 + 0.55 * clipScale) * (0.6 + 0.4 * camScale));
    const p99TurnaroundSec = round1(s.baseP99Sec * (0.45 + 0.55 * clipScale) * (0.6 + 0.4 * camScale));
    const monthlyComputeUsd = round2(s.monthlyComputeUsd);
    const monthlyStorageUsd = round2(totalMonthlyStorageGb * s.storageRatePerGb);
    const monthlyEgressUsd = round2(monthlyViewerEgressGb * s.egressRatePerGb);
    const monthlyTotalUsd = round2(monthlyComputeUsd + monthlyStorageUsd + monthlyEgressUsd);
    const costPerGameUsd = round2(monthlyTotalUsd / gamesPerMonth);
    const costPerReplayUsd = round2(monthlyTotalUsd / replaysPerMonth);

    return {
      backendId: s.backendId,
      name: s.name,
      gpuSpec: s.gpuSpec,
      storageEgressStack: s.storageEgressStack,
      p50TurnaroundSec,
      p99TurnaroundSec,
      meetsSla: p99TurnaroundSec <= slaTargetSec,
      costPerReplayUsd,
      costPerGameUsd,
      monthlyComputeUsd,
      monthlyStorageUsd,
      monthlyEgressUsd,
      monthlyTotalUsd,
      notes: s.notes,
    };
  });
}

export const DEFAULT_DATALOADER_REPORT: DataLoaderBenchmarkReport = {
  measuredOn: 'Apple M6 (12 cores, macOS arm64, Python 3.9.6)',
  cameraCount: 36,
  frameResolution: '3840x2160 (64 KB H.265 tile)',
  framesPerCamera: 32,
  totalFrames: 1152,
  entries: [
    {
      strategyId: 'sharded-nvdec',
      label: 'Contiguous Shards + Prefetch Ring + NVDEC DMA',
      throughputFps: 140598.6,
      p50BatchMs: 0.19,
      p95BatchMs: 0.5,
      ioMbPerSec: 8787.4,
      estimatedGpuSmUtilPct: 94.1,
      speedupVsNaive: 25.88,
      notes:
        'Sequential binary shards + 4-worker ThreadPoolExecutor prefetch ring (depth=4) + zero-copy pinned DMA handoff (NVDEC eliminates CPU decode stall).',
    },
    {
      strategyId: 'sharded-cpu',
      label: 'Contiguous Binary Shards + CPU Decode',
      throughputFps: 11732.5,
      p50BatchMs: 3.06,
      p95BatchMs: 3.09,
      ioMbPerSec: 733.3,
      estimatedGpuSmUtilPct: 56.6,
      speedupVsNaive: 2.16,
      notes:
        'Single sequential shard_tNNNN.bin read (36 aligned views) + memoryview slice + CRC32 + synchronous host CPU decode.',
    },
    {
      strategyId: 'naive-random-mp4',
      label: 'Naive Random-Seek MP4 (36 streams)',
      throughputFps: 5432.9,
      p50BatchMs: 7.46,
      p95BatchMs: 7.72,
      ioMbPerSec: 339.6,
      estimatedGpuSmUtilPct: 37.6,
      speedupVsNaive: 1.0,
      notes:
        'Per-camera random-order file open/seek (36 files/step, GOP=4 keyframe rewind) + host CPU decode.',
    },
  ],
};
