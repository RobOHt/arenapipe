export type VenueId = 'qsla-toronto' | 'summer-league-vegas';

export type PlayPresetId = 'baseline-block' | 'corner-three' | 'fast-break-oop';

export type CloudBackendId = 'hybrid-edge-spot' | 'aws-p5-ondemand' | 'gcp-a3-spot' | 'neocloud-h100-r2';

export type DataLoaderMode = 'sharded-nvdec' | 'sharded-cpu' | 'naive-random-mp4';

export type CameraZone = 'baseline-north' | 'baseline-south' | 'sideline-east' | 'sideline-west' | 'upper-bowl';

export type SensorStatus = 'healthy' | 'ptp-drift' | 'calib-error' | 'quarantined' | 'offline';

export interface CameraNode {
  id: string;
  index: number;
  kind: 'camera' | 'lidar';
  zone: CameraZone;
  position: [number, number, number]; // meters in court coordinates (x: -14.32..14.32, y: height, z: -7.62..7.62)
  lookAt: [number, number, number];
  fovDeg: number;
  ptpOffsetUs: number;        // microseconds; >400 triggers auto-quarantine
  reprojErrorPx: number;      // pixels; >1.8 triggers auto-quarantine
  bitrateMbps: number;        // H.265/AV1 ingest stream bitrate
  droppedFrames: number;
  status: SensorStatus;
  quarantineReason?: string;
}

export type SegmentState =
  | 'queued'
  | 'ingesting'
  | 'decoding'
  | 'reconstructing'
  | 'preempted'
  | 'retrying'
  | 'published';

export interface ReplaySegment {
  index: number;              // 0..7
  startFrame: number;
  endFrame: number;
  state: SegmentState;
  assignedPool: string;       // e.g. 'arena-edge-0', 'aws-spot-g6e', 'gcp-standby-a3'
  retryCount: number;
  ingestMs: number;
  decodeMs: number;
  reconMs: number;
  publishMs: number;
  totalMs: number;
  splatCount: number;
  chunkBytes: number;
  psnrDb: number;
  lastError?: string;
}

export interface StageTiming {
  id: string;
  label: string;
  durationMs: number;
  budgetMs: number;
  status: 'ok' | 'warn' | 'critical';
  detail: string;
}

export interface ReplayJob {
  jobId: string;
  venueId: VenueId;
  playId: PlayPresetId;
  playTitle: string;
  backendId: CloudBackendId;
  dataLoaderMode: DataLoaderMode;
  durationSec: number;
  fps: number;
  totalFrames: number;
  slaBudgetMs: number;
  status: 'running' | 'completed' | 'degraded';
  createdAtMs: number;
  updatedAtMs: number;
  elapsedMs: number;
  estimatedTotalMs: number;
  fullRestartPenaltyMs: number; // how much slower full-clip restart would be vs segment-only retry
  activeCameraCount: number;
  quarantinedCameraCount: number;
  effectiveBitrateGbps: number;
  gpuSmUtilPct: number;
  estimatedCostUsd: number;
  proxyReadyMs: number;
  segments: ReplaySegment[];
  waterfall: StageTiming[];
}

export interface FaultFlags {
  baselineCamsDropped: boolean;
  ptpDriftInjected: boolean;
  spotPreempted: boolean;
  uplinkThrottled: boolean;
  dataLoaderStalled: boolean;
  segmentOnlyRetry: boolean;
}

export interface PipelineEvent {
  id: string;
  tsMs: number;
  level: 'info' | 'warn' | 'error' | 'recovery';
  source: string;
  message: string;
}

export interface ArenaSessionState {
  sessionId: string;
  venueId: VenueId;
  venueName: string;
  serverColo: string;
  updatedAtMs: number;
  cameras: CameraNode[];
  faults: FaultFlags;
  activeJob: ReplayJob;
  events: PipelineEvent[];
  stats: {
    healthyCameras: number;
    totalCameras: number;
    healthyLidars: number;
    totalLidars: number;
    aggregateIngestGbps: number;
    meanReprojPx: number;
    maxPtpOffsetUs: number;
    baselineCoveragePct: number;
    estimatedPsnrDb: number;
    slaPassRatePct: number;
  };
}

export type FaultAction =
  | 'drop_baseline_cams'
  | 'inject_ptp_drift'
  | 'preempt_spot_gpu'
  | 'throttle_uplink'
  | 'stall_dataloader'
  | 'toggle_retry_strategy'
  | 'heal_all';

export interface PlayPresetMeta {
  id: PlayPresetId;
  title: string;
  clockLabel: string;
  durationSec: number;
  fps: number;
  description: string;
  keyMomentFrame: number;
}

export interface FinOpsInputs {
  replaysPerGame: number;
  gamesPerMonth: number;
  clipDurationSec: number;
  cameraCount: number;
  viewerPlaysPerReplay: number; // e.g., viral replay views to show R2 vs S3/CloudFront egress
  slaTargetSec: number;
}

export interface CloudFinOpsRow {
  backendId: CloudBackendId;
  name: string;
  gpuSpec: string;
  storageEgressStack: string;
  p50TurnaroundSec: number;
  p99TurnaroundSec: number;
  meetsSla: boolean;
  costPerReplayUsd: number;
  costPerGameUsd: number;
  monthlyComputeUsd: number;
  monthlyStorageUsd: number;
  monthlyEgressUsd: number;
  monthlyTotalUsd: number;
  notes: string;
}

export interface DataLoaderBenchmarkEntry {
  strategyId: DataLoaderMode;
  label: string;
  throughputFps: number;
  p50BatchMs: number;
  p95BatchMs: number;
  ioMbPerSec: number;
  estimatedGpuSmUtilPct: number;
  speedupVsNaive: number;
  notes: string;
}

export interface DataLoaderBenchmarkReport {
  measuredOn: string;
  cameraCount: number;
  frameResolution: string;
  framesPerCamera: number;
  totalFrames: number;
  entries: DataLoaderBenchmarkEntry[];
}

/**
 * Binary ARNP v1 spatial replay chunk format:
 * Header (32 bytes, little-endian):
 *   0..3   magic "ARNP" (0x504E5241)
 *   4..5   version (uint16 = 1)
 *   6..7   segmentIndex (uint16)
 *   8..9   frameCount (uint16)
 *  10..11  splatsPerFrame (uint16)
 *  12..13  playerCount (uint16 = 6: 3 offense, 3 defense)
 *  14..15  jointsPerPlayer (uint16 = 17)
 *  16..19  activeCamMaskLow (uint32)
 *  20..23  activeCamMaskHigh (uint32)
 *  24..27  psnrTimes100 (uint32)
 *  28..31  flags (uint32: bit0=proxyQuality, bit1=baselineDegraded)
 *
 * Per-frame payload (repeated frameCount times):
 *   - Ball state: 4 x float32 (x, y, z, radius) = 16 bytes
 *   - Player skeletons: playerCount * jointsPerPlayer * 3 x float32
 *   - Volumetric splats: splatsPerFrame * 12 bytes:
 *       x: int16 (meters * 1000)
 *       y: int16 (meters * 1000)
 *       z: int16 (meters * 1000)
 *       radiusMm: uint16 (mm)
 *       r, g, b, confidence: 4 x uint8
 */
export interface DecodedSplatFrame {
  frameIndex: number;
  ball: [number, number, number, number];
  skeletons: Float32Array; // length = playerCount * jointsPerPlayer * 3
  positions: Float32Array; // length = splatsPerFrame * 3
  colors: Float32Array;    // length = splatsPerFrame * 3 (0..1)
  sizes: Float32Array;     // length = splatsPerFrame
  confidence: Float32Array;// length = splatsPerFrame (0..1)
}

export interface DecodedSplatSegment {
  version: number;
  segmentIndex: number;
  frameCount: number;
  splatsPerFrame: number;
  playerCount: number;
  jointsPerPlayer: number;
  psnrDb: number;
  isProxy: boolean;
  baselineDegraded: boolean;
  byteLength: number;
  frames: DecodedSplatFrame[];
}
