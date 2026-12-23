import { describe, expect, it } from 'vitest';
import type { FaultFlags } from '../../shared/types';
import {
  DEFAULT_DATALOADER_REPORT,
  DEFAULT_FINOPS_INPUTS,
  PTP_QUARANTINE_THRESHOLD_US,
  REPROJ_QUARANTINE_THRESHOLD_PX,
  SLA_BUDGET_MS,
  buildReplayJob,
  computeFinOpsComparison,
  computeSessionStats,
  createInitialCameras,
  evaluateSensorHealth,
} from '../../shared/sla-model';

function cleanFaults(overrides: Partial<FaultFlags> = {}): FaultFlags {
  return {
    baselineCamsDropped: false,
    ptpDriftInjected: false,
    spotPreempted: false,
    uplinkThrottled: false,
    dataLoaderStalled: false,
    segmentOnlyRetry: true,
    ...overrides,
  };
}

describe('sla-model', () => {
  it('generates 36 cameras + 4 corner LiDARs (40 sensors) with realistic telemetry', () => {
    for (const venueId of ['qsla-toronto', 'summer-league-vegas'] as const) {
      const sensors = createInitialCameras(venueId);
      expect(sensors.length).toBe(40);

      const cams = sensors.filter((s) => s.kind === 'camera');
      const lidars = sensors.filter((s) => s.kind === 'lidar');
      expect(cams.length).toBe(36);
      expect(lidars.length).toBe(4);

      const zones = new Set(sensors.map((s) => s.zone));
      expect(zones).toEqual(
        new Set([
          'baseline-north',
          'baseline-south',
          'sideline-east',
          'sideline-west',
          'upper-bowl',
        ]),
      );

      let totalMbps = 0;
      for (const s of sensors) {
        expect(s.status).toBe('healthy');
        expect(s.ptpOffsetUs).toBeGreaterThanOrEqual(8);
        expect(s.ptpOffsetUs).toBeLessThanOrEqual(42);
        expect(s.reprojErrorPx).toBeGreaterThanOrEqual(0.28);
        expect(s.reprojErrorPx).toBeLessThanOrEqual(0.65);
        totalMbps += s.bitrateMbps;
      }

      // ~3.6 Gbps aggregate
      expect(totalMbps / 1000).toBeGreaterThan(3.2);
      expect(totalMbps / 1000).toBeLessThan(4.2);
    }
  });

  it('auto-quarantines sensors exceeding PTP (>400µs) or calibration (>1.8px) thresholds', () => {
    const sensors = createInitialCameras('qsla-toronto');

    // Exact thresholds stay healthy
    sensors[0].ptpOffsetUs = PTP_QUARANTINE_THRESHOLD_US;
    sensors[0].reprojErrorPx = REPROJ_QUARANTINE_THRESHOLD_PX;

    // Exceed PTP only
    sensors[1].ptpOffsetUs = 450;

    // Exceed reproj only
    sensors[2].reprojErrorPx = 2.05;

    // Exceed both
    sensors[3].ptpOffsetUs = 720;
    sensors[3].reprojErrorPx = 2.6;

    // Offline stays offline
    sensors[4].status = 'offline';
    sensors[4].ptpOffsetUs = 900;

    const evaluated = evaluateSensorHealth(sensors);

    expect(evaluated[0].status).toBe('healthy');
    expect(evaluated[1].status).toBe('quarantined');
    expect(evaluated[1].quarantineReason).toMatch(/PTP/i);

    expect(evaluated[2].status).toBe('quarantined');
    expect(evaluated[2].quarantineReason).toMatch(/reprojection/i);

    expect(evaluated[3].status).toBe('quarantined');
    expect(evaluated[3].quarantineReason).toMatch(/PTP.*reproj/i);

    expect(evaluated[4].status).toBe('offline');
  });

  it('models healthy replay physics, DataLoader SM util, and broadcast 20s SLA', () => {
    const cameras = createInitialCameras('qsla-toronto');
    const nowMs = 1_750_000_000_000;

    const nvdecJob = buildReplayJob({
      venueId: 'qsla-toronto',
      playId: 'baseline-block',
      backendId: 'hybrid-edge-spot',
      dataLoaderMode: 'sharded-nvdec',
      cameras,
      faults: cleanFaults(),
      nowMs,
      initialState: 'completed',
    });

    expect(nvdecJob.slaBudgetMs).toBe(SLA_BUDGET_MS);
    expect(nvdecJob.segments.length).toBe(8);
    expect(nvdecJob.waterfall.length).toBe(5);
    expect(nvdecJob.gpuSmUtilPct).toBe(91);
    expect(nvdecJob.estimatedTotalMs).toBeLessThan(SLA_BUDGET_MS);
    expect(nvdecJob.proxyReadyMs).toBeLessThan(4000);
    expect(nvdecJob.status).toBe('completed');

    const cpuJob = buildReplayJob({
      venueId: 'qsla-toronto',
      playId: 'baseline-block',
      backendId: 'hybrid-edge-spot',
      dataLoaderMode: 'sharded-cpu',
      cameras,
      faults: cleanFaults(),
      nowMs,
    });
    expect(cpuJob.gpuSmUtilPct).toBe(67);
    expect(cpuJob.estimatedTotalMs).toBeGreaterThan(nvdecJob.estimatedTotalMs);

    const naiveJob = buildReplayJob({
      venueId: 'qsla-toronto',
      playId: 'baseline-block',
      backendId: 'hybrid-edge-spot',
      dataLoaderMode: 'naive-random-mp4',
      cameras,
      faults: cleanFaults(),
      nowMs,
    });
    expect(naiveJob.gpuSmUtilPct).toBe(33);
    expect(naiveJob.estimatedTotalMs).toBeGreaterThan(SLA_BUDGET_MS);

    const stats = computeSessionStats(cameras, nvdecJob);
    expect(stats.healthyCameras).toBe(36);
    expect(stats.healthyLidars).toBe(4);
    expect(stats.baselineCoveragePct).toBe(100);
    expect(stats.estimatedPsnrDb).toBeGreaterThan(35.5);
    expect(stats.slaPassRatePct).toBeGreaterThan(98);
  });

  it('models uplink throttling, DataLoader stall, and spot preemption retry savings accurately', () => {
    const cameras = createInitialCameras('qsla-toronto');
    const nowMs = 1_750_000_000_000;

    // 1) Uplink throttle (1.2 Gbps cap -> big full ingest bump, fast ~4.8s proxy preview)
    const throttled = buildReplayJob({
      venueId: 'qsla-toronto',
      playId: 'baseline-block',
      backendId: 'hybrid-edge-spot',
      dataLoaderMode: 'sharded-nvdec',
      cameras,
      faults: cleanFaults({ uplinkThrottled: true }),
      nowMs,
    });
    expect(throttled.effectiveBitrateGbps).toBeLessThanOrEqual(1.2);
    expect(throttled.waterfall[0].durationMs).toBeGreaterThan(8000);
    expect(throttled.proxyReadyMs).toBeGreaterThanOrEqual(4500);
    expect(throttled.proxyReadyMs).toBeLessThanOrEqual(5200);

    // 2) DataLoader stall forces naive-random-mp4 penalty even when sharded-nvdec was requested
    const stalled = buildReplayJob({
      venueId: 'qsla-toronto',
      playId: 'corner-three',
      backendId: 'hybrid-edge-spot',
      dataLoaderMode: 'sharded-nvdec',
      cameras,
      faults: cleanFaults({ dataLoaderStalled: true }),
      nowMs,
    });
    expect(stalled.gpuSmUtilPct).toBe(33);
    expect(stalled.estimatedTotalMs).toBeGreaterThan(SLA_BUDGET_MS);

    // 3) Spot preemption: segment-only retry beats 20s SLA while full-clip restart blows SLA by fullRestartPenaltyMs!
    const segOnly = buildReplayJob({
      venueId: 'qsla-toronto',
      playId: 'fast-break-oop',
      backendId: 'hybrid-edge-spot',
      dataLoaderMode: 'sharded-nvdec',
      cameras,
      faults: cleanFaults({ spotPreempted: true, segmentOnlyRetry: true }),
      nowMs,
    });
    const fullRestart = buildReplayJob({
      venueId: 'qsla-toronto',
      playId: 'fast-break-oop',
      backendId: 'hybrid-edge-spot',
      dataLoaderMode: 'sharded-nvdec',
      cameras,
      faults: cleanFaults({ spotPreempted: true, segmentOnlyRetry: false }),
      nowMs,
    });

    expect(segOnly.segments[4].state).toBe('preempted');
    expect(fullRestart.segments[4].state).toBe('preempted');
    expect(segOnly.estimatedTotalMs).toBeLessThan(SLA_BUDGET_MS);
    expect(fullRestart.estimatedTotalMs).toBeGreaterThan(SLA_BUDGET_MS);
    expect(fullRestart.estimatedTotalMs - segOnly.estimatedTotalMs).toBe(
      segOnly.fullRestartPenaltyMs,
    );
    expect(segOnly.fullRestartPenaltyMs).toBeGreaterThan(6000);
  });

  it('computes accurate FinOps comparison showing R2 $0 egress vs CloudFront/Cloud CDN egress', () => {
    const rows = computeFinOpsComparison(DEFAULT_FINOPS_INPUTS);
    expect(rows.length).toBe(4);

    const byId = Object.fromEntries(rows.map((r) => [r.backendId, r]));
    expect(byId['hybrid-edge-spot'].monthlyEgressUsd).toBe(0);
    expect(byId['neocloud-h100-r2'].monthlyEgressUsd).toBe(0);
    expect(byId['aws-p5-ondemand'].monthlyEgressUsd).toBeGreaterThan(1500);
    expect(byId['gcp-a3-spot'].monthlyEgressUsd).toBeGreaterThan(1500);

    // Hybrid edge + spot + R2 should be lowest monthly total TCO
    expect(byId['hybrid-edge-spot'].monthlyTotalUsd).toBeLessThan(
      byId['aws-p5-ondemand'].monthlyTotalUsd,
    );
    expect(byId['hybrid-edge-spot'].monthlyTotalUsd).toBeLessThan(
      byId['gcp-a3-spot'].monthlyTotalUsd,
    );

    // Exact arithmetic reconciliation
    const replaysPerMonth =
      DEFAULT_FINOPS_INPUTS.replaysPerGame * DEFAULT_FINOPS_INPUTS.gamesPerMonth;
    for (const row of rows) {
      expect(row.monthlyTotalUsd).toBeCloseTo(
        row.monthlyComputeUsd + row.monthlyStorageUsd + row.monthlyEgressUsd,
        1,
      );
      expect(row.costPerGameUsd).toBeCloseTo(
        row.monthlyTotalUsd / DEFAULT_FINOPS_INPUTS.gamesPerMonth,
        1,
      );
      expect(row.costPerReplayUsd).toBeCloseTo(row.monthlyTotalUsd / replaysPerMonth, 1);
    }

    // Viral surge test: 5x viewer plays scales AWS egress 5x while keeping R2 at $0!
    const viralRows = computeFinOpsComparison({
      ...DEFAULT_FINOPS_INPUTS,
      viewerPlaysPerReplay: DEFAULT_FINOPS_INPUTS.viewerPlaysPerReplay * 5,
    });
    const viralById = Object.fromEntries(viralRows.map((r) => [r.backendId, r]));
    expect(viralById['hybrid-edge-spot'].monthlyEgressUsd).toBe(0);
    expect(viralById['aws-p5-ondemand'].monthlyEgressUsd).toBeCloseTo(
      byId['aws-p5-ondemand'].monthlyEgressUsd * 5,
      1,
    );

    // Default dataloader report sanity check
    expect(DEFAULT_DATALOADER_REPORT.entries.length).toBe(3);
  });
});
