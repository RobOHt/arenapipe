import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Camera,
  Cloud,
  Cpu,
  Layers,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  ServerCrash,
  ShieldCheck,
  WifiOff,
  Zap,
} from 'lucide-react';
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
import { DEFAULT_DATALOADER_REPORT } from '@shared/sla-model';
import { PLAY_PRESETS } from '@shared/splat-codec';
import {
  applyFaultAction,
  fetchBinarySplatSegment,
  fetchDataLoaderBenchmarks,
  fetchSessionState,
  getSessionId,
  mutateCamera,
  startReplayJob,
  switchVenue,
  tickReplayJob,
} from './api';
import { CourtViewport3D } from './components/CourtViewport3D';
import { CameraMatrixTab } from './components/CameraMatrixTab';
import { DataLoaderLabTab } from './components/DataLoaderLabTab';
import { FinOpsIaCTab } from './components/FinOpsIaCTab';

type WorkspaceTab = 'live' | 'cameras' | 'dataloader' | 'finops';

export const App: React.FC = () => {
  const sessionId = useMemo(() => getSessionId(), []);
  const [tab, setTab] = useState<WorkspaceTab>('live');
  const [state, setState] = useState<ArenaSessionState | null>(null);
  const [apiRttMs, setApiRttMs] = useState<number>(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [benchReport, setBenchReport] = useState<DataLoaderBenchmarkReport>(DEFAULT_DATALOADER_REPORT);

  // Replay job launcher selections
  const [selectedPlay, setSelectedPlay] = useState<PlayPresetId>('baseline-block');
  const [selectedBackend, setSelectedBackend] = useState<CloudBackendId>('hybrid-edge-spot');
  const [selectedLoader, setSelectedLoader] = useState<DataLoaderMode>('sharded-nvdec');

  // Playback & real binary chunk streaming state
  const [playing, setPlaying] = useState(true);
  const [frameIndex, setFrameIndex] = useState(110);
  const [segmentsMap, setSegmentsMap] = useState<Record<number, DecodedSplatSegment>>({});
  const [edgeTelemetry, setEdgeTelemetry] = useState({
    ttffMs: null as number | null,
    totalChunkKb: 0,
    lastDecodeMs: 0,
    serverTiming: 'pending',
    cacheControl: 'public, max-age=31536000, immutable',
    colo: 'EDGE',
    chunksLoaded: 0,
  });

  const loadInitial = useCallback(async () => {
    try {
      const [{ data, rttMs }, bench] = await Promise.all([
        fetchSessionState(sessionId),
        fetchDataLoaderBenchmarks().catch(() => null),
      ]);
      setState(data);
      setApiRttMs(rttMs);
      setSelectedPlay(data.activeJob.playId);
      setSelectedBackend(data.activeJob.backendId);
      setSelectedLoader(data.activeJob.dataLoaderMode);
      if (bench?.data) setBenchReport(bench.data);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load ArenaPipe session');
    }
  }, [sessionId]);

  useEffect(() => {
    void loadInitial();
  }, [loadInitial]);

  // Poll Durable Object job tick automatically while a replay job is running
  useEffect(() => {
    if (!state || state.activeJob.status === 'completed') return;
    const timer = window.setInterval(async () => {
      try {
        const { data, rttMs } = await tickReplayJob(sessionId);
        setState(data);
        setApiRttMs(rttMs);
      } catch {
        // transient poll error ignored
      }
    }, 950);
    return () => window.clearInterval(timer);
  }, [state?.activeJob.status, state?.activeJob.jobId, sessionId]);

  // Stream real binary ARNP spatial chunks from the Cloudflare Worker whenever play/quality/degradation changes
  const activePlayId = state?.activeJob.playId ?? 'baseline-block';
  const qualityMode: 'full' | 'proxy' = state?.faults.uplinkThrottled ? 'proxy' : 'full';
  const baselineDegraded = Boolean(state && state.stats.baselineCoveragePct < 75);
  const currentPsnr = state?.stats.estimatedPsnrDb ?? 34.2;

  useEffect(() => {
    if (!state) return;
    let cancelled = false;
    const tStart = performance.now();

    (async () => {
      const nextMap: Record<number, DecodedSplatSegment> = {};
      let totalBytes = 0;
      let firstTtff: number | null = null;
      let lastServerTiming = '';
      let lastCacheControl = '';
      let lastColo = state.serverColo || 'EDGE';
      let lastDecode = 0;

      // Stream all 8 temporal segments in parallel (progressive chunked edge delivery)
      const indices = [0, 1, 2, 3, 4, 5, 6, 7];
      await Promise.all(
        indices.map(async (idx) => {
          const res = await fetchBinarySplatSegment({
            playId: activePlayId,
            segmentIndex: idx,
            quality: qualityMode,
            degraded: baselineDegraded,
            psnrDb: currentPsnr,
          });
          if (cancelled) return;
          if (firstTtff === null) {
            firstTtff = Math.round(performance.now() - tStart);
          }
          nextMap[idx] = res.segment;
          totalBytes += res.transferBytes;
          lastServerTiming = res.serverTiming;
          lastCacheControl = res.cacheControl;
          lastColo = res.colo;
          lastDecode = res.decodeMs;

          setSegmentsMap((prev) => ({ ...prev, [idx]: res.segment }));
        }),
      );

      if (!cancelled) {
        setSegmentsMap(nextMap);
        setEdgeTelemetry({
          ttffMs: firstTtff,
          totalChunkKb: Math.round(totalBytes / 1024),
          lastDecodeMs: lastDecode,
          serverTiming: lastServerTiming,
          cacheControl: lastCacheControl,
          colo: lastColo,
          chunksLoaded: Object.keys(nextMap).length,
        });
      }
    })().catch((e) => {
      if (!cancelled) setError(e instanceof Error ? e.message : 'Binary splat fetch failed');
    });

    return () => {
      cancelled = true;
    };
  }, [activePlayId, qualityMode, baselineDegraded, Math.round(currentPsnr)]);

  // 30fps smooth frame scrubber animation
  const totalFrames = state?.activeJob.totalFrames ?? 240;
  const playingRef = useRef(playing);
  playingRef.current = playing;

  useEffect(() => {
    const id = window.setInterval(() => {
      if (playingRef.current) {
        setFrameIndex((prev) => (prev + 1) % totalFrames);
      }
    }, 33);
    return () => window.clearInterval(id);
  }, [totalFrames]);

  const currentSegIdx = Math.min(7, Math.floor(frameIndex / 30));
  const localFrameIdx = frameIndex % 30;
  const currentDecodedFrame = segmentsMap[currentSegIdx]?.frames[localFrameIdx] ?? null;
  const currentSegment = state?.activeJob.segments[currentSegIdx] ?? null;

  const handleVenueChange = async (venueId: VenueId) => {
    setBusy(true);
    try {
      const { data, rttMs } = await switchVenue(sessionId, venueId);
      setState(data);
      setApiRttMs(rttMs);
    } finally {
      setBusy(false);
    }
  };

  const handleStartJob = async () => {
    setBusy(true);
    try {
      const { data, rttMs } = await startReplayJob(sessionId, {
        playId: selectedPlay,
        backendId: selectedBackend,
        dataLoaderMode: selectedLoader,
      });
      setState(data);
      setApiRttMs(rttMs);
      setFrameIndex(0);
    } finally {
      setBusy(false);
    }
  };

  const handleFault = async (action: FaultAction) => {
    setBusy(true);
    try {
      const { data, rttMs } = await applyFaultAction(sessionId, action);
      setState(data);
      setApiRttMs(rttMs);
      if (action === 'preempt_spot_gpu') {
        setFrameIndex(125); // jump to segment 4 so visual failover is immediately visible
      }
    } finally {
      setBusy(false);
    }
  };

  const handleMutateCamera = async (
    camId: string,
    action: 'toggle_offline' | 'inject_drift' | 'recalibrate' | 'quarantine',
  ) => {
    setBusy(true);
    try {
      const { data, rttMs } = await mutateCamera(sessionId, camId, action);
      setState(data);
      setApiRttMs(rttMs);
    } finally {
      setBusy(false);
    }
  };

  if (!state) {
    return (
      <div style={{ padding: 40, fontFamily: 'var(--font-mono)', color: 'var(--muted)' }}>
        {error ? `Error connecting to ArenaPipe Worker: ${error}` : 'Connecting to ArenaPipe Durable Object control plane...'}
      </div>
    );
  }

  const slaMet = state.activeJob.estimatedTotalMs <= state.activeJob.slaBudgetMs;
  const playMeta = PLAY_PRESETS[state.activeJob.playId];

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-group">
          <div className="brand-mark">A</div>
          <div>
            <div className="brand-title">ArenaPipe // Volumetric Replay Platform</div>
            <div className="brand-sub">
              36-Cam + LiDAR Ingest · Segment-Indexed GPU Failover · Binary Edge Splat Streaming
            </div>
          </div>
        </div>

        <div className="topbar-meta">
          <select
            aria-label="Select arena venue"
            className="select-ctrl"
            value={state.venueId}
            disabled={busy}
            onChange={(e) => void handleVenueChange(e.target.value as VenueId)}
          >
            <option value="qsla-toronto">Venue: Toronto QSLA 36-Cam Lab</option>
            <option value="summer-league-vegas">Venue: NBA Summer League — Las Vegas</option>
          </select>

          <span className={`pill ${slaMet ? 'ok' : 'crit'}`}>
            <span className="pill-dot" />
            SLA {(state.activeJob.estimatedTotalMs / 1000).toFixed(1)}s / {(state.activeJob.slaBudgetMs / 1000).toFixed(0)}s
          </span>

          <span className="pill">
            DO Sync {apiRttMs}ms · Colo {state.serverColo}
          </span>
        </div>
      </header>

      <nav className="tabbar">
        <div className="tabs">
          <button className={`tab-btn ${tab === 'live' ? 'active' : ''}`} onClick={() => setTab('live')}>
            <Layers size={14} /> Live 3D Court &amp; Control Plane
          </button>
          <button className={`tab-btn ${tab === 'cameras' ? 'active' : ''}`} onClick={() => setTab('cameras')}>
            <Camera size={14} /> Camera Rig Matrix ({state.stats.healthyCameras}/{state.stats.totalCameras})
          </button>
          <button className={`tab-btn ${tab === 'dataloader' ? 'active' : ''}`} onClick={() => setTab('dataloader')}>
            <Cpu size={14} /> Training &amp; DataLoader Lab
          </button>
          <button className={`tab-btn ${tab === 'finops' ? 'active' : ''}`} onClick={() => setTab('finops')}>
            <Cloud size={14} /> Multi-Cloud FinOps &amp; IaC
          </button>
        </div>

        <div className="kpi-strip">
          <span>
            Ingest <strong>{state.stats.aggregateIngestGbps.toFixed(2)} Gbps</strong>
          </span>
          <span>
            GPU SM <strong>{state.activeJob.gpuSmUtilPct}%</strong>
          </span>
          <span>
            PSNR <strong>{state.stats.estimatedPsnrDb.toFixed(1)} dB</strong>
          </span>
          <span>
            Replay Cost <strong>${state.activeJob.estimatedCostUsd.toFixed(2)}</strong>
          </span>
        </div>
      </nav>

      <main className="main-wrap">
        {error && (
          <div className="callout" style={{ borderColor: '#ef4444', background: 'rgba(239,68,68,0.12)', marginBottom: 12 }}>
            {error}
          </div>
        )}

        {tab === 'live' && (
          <div className="grid-live">
            {/* LEFT: Interactive 3D Court + Segment Scrubber + Edge Streaming Comparison */}
            <div className="stack">
              <div className="card">
                <CourtViewport3D
                  cameras={state.cameras}
                  frame={currentDecodedFrame}
                  currentSegment={currentSegment}
                  playTitle={playMeta.title}
                  frameIndex={frameIndex}
                  totalFrames={totalFrames}
                  qualityMode={qualityMode}
                  baselineDegraded={baselineDegraded}
                  edgeInfo={{
                    ttffMs: edgeTelemetry.ttffMs,
                    totalChunkKb: edgeTelemetry.totalChunkKb,
                    serverTiming: edgeTelemetry.serverTiming,
                    colo: edgeTelemetry.colo,
                  }}
                />

                <div className="scrubber-bar">
                  <div className="playback-row">
                    <button
                      className="btn"
                      aria-label={playing ? 'Pause replay' : 'Play replay'}
                      onClick={() => setPlaying((p) => !p)}
                    >
                      {playing ? <Pause size={13} /> : <Play size={13} />}
                      {playing ? 'Pause' : 'Play'}
                    </button>
                    <input
                      type="range"
                      aria-label="Replay frame scrubber"
                      className="range-input"
                      min={0}
                      max={totalFrames - 1}
                      value={frameIndex}
                      onChange={(e) => {
                        setPlaying(false);
                        setFrameIndex(Number(e.target.value));
                      }}
                    />
                    <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5, color: 'var(--muted)', minWidth: 88, textAlign: 'right' }}>
                      {(frameIndex / 60).toFixed(2)}s / {(totalFrames / 60).toFixed(1)}s
                    </span>
                  </div>

                  <div className="segment-strip">
                    {state.activeJob.segments.map((seg) => (
                      <button
                        key={seg.index}
                        className={`seg-cell ${seg.state} ${seg.index === currentSegIdx ? 'active' : ''}`}
                        onClick={() => {
                          setFrameIndex(seg.startFrame + 5);
                        }}
                      >
                        <div className="seg-id">
                          <span>S{seg.index}</span>
                          <span>{(seg.totalMs / 1000).toFixed(1)}s</span>
                        </div>
                        <div className="seg-sub">{seg.state}</div>
                        <div className="seg-sub" style={{ color: 'var(--dim)' }}>
                          {seg.assignedPool}
                          {seg.retryCount > 0 ? ` (r${seg.retryCount})` : ''}
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <div className="edge-strip" style={{ marginTop: 0 }}>
                <div className="metric-box">
                  <div className="metric-label">Binary Spatial Payload</div>
                  <div className="metric-val" style={{ color: '#6ee7b7' }}>
                    {edgeTelemetry.totalChunkKb} KB
                  </div>
                  <div className="metric-note">vs 193.6 MB monolithic MP4 (100x+ lighter)</div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Measured Edge TTFF</div>
                  <div className="metric-val">{edgeTelemetry.ttffMs != null ? `${edgeTelemetry.ttffMs} ms` : '...'}</div>
                  <div className="metric-note">Worker decode {edgeTelemetry.lastDecodeMs}ms · {edgeTelemetry.chunksLoaded}/8 chunks</div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">HTTP Edge Cache Policy</div>
                  <div className="metric-val" style={{ fontSize: 12.5, color: '#22d3ee' }}>
                    immutable (1 yr)
                  </div>
                  <div className="metric-note">{edgeTelemetry.serverTiming}</div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Segment Retry Savings</div>
                  <div className="metric-val" style={{ color: state.faults.segmentOnlyRetry ? '#6ee7b7' : '#fca5a5' }}>
                    {state.faults.segmentOnlyRetry
                      ? `-${(state.activeJob.fullRestartPenaltyMs / 1000).toFixed(1)}s`
                      : `+${(state.activeJob.fullRestartPenaltyMs / 1000).toFixed(1)}s`}
                  </div>
                  <div className="metric-note">
                    {state.faults.segmentOnlyRetry ? 'Indexed Job retries 1/8 segments' : 'Full-clip restart enabled'}
                  </div>
                </div>
              </div>
            </div>

            {/* RIGHT: Replay Launcher + Fault Injection Chaos Lab + Stage Waterfall + Event Log */}
            <div className="stack">
              <div className="card">
                <div className="card-head">
                  <div className="card-title">
                    <Zap size={14} /> Dispatch Live Replay Job
                  </div>
                  <span className={`pill ${state.activeJob.status === 'completed' ? 'ok' : 'warn'}`}>
                    {state.activeJob.status.toUpperCase()}
                  </span>
                </div>
                <div className="card-body stack">
                  <div className="field">
                    <label>Captured Arena Play (60fps, 8 Indexed Segments)</label>
                    <select
                      className="select-ctrl"
                      value={selectedPlay}
                      onChange={(e) => setSelectedPlay(e.target.value as PlayPresetId)}
                    >
                      <option value="baseline-block">Q4 00:08.4 — Baseline Block (Raptors Summer League style)</option>
                      <option value="corner-three">Q2 04:12.0 — Corner 3 Biomechanics Capture</option>
                      <option value="fast-break-oop">Q3 07:45.2 — Transition Alley-Oop</option>
                    </select>
                  </div>

                  <div className="form-grid">
                    <div className="field">
                      <label>GPU Compute Pool</label>
                      <select
                        className="select-ctrl"
                        value={selectedBackend}
                        onChange={(e) => setSelectedBackend(e.target.value as CloudBackendId)}
                      >
                        <option value="hybrid-edge-spot">Hybrid On-Prem + AWS Spot</option>
                        <option value="aws-p5-ondemand">AWS p5 On-Demand</option>
                        <option value="gcp-a3-spot">GCP a3-highgpu Spot</option>
                        <option value="neocloud-h100-r2">GPU Neocloud H100 + R2</option>
                      </select>
                    </div>
                    <div className="field">
                      <label>Multi-View DataLoader</label>
                      <select
                        className="select-ctrl"
                        value={selectedLoader}
                        onChange={(e) => setSelectedLoader(e.target.value as DataLoaderMode)}
                      >
                        <option value="sharded-nvdec">Sharded + NVDEC Prefetch</option>
                        <option value="sharded-cpu">Sharded CPU Decode</option>
                        <option value="naive-random-mp4">Naive Random-Seek MP4</option>
                      </select>
                    </div>
                  </div>

                  <button className="btn btn-primary" disabled={busy} onClick={() => void handleStartJob()}>
                    <RefreshCw size={13} /> Run Live 8-Segment Reconstruction Job
                  </button>
                </div>
              </div>

              <div className="card">
                <div className="card-head">
                  <div className="card-title">
                    <AlertTriangle size={14} /> Live Chaos &amp; Fault Injection (Durable Object)
                  </div>
                  <button
                    className="btn btn-ok"
                    style={{ padding: '4px 9px', fontSize: 11 }}
                    disabled={busy}
                    onClick={() => void handleFault('heal_all')}
                  >
                    <ShieldCheck size={12} /> Heal All
                  </button>
                </div>
                <div className="card-body stack">
                  <div className="fault-grid">
                    <button
                      className={`fault-btn ${state.faults.baselineCamsDropped ? 'active' : ''}`}
                      disabled={busy}
                      onClick={() => void handleFault('drop_baseline_cams')}
                    >
                      <span className="fault-title">
                        <Camera size={12} /> Drop 4 Baseline Cams
                      </span>
                      <span className="fault-desc">Triggers camera-check &amp; degrades baseline splats</span>
                    </button>

                    <button
                      className={`fault-btn ${state.faults.spotPreempted ? 'active' : ''}`}
                      disabled={busy}
                      onClick={() => void handleFault('preempt_spot_gpu')}
                    >
                      <span className="fault-title">
                        <ServerCrash size={12} /> Preempt Spot GPU
                      </span>
                      <span className="fault-desc">Kills Segment S4 worker &amp; triggers standby failover</span>
                    </button>

                    <button
                      className={`fault-btn ${state.faults.ptpDriftInjected ? 'active-warn' : ''}`}
                      disabled={busy}
                      onClick={() => void handleFault('inject_ptp_drift')}
                    >
                      <span className="fault-title">
                        <Activity size={12} /> Inject PTP Drift
                      </span>
                      <span className="fault-desc">Pushes 3 upper-bowl rigs &gt;400 µs &amp; quarantines</span>
                    </button>

                    <button
                      className={`fault-btn ${state.faults.uplinkThrottled ? 'active-warn' : ''}`}
                      disabled={busy}
                      onClick={() => void handleFault('throttle_uplink')}
                    >
                      <span className="fault-title">
                        <WifiOff size={12} /> Throttle Uplink 1.2G
                      </span>
                      <span className="fault-desc">Switches stream to proxy-first adaptive ingest</span>
                    </button>

                    <button
                      className={`fault-btn ${state.faults.dataLoaderStalled ? 'active' : ''}`}
                      disabled={busy}
                      onClick={() => void handleFault('stall_dataloader')}
                    >
                      <span className="fault-title">
                        <Cpu size={12} /> Stall DataLoader
                      </span>
                      <span className="fault-desc">Simulates random-seek MP4 CPU decode starvation</span>
                    </button>

                    <button
                      className={`fault-btn ${!state.faults.segmentOnlyRetry ? 'active-warn' : ''}`}
                      disabled={busy}
                      onClick={() => void handleFault('toggle_retry_strategy')}
                    >
                      <span className="fault-title">
                        <RotateCcw size={12} /> {state.faults.segmentOnlyRetry ? 'Retry: Segment-Only' : 'Retry: Full Restart'}
                      </span>
                      <span className="fault-desc">Toggle K8s Indexed retry vs full-clip restart</span>
                    </button>
                  </div>
                </div>
              </div>

              <div className="card">
                <div className="card-head">
                  <div className="card-title">
                    <Activity size={14} /> Critical Path Waterfall (Broadcast SLA {(state.activeJob.slaBudgetMs / 1000).toFixed(0)}s)
                  </div>
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--muted)' }}>
                    Proxy preview: {(state.activeJob.proxyReadyMs / 1000).toFixed(1)}s
                  </span>
                </div>
                <div className="card-body">
                  <div className="waterfall-list">
                    {state.activeJob.waterfall.map((stage) => {
                      const pct = Math.min(100, Math.round((stage.durationMs / stage.budgetMs) * 100));
                      return (
                        <div className="wf-row" key={stage.id}>
                          <div className="wf-top">
                            <span>{stage.label}</span>
                            <span>
                              <strong>{(stage.durationMs / 1000).toFixed(2)}s</strong> / {(stage.budgetMs / 1000).toFixed(1)}s
                            </span>
                          </div>
                          <div className="wf-track">
                            <div className={`wf-fill ${stage.status}`} style={{ width: `${pct}%` }} />
                          </div>
                          <div style={{ fontSize: 10.5, color: 'var(--dim)' }}>{stage.detail}</div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>

              <div className="card">
                <div className="card-head">
                  <div className="card-title">Control Plane Event Stream</div>
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5, color: 'var(--dim)' }}>
                    SQLite DO · {state.events.length} events
                  </span>
                </div>
                <div className="card-body">
                  <div className="event-log">
                    {[...state.events].reverse().slice(0, 12).map((ev) => (
                      <div className={`event-row ${ev.level}`} key={ev.id}>
                        <span className="event-src">[{ev.source}]</span>
                        <span>{ev.message}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {tab === 'cameras' && (
          <CameraMatrixTab state={state} busy={busy} onMutateCamera={(id, act) => void handleMutateCamera(id, act)} />
        )}

        {tab === 'dataloader' && <DataLoaderLabTab report={benchReport} />}

        {tab === 'finops' && <FinOpsIaCTab />}
      </main>
    </div>
  );
};
