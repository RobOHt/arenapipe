import React, { useMemo, useState } from 'react';
import { Cpu, HardDrive, Zap } from 'lucide-react';
import type { DataLoaderBenchmarkReport } from '@shared/types';

interface Props {
  report: DataLoaderBenchmarkReport;
}

export const DataLoaderLabTab: React.FC<Props> = ({ report }) => {
  const [cameras, setCameras] = useState(36);
  const [gpuCount, setGpuCount] = useState(16);
  const [resScale, setResScale] = useState<'1080p' | '4k'>('4k');
  const [strategy, setStrategy] = useState<'naive-random-mp4' | 'sharded-cpu' | 'sharded-nvdec'>('sharded-nvdec');

  const maxFps = Math.max(...report.entries.map((e) => e.throughputFps), 1);

  const clusterModel = useMemo(() => {
    const entry = report.entries.find((e) => e.strategyId === strategy) ?? report.entries[0];
    const mbPerCompressedFrame = resScale === '4k' ? 0.34 : 0.11;
    const rawSampleMb = cameras * mbPerCompressedFrame;
    const targetBatchesPerSecPerGpu = resScale === '4k' ? 2.4 : 5.5;
    const requiredStorageGbSec = (gpuCount * targetBatchesPerSecPerGpu * rawSampleMb) / 1024;
    const utilFactor = entry.estimatedGpuSmUtilPct / 100;
    const effectiveSamplesPerSec = gpuCount * targetBatchesPerSecPerGpu * utilFactor;
    const framesPerEpoch = 180000; // 50 minutes of 60fps multi-view arena games
    const epochMinutes = framesPerEpoch / Math.max(effectiveSamplesPerSec * 60, 1);
    const wastedGpuHrPerEpoch = (epochMinutes / 60) * gpuCount * (1 - utilFactor);

    return {
      entry,
      rawSampleMb,
      requiredStorageGbSec,
      effectiveSamplesPerSec,
      epochMinutes,
      wastedGpuHrPerEpoch,
    };
  }, [cameras, gpuCount, resScale, strategy, report]);

  return (
    <div className="stack">
      <div className="callout">
        <strong>Why Multi-View Video Data Loading Bottlenecks 3D/4D Foundation Training:</strong> One synchronized basketball timestamp spans{' '}
        <strong>{cameras} camera views</strong>. Random-seeking individual MP4/JPEG files triggers {cameras}x file opens and CPU decode stalls per step, starving H100 SMs down to ~33% utilization. Contiguous timestamp-sharded binary packs (WebDataset pattern) paired with prefetched GPU NVDEC decode sustain &gt;90% GPU utilization.
      </div>

      <div className="two-col">
        <div className="card">
          <div className="card-head">
            <div className="card-title">
              <HardDrive size={14} /> Real Measured Local Benchmark (python/dataloader_bench.py)
            </div>
            <span className="pill">
              {report.cameraCount} cams × {report.framesPerCamera} timestamps ({report.totalFrames} frames)
            </span>
          </div>
          <div className="card-body">
            <div className="bar-chart">
              {report.entries.map((item) => {
                const pct = Math.min(100, Math.round((item.throughputFps / maxFps) * 100));
                const tone =
                  item.strategyId === 'sharded-nvdec'
                    ? 'ok'
                    : item.strategyId === 'sharded-cpu'
                      ? 'warn'
                      : 'critical';
                return (
                  <div className="bar-item" key={item.strategyId}>
                    <div className="bar-head">
                      <span>{item.label}</span>
                      <span>
                        <strong>{item.throughputFps.toLocaleString()} frames/s</strong> ({item.speedupVsNaive.toFixed(1)}x)
                      </span>
                    </div>
                    <div className="wf-track" style={{ height: 11 }}>
                      <div className={`wf-fill ${tone}`} style={{ width: `${pct}%` }} />
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--muted)' }}>
                      <span>
                        p50 {item.p50BatchMs.toFixed(1)}ms · p95 {item.p95BatchMs.toFixed(1)}ms · {item.ioMbPerSec.toFixed(0)} MB/s
                      </span>
                      <span>Est. GPU SM Util: {item.estimatedGpuSmUtilPct}%</span>
                    </div>
                  </div>
                );
              })}
            </div>

            <div style={{ marginTop: 14, fontSize: 11.5, color: 'var(--muted)', fontFamily: 'var(--font-mono)' }}>
              Measured on {report.measuredOn} · Reproducible via: <code>python3 python/dataloader_bench.py</code>
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-head">
            <div className="card-title">
              <Cpu size={14} /> Distributed PyTorch DDP / FSDP Cluster Saturation Calculator
            </div>
            <span className={`pill ${clusterModel.entry.estimatedGpuSmUtilPct >= 85 ? 'ok' : clusterModel.entry.estimatedGpuSmUtilPct >= 60 ? 'warn' : 'crit'}`}>
              SM Util {clusterModel.entry.estimatedGpuSmUtilPct}%
            </span>
          </div>
          <div className="card-body stack">
            <div className="form-grid">
              <div className="field">
                <label>DataLoader Strategy</label>
                <select
                  className="select-ctrl"
                  value={strategy}
                  onChange={(e) => setStrategy(e.target.value as typeof strategy)}
                >
                  <option value="sharded-nvdec">Sharded Binary + NVDEC Prefetch</option>
                  <option value="sharded-cpu">Contiguous Shards (CPU Decode)</option>
                  <option value="naive-random-mp4">Naive Random-Seek Per-Camera MP4</option>
                </select>
              </div>
              <div className="field">
                <label>Capture Resolution</label>
                <select className="select-ctrl" value={resScale} onChange={(e) => setResScale(e.target.value as '1080p' | '4k')}>
                  <option value="4k">4K (3840×2160 AV1/H.265)</option>
                  <option value="1080p">1080p (1920×1080 H.265)</option>
                </select>
              </div>
            </div>

            <div className="slider-row">
              <div className="slider-head">
                <span>Synchronized Cameras per Sample</span>
                <strong>{cameras} views</strong>
              </div>
              <input
                type="range"
                className="range-input"
                min={16}
                max={64}
                step={4}
                value={cameras}
                onChange={(e) => setCameras(Number(e.target.value))}
              />
            </div>

            <div className="slider-row">
              <div className="slider-head">
                <span>Distributed Training Cluster Size (H100 GPUs)</span>
                <strong>{gpuCount} GPUs ({Math.max(1, Math.ceil(gpuCount / 8))} nodes)</strong>
              </div>
              <input
                type="range"
                className="range-input"
                min={8}
                max={64}
                step={8}
                value={gpuCount}
                onChange={(e) => setGpuCount(Number(e.target.value))}
              />
            </div>

            <div className="edge-strip" style={{ gridTemplateColumns: 'repeat(2, 1fr)', marginTop: 4 }}>
              <div className="metric-box">
                <div className="metric-label">Required Storage Throughput</div>
                <div className="metric-val">{clusterModel.requiredStorageGbSec.toFixed(2)} GB/s</div>
                <div className="metric-note">{clusterModel.rawSampleMb.toFixed(1)} MB compressed per multi-view step</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">50-Min Arena Epoch Time</div>
                <div className="metric-val">{clusterModel.epochMinutes.toFixed(1)} min</div>
                <div className="metric-note">
                  Idle GPU waste: <strong style={{ color: clusterModel.wastedGpuHrPerEpoch > 5 ? '#fca5a5' : '#6ee7b7' }}>{clusterModel.wastedGpuHrPerEpoch.toFixed(1)} GPU-hrs/epoch</strong>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <div className="card-title">
            <Zap size={14} /> Multi-View Pipeline Design Patterns Included in Repo
          </div>
        </div>
        <div className="card-body">
          <table className="data-table">
            <thead>
              <tr>
                <th>Component</th>
                <th>File in Repository</th>
                <th>What It Validates / Solves</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Timestamp-Aligned Binary Sharding</td>
                <td><code>python/dataloader_bench.py</code></td>
                <td>Packs all 36 synchronized camera frames per timestamp into single contiguous sequential reads instead of 36 random file opens.</td>
              </tr>
              <tr>
                <td>PTP Drift &amp; Camera Quarantine Filter</td>
                <td><code>python/dataloader_bench.py</code></td>
                <td>Verifies hardware PTP offset &lt;= 400 µs per timestamp and masks drifted/offline cameras cleanly without breaking collated batch shapes.</td>
              </tr>
              <tr>
                <td>Automated Unit Test Suite</td>
                <td><code>python/test_dataloader_bench.py</code></td>
                <td>Tests byte-for-byte shard roundtrips, drift rejection, quarantine masking, and verifies NVDEC prefetch speedup over naive random seeks.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
