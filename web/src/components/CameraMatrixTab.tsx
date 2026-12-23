import React, { useMemo, useState } from 'react';
import { Camera, Radio, RefreshCw, ShieldAlert } from 'lucide-react';
import type { ArenaSessionState, CameraZone } from '@shared/types';

interface Props {
  state: ArenaSessionState;
  busy: boolean;
  onMutateCamera: (camId: string, action: 'toggle_offline' | 'inject_drift' | 'recalibrate' | 'quarantine') => void;
}

const ZONES: { id: 'all' | CameraZone; label: string }[] = [
  { id: 'all', label: 'All 40 Sensors' },
  { id: 'baseline-north', label: 'Baseline North' },
  { id: 'baseline-south', label: 'Baseline South' },
  { id: 'sideline-east', label: 'Sideline East' },
  { id: 'sideline-west', label: 'Sideline West' },
  { id: 'upper-bowl', label: 'Upper Bowl + LiDAR' },
];

export const CameraMatrixTab: React.FC<Props> = ({ state, busy, onMutateCamera }) => {
  const [zone, setZone] = useState<'all' | CameraZone>('all');

  const filtered = useMemo(
    () => (zone === 'all' ? state.cameras : state.cameras.filter((c) => c.zone === zone)),
    [state.cameras, zone],
  );

  return (
    <div className="stack">
      <div className="edge-strip" style={{ marginTop: 0 }}>
        <div className="metric-box">
          <div className="metric-label">Active RGB Cameras</div>
          <div className="metric-val">
            {state.stats.healthyCameras} / {state.stats.totalCameras}
          </div>
          <div className="metric-note">Auto-quarantine gate: PTP &gt; 400 µs or reproj &gt; 1.8 px</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Corner LiDAR Units</div>
          <div className="metric-val">
            {state.stats.healthyLidars} / {state.stats.totalLidars}
          </div>
          <div className="metric-note">Synchronized depth priors for feed-forward LRM</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Aggregate Arena Ingest</div>
          <div className="metric-val">{state.stats.aggregateIngestGbps.toFixed(2)} Gbps</div>
          <div className="metric-note">H.265 / AV1 NVENC streams + LiDAR point packets</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Max PTP Offset / Mean Reproj</div>
          <div className="metric-val">
            {state.stats.maxPtpOffsetUs} µs · {state.stats.meanReprojPx.toFixed(2)} px
          </div>
          <div className="metric-note">Estimated court reconstruction PSNR: {state.stats.estimatedPsnrDb.toFixed(1)} dB</div>
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <div className="card-title">
            <Camera size={14} /> Arena Capture Rig Matrix ({state.venueName})
          </div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {ZONES.map((z) => (
              <button
                key={z.id}
                className={`btn ${zone === z.id ? 'btn-primary' : ''}`}
                style={{ padding: '4px 9px', fontSize: 11.5 }}
                onClick={() => setZone(z.id)}
              >
                {z.label}
              </button>
            ))}
          </div>
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Sensor ID</th>
                <th>Type</th>
                <th>Zone</th>
                <th>Position (m)</th>
                <th>PTP Offset</th>
                <th>Reproj Error</th>
                <th>Bitrate</th>
                <th>Status</th>
                <th>Live Control (Durable Object)</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((cam) => (
                <tr key={cam.id}>
                  <td style={{ fontWeight: 600 }}>{cam.id}</td>
                  <td>
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                      {cam.kind === 'lidar' ? <Radio size={12} color="#a855f7" /> : <Camera size={12} color="#22d3ee" />}
                      {cam.kind.toUpperCase()}
                    </span>
                  </td>
                  <td style={{ color: 'var(--muted)' }}>{cam.zone}</td>
                  <td style={{ color: 'var(--muted)' }}>
                    ({cam.position[0].toFixed(1)}, {cam.position[1].toFixed(1)}, {cam.position[2].toFixed(1)})
                  </td>
                  <td style={{ color: cam.ptpOffsetUs > 400 ? '#fca5a5' : 'var(--text)' }}>{cam.ptpOffsetUs} µs</td>
                  <td style={{ color: cam.reprojErrorPx > 1.8 ? '#fcd34d' : 'var(--text)' }}>
                    {cam.reprojErrorPx.toFixed(2)} px
                  </td>
                  <td>{cam.bitrateMbps} Mbps</td>
                  <td>
                    <span className={`badge ${cam.status}`}>{cam.status.toUpperCase()}</span>
                    {cam.quarantineReason && (
                      <div style={{ fontSize: 10, color: 'var(--muted)', marginTop: 2 }}>{cam.quarantineReason}</div>
                    )}
                  </td>
                  <td>
                    <div style={{ display: 'flex', gap: 5 }}>
                      {cam.status === 'healthy' ? (
                        <>
                          <button
                            className="btn btn-warn"
                            style={{ padding: '3px 7px', fontSize: 11 }}
                            disabled={busy}
                            onClick={() => onMutateCamera(cam.id, 'inject_drift')}
                          >
                            <ShieldAlert size={11} /> Drift
                          </button>
                          <button
                            className="btn btn-danger"
                            style={{ padding: '3px 7px', fontSize: 11 }}
                            disabled={busy}
                            onClick={() => onMutateCamera(cam.id, 'toggle_offline')}
                          >
                            Drop
                          </button>
                        </>
                      ) : (
                        <button
                          className="btn btn-ok"
                          style={{ padding: '3px 8px', fontSize: 11 }}
                          disabled={busy}
                          onClick={() => onMutateCamera(cam.id, 'recalibrate')}
                        >
                          <RefreshCw size={11} /> Recalibrate
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
