import React, { useMemo, useState } from 'react';
import { Cloud, DollarSign, FileCode2 } from 'lucide-react';
import { computeFinOpsComparison, DEFAULT_FINOPS_INPUTS } from '@shared/sla-model';
import type { FinOpsInputs } from '@shared/types';

const K8S_SNIPPET = `# infra/k8s/live-replay-platform.yaml (excerpt)
apiVersion: scheduling.k8s.io/v1
kind: PriorityClass
metadata:
  name: live-broadcast-replay
value: 1000000
preemptionPolicy: PreemptLowerPriority
description: "Live arena volumetric replays preempt offline LRM training"
---
apiVersion: batch/v1
kind: Job
metadata:
  name: p4d-replay-segment-runner
spec:
  completionMode: Indexed          # Retries ONLY the preempted 30-frame segment
  completions: 8
  parallelism: 8
  backoffLimitPerIndex: 2
  template:
    spec:
      priorityClassName: live-broadcast-replay
      containers:
        - name: p4d-reconstructor
          resources:
            limits:
              nvidia.com/gpu: "1"`;

const TF_SNIPPET = `# infra/terraform/main.tf (excerpt)
resource "aws_s3_bucket" "raw_arena_capture" {
  bucket = "\${var.project_prefix}-raw-capture-\${var.environment}"
}

# Zero-egress R2 bucket for published binary spatial chunks (viral 2M+ replay views)
resource "cloudflare_r2_bucket" "published_splats" {
  account_id = var.cloudflare_account_id
  name       = "\${var.project_prefix}-published-splats-\${var.environment}"
  location   = "ENAM"
}

resource "aws_eks_node_group" "gpu_spot_burst" {
  capacity_type  = "SPOT"
  instance_types = ["g6e.12xlarge", "p5.48xlarge"]
  scaling_config { desired_size = 2; min_size = 0; max_size = 16 }
}`;

export const FinOpsIaCTab: React.FC = () => {
  const [inputs, setInputs] = useState<FinOpsInputs>(DEFAULT_FINOPS_INPUTS);
  const [iacView, setIacView] = useState<'k8s' | 'terraform'>('k8s');

  const rows = useMemo(() => computeFinOpsComparison(inputs), [inputs]);
  const bestRow = useMemo(
    () => [...rows].sort((a, b) => a.monthlyTotalUsd - b.monthlyTotalUsd)[0],
    [rows],
  );

  return (
    <div className="stack">
      <div className="callout">
        <strong>Hybrid Cloud &amp; Zero-Egress CDN Tradeoff:</strong> Viral sports replays (such as the 2.4M-view Raptors Summer League clip) turn CDN egress into the dominant bill if 100 MB+ uncached MP4s are served from S3/CloudFront. Publishing compact binary spatial chunks (~1.3 MB measured ARNP binary per 4s replay) through <strong>Cloudflare R2 ($0 egress)</strong> with <code>Cache-Control: immutable</code> cuts delivery cost by orders of magnitude while hitting live broadcast SLA.
      </div>

      <div className="card">
        <div className="card-head">
          <div className="card-title">
            <DollarSign size={14} /> Live Sports Workload &amp; Viral Replay Parameters
          </div>
          <span className="pill ok">Lowest Monthly Total: {bestRow.name} (${Math.round(bestRow.monthlyTotalUsd).toLocaleString()}/mo)</span>
        </div>
        <div className="card-body">
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 14 }}>
            <div className="slider-row">
              <div className="slider-head">
                <span>Live Replays / Game</span>
                <strong>{inputs.replaysPerGame}</strong>
              </div>
              <input
                type="range"
                className="range-input"
                min={5}
                max={40}
                step={1}
                value={inputs.replaysPerGame}
                onChange={(e) => setInputs({ ...inputs, replaysPerGame: Number(e.target.value) })}
              />
            </div>

            <div className="slider-row">
              <div className="slider-head">
                <span>Arena Games / Month</span>
                <strong>{inputs.gamesPerMonth}</strong>
              </div>
              <input
                type="range"
                className="range-input"
                min={4}
                max={120}
                step={4}
                value={inputs.gamesPerMonth}
                onChange={(e) => setInputs({ ...inputs, gamesPerMonth: Number(e.target.value) })}
              />
            </div>

            <div className="slider-row">
              <div className="slider-head">
                <span>Clip Length</span>
                <strong>{inputs.clipDurationSec}s</strong>
              </div>
              <input
                type="range"
                className="range-input"
                min={2}
                max={8}
                step={1}
                value={inputs.clipDurationSec}
                onChange={(e) => setInputs({ ...inputs, clipDurationSec: Number(e.target.value) })}
              />
            </div>

            <div className="slider-row">
              <div className="slider-head">
                <span>Viewer Plays / Replay</span>
                <strong>{inputs.viewerPlaysPerReplay.toLocaleString()}</strong>
              </div>
              <input
                type="range"
                className="range-input"
                min={500}
                max={250000}
                step={2500}
                value={inputs.viewerPlaysPerReplay}
                onChange={(e) => setInputs({ ...inputs, viewerPlaysPerReplay: Number(e.target.value) })}
              />
            </div>

            <div className="slider-row">
              <div className="slider-head">
                <span>Broadcast SLA Target</span>
                <strong>{inputs.slaTargetSec}s</strong>
              </div>
              <input
                type="range"
                className="range-input"
                min={10}
                max={30}
                step={1}
                value={inputs.slaTargetSec}
                onChange={(e) => setInputs({ ...inputs, slaTargetSec: Number(e.target.value) })}
              />
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <div className="card-title">
            <Cloud size={14} /> Multi-Cloud Compute, Storage &amp; Egress Comparison
          </div>
        </div>
        <div style={{ overflowX: 'auto' }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Architecture</th>
                <th>GPU Pool</th>
                <th>p50 / p99 SLA</th>
                <th>$/Replay</th>
                <th>Compute / mo</th>
                <th>Storage / mo</th>
                <th>Viewer Egress / mo</th>
                <th>Total / mo</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.backendId}>
                  <td>
                    <div style={{ fontWeight: 600 }}>{r.name}</div>
                    <div style={{ fontSize: 10.5, color: 'var(--muted)' }}>{r.storageEgressStack}</div>
                  </td>
                  <td style={{ color: 'var(--muted)' }}>{r.gpuSpec}</td>
                  <td>
                    <span className={`badge ${r.meetsSla ? 'ok' : 'crit'}`}>
                      {r.p50TurnaroundSec.toFixed(1)}s / {r.p99TurnaroundSec.toFixed(1)}s
                    </span>
                  </td>
                  <td>${r.costPerReplayUsd.toFixed(2)}</td>
                  <td>${Math.round(r.monthlyComputeUsd).toLocaleString()}</td>
                  <td>${Math.round(r.monthlyStorageUsd).toLocaleString()}</td>
                  <td style={{ color: r.monthlyEgressUsd === 0 ? '#6ee7b7' : '#fcd34d' }}>
                    ${Math.round(r.monthlyEgressUsd).toLocaleString()}
                  </td>
                  <td style={{ fontWeight: 700 }}>${Math.round(r.monthlyTotalUsd).toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <div className="card-title">
            <FileCode2 size={14} /> Production Infrastructure-as-Code Manifests (Validated in CI)
          </div>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              className={`btn ${iacView === 'k8s' ? 'btn-primary' : ''}`}
              style={{ padding: '4px 10px', fontSize: 11.5 }}
              onClick={() => setIacView('k8s')}
            >
              Kubernetes Indexed GPU Jobs
            </button>
            <button
              className={`btn ${iacView === 'terraform' ? 'btn-primary' : ''}`}
              style={{ padding: '4px 10px', fontSize: 11.5 }}
              onClick={() => setIacView('terraform')}
            >
              Terraform Hybrid AWS + R2
            </button>
          </div>
        </div>
        <div className="card-body">
          <pre className="code-block">{iacView === 'k8s' ? K8S_SNIPPET : TF_SNIPPET}</pre>
        </div>
      </div>
    </div>
  );
};
