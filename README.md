# ArenaPipe — Volumetric Sports Replay Control Plane & Edge Splat Streamer

**Live Demo:** [https://arenapipe.robinzhongsh2.workers.dev](https://arenapipe.robinzhongsh2.workers.dev)

![ArenaPipe Live 3D Court and Platform Control Plane](docs/uat/01-live-3d-court.png)

## Why I Built This

While exploring [Peripheral Labs](https://www.peripheral.so/) and their NBA Summer League volumetric replays, two concrete platform infrastructure constraints stood out:

1. **Progressive spatial delivery vs. monolithic video:** The public site currently delivers 193.6 MB of progressive AV1 video (`17.6 MB` proxy taking ~10.9s + `90.8 MB` 4K base + `85.2 MB` tail) with `Cache-Control: public, max-age=0, must-revalidate`, while the interactive viewer (`app.peripheral.so`) is allowlist-gated for internal and league partners. Serving quantized binary spatial chunks (`ARNP v1`) with immutable edge caching cuts a 4.0-second 60fps 3D replay to **1,303 KB total** with sub-100ms Time-to-First-Frame (TTFF) and full free-viewpoint camera navigation.
2. **Turning a volumetric demo into live broadcast infrastructure:** Operating 36 synchronized arena cameras + 4 LiDARs under a tight ~20-second live-broadcast replay SLA requires automated PTP/calibration camera quarantine, multi-view DataLoader throughput that does not starve GPUs, Kubernetes `Indexed` segment-only failover on Spot GPU preemption, and zero-egress edge storage (Cloudflare R2) when a highlight clip draws millions of views.

**ArenaPipe** is a working control plane, binary spatial chunk streamer, Python multi-view DataLoader benchmark, and Terraform/Kubernetes IaC reference built around those exact systems tradeoffs.

## What It Does

- **Cloudflare Worker + SQLite Durable Object Control Plane (`worker/`):**
  - Persists per-session arena state (`ArenaSessionDO`) across 36 RGB cameras + 4 corner LiDARs, live 8-segment replay jobs, fault injection state, and a live control-plane event stream.
  - Streams real binary `ARNP v1` volumetric replay chunks (`GET /api/segments/:idx/splat`, `166,832 bytes` per 30-frame segment, `1,303 KB` full 240-frame play) with `Cache-Control: public, max-age=31536000, immutable`, deterministic `ETag` (`304 Not Modified`), and real `Server-Timing` + `X-ArenaPipe-Colo` headers.
- **Interactive WebGL2 3D Court & Live Chaos Injection (`web/`):**
  - Renders a regulation NBA court (`28.65m x 15.24m`), 40 positioned sensor rigs with live health-colored 3D viewing frustums, and 6 animated players reconstructed from decoded binary `ARNP` Gaussian splat clouds + 17-joint biomechanics skeletons.
  - Supports real Durable Object chaos mutations: drop baseline cameras (triggers camera-check quarantine & degrades baseline coverage/PSNR), inject PTP clock drift (>400 us), preempt a Spot GPU mid-segment (comparing segment-only failover on warm standby vs. monolithic full-clip restart), throttle arena uplink to 1.2 Gbps (adaptive proxy-first streaming), and stall the multi-view DataLoader.
- **Real Python Multi-View Video DataLoader Benchmark (`python/`):**
  - Runnable zero-dependency benchmark (`python3 python/dataloader_bench.py`) measuring 36-camera synchronized frame loading across three storage/decode strategies, plus `MultiViewSyncValidator` (PTP `<= 400 us`) and shape-invariant `CameraQuarantineFilter`.
- **Production Multi-Cloud Terraform & Kubernetes GPU Manifests (`infra/`):**
  - Hybrid AWS EKS (Spot `g6e`/`p5` burst + On-Demand warm standby) + SQS FIFO + Cloudflare R2 zero-egress Terraform module (`infra/terraform/`).
  - Kubernetes `PriorityClass` (`live-broadcast-replay` preempting offline foundation training), `completionMode: Indexed` 8-segment GPU `Job` (`backoffLimitPerIndex: 2`), KEDA SQS autoscaling, `PodDisruptionBudget`, and Prometheus SLA alert rules (`infra/k8s/live-replay-platform.yaml`).

## Real Measured Multi-View DataLoader Benchmark

Measured locally on Apple M6 (12 cores, macOS arm64, Python 3.9.6) over `36 cameras x 32 timestamps = 1,152 frames` (`64 KB` compressed tiles, ~73.7 MB on disk) via `python3 python/dataloader_bench.py --out-json python/benchmark_results.json`:

| Strategy | Throughput (Cam-FPS) | p50 Batch (ms) | p95 Batch (ms) | I/O (MB/s) | Est. GPU SM Util | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Random-Seek MP4 (36 streams) | 5,432.9 | 7.46 | 7.72 | 339.6 | 37.6% | 1.00x |
| Contiguous Binary Shards + CPU Decode | 11,732.5 | 3.06 | 3.09 | 733.3 | 56.6% | 2.16x |
| Contiguous Shards + Prefetch Ring + NVDEC DMA | 140,598.6 | 0.19 | 0.50 | 8,787.4 | 94.1% | 25.88x |

## How It Was Tested

### Automated Verification
- **TypeScript + Worker + Durable Object + ARNP Codec (Vitest):** `npm test` — 16/16 passing (`splat-codec.test.ts`, `sla-model.test.ts`, `worker-do.test.ts`).
- **Strict Type Checking & Production Bundle:** `npm run build` — `tsc --noEmit` passes on both `tsconfig.worker.json` and `tsconfig.web.json`; Vite production bundle compiles cleanly.
- **Python Benchmark & Sync/Quarantine Suite:** `python3 -m unittest discover -s python -v` — 9/9 passing (byte-for-byte 36-camera shard roundtrips, CRC32/magic validation, PTP drift rejection, shape-invariant camera quarantine, automatic temp cleanup).
- **Infrastructure-as-Code Static Validator:** `python3 infra/validate_infra.py` — 14/14 passing (balanced HCL syntax, 23/23 variable references, 26 Terraform resources, 11 parsed K8s YAML documents, `PriorityClass`/`Indexed` GPU Job/KEDA/PDB/Prometheus checks, secret scan).

### Live End-to-End UAT (`https://arenapipe.robinzhongsh2.workers.dev`)
All core user flows were exercised live against the deployed Cloudflare Worker (`YYZ` edge colo) and verified visually:

1. **Live 3D Court & Binary Edge Streaming (`docs/uat/01-live-3d-court.png`):** Verified 8/8 binary `ARNP` chunks (`1,303 KB` total, `166,832 B/chunk`, `Cache-Control: public, max-age=31536000, immutable`, `21 ms` TTFF, `60 FPS` WebGL2).
2. **Chaos Fault Injection & Spot GPU Segment Failover (`docs/uat/02-chaos-failover.png`):** Dropped 4 baseline cameras and preempted Segment S4; verified red baseline frustums, degraded coverage heatmap (`PSNR 36.6 -> 33.1 dB`), and automatic failover of Segment S4 to `gcp-standby-a3 (r1)` saving 7.3s vs. full-clip restart.
3. **Live Multi-Segment Job Dispatch & Camera Presets (`docs/uat/06-alley-oop-live-job.png`):** Dispatched `Q3 07:45.2 — Transition Alley-Oop`, verified live Durable Object segment transitions (`queued -> ingesting -> decoding -> published`), reverse-chronological event stream, and `Baseline Low` camera preset.
4. **40-Sensor Camera Rig Matrix (`docs/uat/03-camera-matrix.png`):** Injected PTP/reprojection drift on `CAM-01` (`645 us`, `2.34 px`), verified automatic `QUARANTINED` state, and confirmed one-click `Recalibrate` restored `36/36` healthy cameras.
5. **Training & DataLoader Lab (`docs/uat/04-dataloader-lab.png`):** Verified live `/api/benchmarks/dataloader` hydration and DDP/FSDP cluster storage & epoch scaling calculator.
6. **Multi-Cloud FinOps & IaC Viewer (`docs/uat/05-finops-iac.png`):** Verified Hybrid Edge + R2 (`$0` egress) vs. AWS P5/CloudFront (`$2,892/mo` egress) comparison and interactive K8s/Terraform manifest inspection.

| Chaos Failover & Degraded Coverage | Live Job Dispatch (Baseline Low) |
| :---: | :---: |
| ![Chaos Failover](docs/uat/02-chaos-failover.png) | ![Live Alley-Oop Job](docs/uat/06-alley-oop-live-job.png) |

| Camera Rig Matrix | Multi-Cloud FinOps & IaC |
| :---: | :---: |
| ![Camera Matrix](docs/uat/03-camera-matrix.png) | ![FinOps and IaC](docs/uat/05-finops-iac.png) |

## Running Locally

```bash
npm install
npm test
npm run test:python
npm run build
npx wrangler dev
```
