import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { CameraNode, DecodedSplatFrame, ReplaySegment } from '@shared/types';
import { SKELETON_BONES } from '@shared/splat-codec';

type CameraPreset = 'orbit-action' | 'baseline-low' | 'broadcast-mid' | 'overhead';

interface Props {
  cameras: CameraNode[];
  frame: DecodedSplatFrame | null;
  currentSegment: ReplaySegment | null;
  playTitle: string;
  frameIndex: number;
  totalFrames: number;
  qualityMode: 'full' | 'proxy';
  baselineDegraded: boolean;
  edgeInfo: {
    ttffMs: number | null;
    totalChunkKb: number;
    serverTiming: string;
    colo: string;
  };
}

function createGaussianSpriteTexture(): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(size / 2, size / 2, 1, size / 2, size / 2, size / 2);
  grad.addColorStop(0, 'rgba(255,255,255,1)');
  grad.addColorStop(0.35, 'rgba(255,255,255,0.82)');
  grad.addColorStop(0.7, 'rgba(255,255,255,0.22)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function createCourtTexture(): THREE.CanvasTexture {
  const w = 1024;
  const h = 544;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;

  // Hardwood planks
  ctx.fillStyle = '#a97442';
  ctx.fillRect(0, 0, w, h);
  for (let y = 0; y < h; y += 8) {
    ctx.fillStyle = y % 16 === 0 ? 'rgba(255,220,175,0.06)' : 'rgba(40,20,5,0.06)';
    ctx.fillRect(0, y, w, 8);
  }

  // Dark apron around court
  ctx.strokeStyle = '#181c24';
  ctx.lineWidth = 22;
  ctx.strokeRect(11, 11, w - 22, h - 22);

  // Inner boundary
  const padX = 28;
  const padY = 24;
  const cw = w - padX * 2;
  const ch = h - padY * 2;

  // Keys (painted areas)
  const keyW = cw * (5.79 / 28.65);
  const keyH = ch * (4.88 / 15.24);
  ctx.fillStyle = '#991b1b';
  ctx.fillRect(padX, h / 2 - keyH / 2, keyW, keyH);
  ctx.fillRect(w - padX - keyW, h / 2 - keyH / 2, keyW, keyH);

  // Lines
  ctx.strokeStyle = '#f8fafc';
  ctx.lineWidth = 3;
  ctx.strokeRect(padX, padY, cw, ch);

  // Center line & circle
  ctx.beginPath();
  ctx.moveTo(w / 2, padY);
  ctx.lineTo(w / 2, h - padY);
  ctx.stroke();

  const centerR = ch * (1.83 / 15.24);
  ctx.beginPath();
  ctx.arc(w / 2, h / 2, centerR, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(153, 27, 27, 0.72)';
  ctx.fill();
  ctx.stroke();

  // Center logo ring
  ctx.fillStyle = '#ffffff';
  ctx.font = 'bold 20px sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('PERIPHERAL', w / 2, h / 2 - 8);
  ctx.font = '600 11px monospace';
  ctx.fillStyle = '#fca5a5';
  ctx.fillText('36-CAM VOLUMETRIC LAB', w / 2, h / 2 + 12);

  // Keys outline & free throw circles
  ctx.strokeStyle = '#f8fafc';
  ctx.strokeRect(padX, h / 2 - keyH / 2, keyW, keyH);
  ctx.strokeRect(w - padX - keyW, h / 2 - keyH / 2, keyW, keyH);
  ctx.beginPath();
  ctx.arc(padX + keyW, h / 2, keyH / 2, -Math.PI / 2, Math.PI / 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(w - padX - keyW, h / 2, keyH / 2, Math.PI / 2, (Math.PI * 3) / 2);
  ctx.stroke();

  // 3-point arcs
  const threeR = cw * (7.24 / 28.65);
  const leftHoopX = padX + cw * (1.575 / 28.65);
  const rightHoopX = w - padX - cw * (1.575 / 28.65);

  ctx.beginPath();
  ctx.arc(leftHoopX, h / 2, threeR, -1.18, 1.18);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(rightHoopX, h / 2, threeR, Math.PI - 1.18, Math.PI + 1.18);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(canvas);
  tex.anisotropy = 4;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function sensorColor(status: CameraNode['status'], kind: CameraNode['kind']): number {
  if (status === 'offline') return 0xef4444;
  if (status === 'quarantined' || status === 'ptp-drift' || status === 'calib-error') return 0xf59e0b;
  return kind === 'lidar' ? 0xa855f7 : 0x22d3ee;
}

export const CourtViewport3D: React.FC<Props> = ({
  cameras,
  frame,
  currentSegment,
  playTitle,
  frameIndex,
  totalFrames,
  qualityMode,
  baselineDegraded,
  edgeInfo,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [preset, setPreset] = useState<CameraPreset>('orbit-action');
  const [showSplats, setShowSplats] = useState(true);
  const [showSkeletons, setShowSkeletons] = useState(true);
  const [showFrustums, setShowFrustums] = useState(true);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [fpsDisplay, setFpsDisplay] = useState(60);

  // Refs to mutable Three.js objects
  const sceneRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    splatPoints: THREE.Points;
    splatGeo: THREE.BufferGeometry;
    skeletonLines: THREE.LineSegments;
    skeletonGeo: THREE.BufferGeometry;
    ballMesh: THREE.Mesh;
    ballShadow: THREE.Mesh;
    rigGroup: THREE.Group;
    heatmapMesh: THREE.Mesh;
    targetCamPos: THREE.Vector3 | null;
    targetLookAt: THREE.Vector3 | null;
  } | null>(null);

  const optsRef = useRef({ showSplats, showSkeletons, showFrustums, showHeatmap, preset });
  optsRef.current = { showSplats, showSkeletons, showFrustums, showHeatmap, preset };

  const currentFrameRef = useRef<DecodedSplatFrame | null>(frame);
  currentFrameRef.current = frame;

  // Apply preset camera target
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    if (preset === 'orbit-action') {
      ctx.targetCamPos = new THREE.Vector3(16.5, 8.2, 11.8);
      ctx.targetLookAt = new THREE.Vector3(8.5, 1.5, 0.0);
    } else if (preset === 'baseline-low') {
      ctx.targetCamPos = new THREE.Vector3(15.2, 2.2, 5.2);
      ctx.targetLookAt = new THREE.Vector3(10.8, 2.1, -0.4);
    } else if (preset === 'broadcast-mid') {
      ctx.targetCamPos = new THREE.Vector3(2.0, 12.0, 19.5);
      ctx.targetLookAt = new THREE.Vector3(5.5, 1.2, 0.0);
    } else if (preset === 'overhead') {
      ctx.targetCamPos = new THREE.Vector3(5.0, 27.0, 0.5);
      ctx.targetLookAt = new THREE.Vector3(5.0, 0.0, 0.0);
    }
  }, [preset]);

  // Initialize Three.js scene once
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const width = el.clientWidth || 900;
    const height = el.clientHeight || 460;

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    el.innerHTML = '';
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x070a0f);
    scene.fog = new THREE.FogExp2(0x070a0f, 0.014);

    const camera = new THREE.PerspectiveCamera(46, width / height, 0.1, 150);
    camera.position.set(16.5, 8.2, 11.8);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(8.5, 1.5, 0);
    controls.maxPolarAngle = Math.PI / 2 - 0.03;
    controls.minDistance = 4;
    controls.maxDistance = 45;

    // Cancel camera tween if user drags manually
    controls.addEventListener('start', () => {
      if (sceneRef.current) {
        sceneRef.current.targetCamPos = null;
        sceneRef.current.targetLookAt = null;
      }
    });

    // Lighting
    scene.add(new THREE.AmbientLight(0xdbeafe, 0.72));
    const dirLight = new THREE.DirectionalLight(0xffffff, 1.15);
    dirLight.position.set(8, 22, 12);
    scene.add(dirLight);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.45);
    rimLight.position.set(-14, 10, -10);
    scene.add(rimLight);

    // Arena floor surround grid
    const grid = new THREE.GridHelper(60, 30, 0x1e293b, 0x111827);
    grid.position.y = -0.02;
    scene.add(grid);

    // Regulation NBA court (28.65m x 15.24m)
    const courtGeo = new THREE.PlaneGeometry(30.4, 16.8);
    const courtMat = new THREE.MeshStandardMaterial({
      map: createCourtTexture(),
      roughness: 0.45,
      metalness: 0.05,
    });
    const courtMesh = new THREE.Mesh(courtGeo, courtMat);
    courtMesh.rotation.x = -Math.PI / 2;
    scene.add(courtMesh);

    // Coverage heatmap overlay plane
    const heatGeo = new THREE.PlaneGeometry(28.65, 15.24);
    const heatMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
    });
    const heatmapMesh = new THREE.Mesh(heatGeo, heatMat);
    heatmapMesh.rotation.x = -Math.PI / 2;
    heatmapMesh.position.y = 0.03;
    heatmapMesh.visible = false;
    scene.add(heatmapMesh);

    // Build both basketball hoops & stanchions
    const buildHoop = (side: 1 | -1) => {
      const g = new THREE.Group();
      const hoopX = side * 12.73;
      const stanchionMat = new THREE.MeshStandardMaterial({ color: 0x1f2937, roughness: 0.5, metalness: 0.4 });
      const post = new THREE.Mesh(new THREE.BoxGeometry(0.35, 3.6, 0.35), stanchionMat);
      post.position.set(hoopX + side * 1.6, 1.8, 0);
      g.add(post);

      const arm = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.22, 0.22), stanchionMat);
      arm.position.set(hoopX + side * 0.85, 3.4, 0);
      g.add(arm);

      const board = new THREE.Mesh(
        new THREE.BoxGeometry(0.06, 1.07, 1.83),
        new THREE.MeshPhysicalMaterial({ color: 0xe2e8f0, transparent: true, opacity: 0.34, roughness: 0.1 }),
      );
      board.position.set(hoopX + side * 0.38, 3.35, 0);
      g.add(board);

      const boardEdge = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(0.07, 1.07, 1.83)),
        new THREE.LineBasicMaterial({ color: 0xf8fafc }),
      );
      boardEdge.position.copy(board.position);
      g.add(boardEdge);

      const rim = new THREE.Mesh(
        new THREE.TorusGeometry(0.23, 0.022, 10, 24),
        new THREE.MeshStandardMaterial({ color: 0xff4526, roughness: 0.3, metalness: 0.6 }),
      );
      rim.rotation.x = Math.PI / 2;
      rim.position.set(hoopX, 3.05, 0);
      g.add(rim);

      // Net cylinder
      const net = new THREE.Mesh(
        new THREE.CylinderGeometry(0.22, 0.13, 0.42, 12, 1, true),
        new THREE.MeshBasicMaterial({ color: 0xe2e8f0, wireframe: true, transparent: true, opacity: 0.55 }),
      );
      net.position.set(hoopX, 2.84, 0);
      g.add(net);

      return g;
    };
    scene.add(buildHoop(1));
    scene.add(buildHoop(-1));

    // Dynamic Gaussian Splat point cloud
    const maxSplats = 512;
    const splatGeo = new THREE.BufferGeometry();
    splatGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(maxSplats * 3), 3));
    splatGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(maxSplats * 3), 3));
    const splatMat = new THREE.PointsMaterial({
      size: 0.38,
      map: createGaussianSpriteTexture(),
      vertexColors: true,
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
      blending: THREE.NormalBlending,
      sizeAttenuation: true,
    });
    const splatPoints = new THREE.Points(splatGeo, splatMat);
    splatPoints.frustumCulled = false;
    scene.add(splatPoints);

    // Articulated 3D biomechanics skeletons (6 players * SKELETON_BONES.length segments)
    const maxBoneVerts = 6 * SKELETON_BONES.length * 2;
    const skeletonGeo = new THREE.BufferGeometry();
    skeletonGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(maxBoneVerts * 3), 3));
    skeletonGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(maxBoneVerts * 3), 3));
    const skeletonMat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.95 });
    const skeletonLines = new THREE.LineSegments(skeletonGeo, skeletonMat);
    skeletonLines.frustumCulled = false;
    scene.add(skeletonLines);

    // Basketball + ground shadow
    const ballMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.13, 18, 18),
      new THREE.MeshStandardMaterial({ color: 0xf97316, roughness: 0.45, emissive: 0x7c2d12, emissiveIntensity: 0.25 }),
    );
    scene.add(ballMesh);

    const ballShadow = new THREE.Mesh(
      new THREE.CircleGeometry(0.22, 18),
      new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.45 }),
    );
    ballShadow.rotation.x = -Math.PI / 2;
    ballShadow.position.y = 0.02;
    scene.add(ballShadow);

    // Camera rigs & frustums group
    const rigGroup = new THREE.Group();
    scene.add(rigGroup);

    sceneRef.current = {
      renderer,
      scene,
      camera,
      controls,
      splatPoints,
      splatGeo,
      skeletonLines,
      skeletonGeo,
      ballMesh,
      ballShadow,
      rigGroup,
      heatmapMesh,
      targetCamPos: null,
      targetLookAt: null,
    };

    let rafId = 0;
    let frames = 0;
    let lastFpsTs = performance.now();

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const ctx = sceneRef.current;
      if (!ctx) return;

      // Smooth camera preset transition
      if (ctx.targetCamPos && ctx.targetLookAt) {
        ctx.camera.position.lerp(ctx.targetCamPos, 0.08);
        ctx.controls.target.lerp(ctx.targetLookAt, 0.08);
        if (ctx.camera.position.distanceTo(ctx.targetCamPos) < 0.05) {
          ctx.targetCamPos = null;
          ctx.targetLookAt = null;
        }
      } else if (optsRef.current.preset === 'orbit-action') {
        // Gentle autonomous cinematic drift around the action
        const t = performance.now() * 0.00018;
        ctx.camera.position.x = 11.2 + Math.cos(t) * 9.5;
        ctx.camera.position.z = Math.sin(t) * 11.2;
        ctx.camera.position.y = 6.2 + Math.sin(t * 1.4) * 1.1;
        ctx.controls.target.set(9.2, 1.5, 0);
      }

      ctx.controls.update();

      ctx.splatPoints.visible = optsRef.current.showSplats;
      ctx.skeletonLines.visible = optsRef.current.showSkeletons;
      ctx.rigGroup.visible = optsRef.current.showFrustums;
      ctx.heatmapMesh.visible = optsRef.current.showHeatmap;

      ctx.renderer.render(ctx.scene, ctx.camera);

      frames += 1;
      const now = performance.now();
      if (now - lastFpsTs >= 600) {
        const measured = Math.round((frames * 1000) / (now - lastFpsTs));
        if (measured > 0) {
          setFpsDisplay(Math.min(60, measured));
        }
        frames = 0;
        lastFpsTs = now;
      }
    };
    animate();

    const ro = new ResizeObserver(() => {
      if (!el || !sceneRef.current) return;
      const w = el.clientWidth || 900;
      const h = el.clientHeight || 460;
      sceneRef.current.camera.aspect = w / h;
      sceneRef.current.camera.updateProjectionMatrix();
      sceneRef.current.renderer.setSize(w, h);
    });
    ro.observe(el);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
      sceneRef.current = null;
    };
  }, []);

  // Update camera rigs & frustums whenever Durable Object camera telemetry changes
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;

    while (ctx.rigGroup.children.length > 0) {
      const child = ctx.rigGroup.children.pop()!;
      if ('geometry' in child && (child as THREE.Mesh).geometry) {
        (child as THREE.Mesh).geometry.dispose();
      }
    }

    const camBoxGeo = new THREE.BoxGeometry(0.28, 0.2, 0.36);
    const lidarCylGeo = new THREE.CylinderGeometry(0.18, 0.22, 0.35, 10);

    for (const cam of cameras) {
      const color = sensorColor(cam.status, cam.kind);
      const pos = new THREE.Vector3(cam.position[0], cam.position[1], cam.position[2]);
      const look = new THREE.Vector3(cam.lookAt[0], cam.lookAt[1], cam.lookAt[2]);

      const body = new THREE.Mesh(
        cam.kind === 'lidar' ? lidarCylGeo : camBoxGeo,
        new THREE.MeshBasicMaterial({ color }),
      );
      body.position.copy(pos);
      body.lookAt(look);
      ctx.rigGroup.add(body);

      // Draw lightweight viewing ray / frustum cone lines toward lookAt
      const dir = look.clone().sub(pos).normalize();
      const rayLen = cam.status === 'offline' ? 1.8 : cam.kind === 'lidar' ? 7.5 : 4.2;
      const end = pos.clone().add(dir.multiplyScalar(rayLen));

      const side = new THREE.Vector3().crossVectors(dir, new THREE.Vector3(0, 1, 0)).normalize();
      const up = new THREE.Vector3().crossVectors(side, dir).normalize();
      const spread = cam.kind === 'lidar' ? 1.2 : 0.75;

      const corners = [
        end.clone().addScaledVector(side, spread).addScaledVector(up, spread * 0.6),
        end.clone().addScaledVector(side, -spread).addScaledVector(up, spread * 0.6),
        end.clone().addScaledVector(side, -spread).addScaledVector(up, -spread * 0.6),
        end.clone().addScaledVector(side, spread).addScaledVector(up, -spread * 0.6),
      ];

      const verts: number[] = [];
      for (let i = 0; i < 4; i++) {
        const c = corners[i];
        const next = corners[(i + 1) % 4];
        verts.push(pos.x, pos.y, pos.z, c.x, c.y, c.z);
        verts.push(c.x, c.y, c.z, next.x, next.y, next.z);
      }
      const frustumGeo = new THREE.BufferGeometry();
      frustumGeo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
      const frustumMat = new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity: cam.status === 'healthy' ? 0.24 : 0.72,
      });
      ctx.rigGroup.add(new THREE.LineSegments(frustumGeo, frustumMat));
    }

    // Update coverage heatmap canvas texture based on healthy baseline vs sideline cameras
    const healthyBaseline = cameras.filter(
      (c) => (c.zone === 'baseline-north' || c.zone === 'baseline-south') && c.status === 'healthy',
    ).length;
    const totalBaseline = cameras.filter((c) => c.zone === 'baseline-north' || c.zone === 'baseline-south').length || 1;
    const baseRatio = healthyBaseline / totalBaseline;

    const hCanvas = document.createElement('canvas');
    hCanvas.width = 256;
    hCanvas.height = 128;
    const hCtx = hCanvas.getContext('2d')!;
    const grad = hCtx.createLinearGradient(0, 0, 256, 0);
    grad.addColorStop(0, baseRatio < 0.75 ? 'rgba(239,68,68,0.65)' : 'rgba(16,185,129,0.5)');
    grad.addColorStop(0.5, 'rgba(34,211,238,0.45)');
    grad.addColorStop(1, baseRatio < 0.75 ? 'rgba(239,68,68,0.8)' : 'rgba(16,185,129,0.55)');
    hCtx.fillStyle = grad;
    hCtx.fillRect(0, 0, 256, 128);
    const hTex = new THREE.CanvasTexture(hCanvas);
    const mat = ctx.heatmapMesh.material as THREE.MeshBasicMaterial;
    mat.map?.dispose();
    mat.map = hTex;
    mat.color.setHex(0xffffff);
    mat.needsUpdate = true;
  }, [cameras]);

  // Update dynamic volumetric splats, skeletons, and ball on every decoded binary frame
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx || !frame) return;

    const isPreempted = currentSegment?.state === 'preempted' || currentSegment?.state === 'retrying';

    // Update splat cloud buffers
    const posAttr = ctx.splatGeo.getAttribute('position') as THREE.BufferAttribute;
    const colAttr = ctx.splatGeo.getAttribute('color') as THREE.BufferAttribute;
    const posArr = posAttr.array as Float32Array;
    const colArr = colAttr.array as Float32Array;

    const count = Math.min(frame.positions.length / 3, posArr.length / 3);
    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      const conf = frame.confidence[i] ?? 1;
      posArr[i3] = frame.positions[i3];
      posArr[i3 + 1] = frame.positions[i3 + 1];
      posArr[i3 + 2] = frame.positions[i3 + 2];

      if (isPreempted) {
        // Highlight dropped/retrying segment in amber ghost tint
        colArr[i3] = 0.96;
        colArr[i3 + 1] = 0.62;
        colArr[i3 + 2] = 0.08;
      } else {
        const boost = 0.45 + 0.55 * conf;
        colArr[i3] = frame.colors[i3] * boost;
        colArr[i3 + 1] = frame.colors[i3 + 1] * boost;
        colArr[i3 + 2] = frame.colors[i3 + 2] * boost;
      }
    }
    ctx.splatGeo.setDrawRange(0, count);
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;

    const mat = ctx.splatPoints.material as THREE.PointsMaterial;
    mat.size = qualityMode === 'proxy' ? 0.5 : 0.36;
    mat.opacity = isPreempted ? 0.42 : 0.92;

    // Update articulated 17-joint skeletons
    const skPosAttr = ctx.skeletonGeo.getAttribute('position') as THREE.BufferAttribute;
    const skColAttr = ctx.skeletonGeo.getAttribute('color') as THREE.BufferAttribute;
    const skPos = skPosAttr.array as Float32Array;
    const skCol = skColAttr.array as Float32Array;

    const playerCount = 6;
    const jointsPerPlayer = 17;
    let cursor = 0;
    for (let p = 0; p < playerCount; p++) {
      const isOffense = p < 3;
      const r = isPreempted ? 0.96 : isOffense ? 1.0 : 0.22;
      const g = isPreempted ? 0.62 : isOffense ? 0.35 : 0.85;
      const b = isPreempted ? 0.1 : isOffense ? 0.3 : 0.98;
      const base = p * jointsPerPlayer * 3;
      for (const [j0, j1] of SKELETON_BONES) {
        const a = base + j0 * 3;
        const c = base + j1 * 3;
        skPos[cursor] = frame.skeletons[a];
        skPos[cursor + 1] = frame.skeletons[a + 1];
        skPos[cursor + 2] = frame.skeletons[a + 2];
        skCol[cursor] = r;
        skCol[cursor + 1] = g;
        skCol[cursor + 2] = b;
        cursor += 3;

        skPos[cursor] = frame.skeletons[c];
        skPos[cursor + 1] = frame.skeletons[c + 1];
        skPos[cursor + 2] = frame.skeletons[c + 2];
        skCol[cursor] = r;
        skCol[cursor + 1] = g;
        skCol[cursor + 2] = b;
        cursor += 3;
      }
    }
    ctx.skeletonGeo.setDrawRange(0, cursor / 3);
    skPosAttr.needsUpdate = true;
    skColAttr.needsUpdate = true;

    // Basketball
    ctx.ballMesh.position.set(frame.ball[0], frame.ball[1], frame.ball[2]);
    ctx.ballShadow.position.set(frame.ball[0], 0.02, frame.ball[2]);
  }, [frame, currentSegment, qualityMode]);

  const segState = currentSegment?.state ?? 'published';

  return (
    <div className="viewport-shell">
      <div ref={containerRef} className="viewport-canvas" data-testid="court-3d-viewport" />

      <div className="viewport-hud-tl">
        <div className="hud-chip">
          <span style={{ color: '#ff4526', fontWeight: 700 }}>LIVE 3DGS</span>
          <span>{playTitle}</span>
          <span style={{ color: '#909eb2' }}>
            F{String(frameIndex).padStart(3, '0')}/{totalFrames}
          </span>
        </div>
        <div className="hud-chip">
          <span>
            {qualityMode === 'proxy' ? 'PROXY STREAM' : 'FULL ARNP BINARY'} · {edgeInfo.totalChunkKb} KB total
          </span>
          <span style={{ color: '#6ee7b7' }}>
            TTFF {edgeInfo.ttffMs != null ? `${edgeInfo.ttffMs}ms` : '...'}
          </span>
          <span style={{ color: '#22d3ee' }}>EDGE {edgeInfo.colo}</span>
          <span>{fpsDisplay} FPS</span>
        </div>
        {(segState === 'preempted' || segState === 'retrying') && (
          <div className="hud-chip" style={{ borderColor: '#f59e0b', color: '#fde68a' }}>
            SEGMENT S{currentSegment?.index} {segState.toUpperCase()} — FAILOVER TO STANDBY GPU POOL
          </div>
        )}
        {baselineDegraded && (
          <div className="hud-chip" style={{ borderColor: '#ef4444', color: '#fecaca' }}>
            BASELINE REDUNDANCY DEGRADED — CAMERA-CHECK QUARANTINE ACTIVE
          </div>
        )}
      </div>

      <div className="viewport-hud-tr">
        {(['orbit-action', 'baseline-low', 'broadcast-mid', 'overhead'] as CameraPreset[]).map((p) => (
          <button
            key={p}
            className={`hud-btn ${preset === p ? 'active' : ''}`}
            onClick={() => setPreset(p)}
          >
            {p === 'orbit-action'
              ? 'Orbit Block'
              : p === 'baseline-low'
                ? 'Baseline Low'
                : p === 'broadcast-mid'
                  ? 'Broadcast'
                  : 'Overhead'}
          </button>
        ))}
        <button className={`hud-btn ${showSplats ? 'active' : ''}`} onClick={() => setShowSplats((v) => !v)}>
          Splats
        </button>
        <button className={`hud-btn ${showSkeletons ? 'active' : ''}`} onClick={() => setShowSkeletons((v) => !v)}>
          Skeletons
        </button>
        <button className={`hud-btn ${showFrustums ? 'active' : ''}`} onClick={() => setShowFrustums((v) => !v)}>
          36 Cams
        </button>
        <button className={`hud-btn ${showHeatmap ? 'active' : ''}`} onClick={() => setShowHeatmap((v) => !v)}>
          Coverage
        </button>
      </div>

      <div className="viewport-hud-bl">
        <div className="hud-legend">
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#22d3ee' }} /> Healthy Cam
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#a855f7' }} /> Corner LiDAR
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#f59e0b' }} /> Quarantined / Drift
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#ef4444' }} /> Offline
          </span>
        </div>
        <div className="hud-legend">Drag to orbit · Scroll to zoom · Real binary ARNP chunks from Worker</div>
      </div>
    </div>
  );
};
