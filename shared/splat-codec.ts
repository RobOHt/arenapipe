import type {
  DecodedSplatFrame,
  DecodedSplatSegment,
  PlayPresetId,
  PlayPresetMeta,
} from './types';

export const ARNP_MAGIC = 0x504e5241; // "ARNP" little-endian
export const ARNP_VERSION = 1;
export const ARNP_HEADER_BYTES = 32;

export const COURT_LENGTH_M = 28.65;
export const COURT_WIDTH_M = 15.24;
export const HOOP_RIGHT_X_M = 12.73;
export const HOOP_LEFT_X_M = -12.73;
export const HOOP_Y_M = 3.05;
export const BALL_RADIUS_M = 0.121;

export const PLAYER_COUNT = 6;
export const JOINTS_PER_PLAYER = 17;
export const FRAMES_PER_SEGMENT = 30;
export const TOTAL_SEGMENTS = 8;
export const FULL_SPLATS_PER_FRAME = 360;
export const PROXY_SPLATS_PER_FRAME = 120;

/**
 * 17-joint basketball biomechanics skeleton:
 *  0: pelvis, 1: spine, 2: chest, 3: neck, 4: head,
 *  5: lShoulder, 6: lElbow, 7: lWrist,
 *  8: rShoulder, 9: rElbow, 10: rWrist,
 * 11: lHip, 12: lKnee, 13: lAnkle,
 * 14: rHip, 15: rKnee, 16: rAnkle
 */
export const SKELETON_BONES: [number, number][] = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [2, 5],
  [5, 6],
  [6, 7],
  [2, 8],
  [8, 9],
  [9, 10],
  [0, 11],
  [11, 12],
  [12, 13],
  [0, 14],
  [14, 15],
  [15, 16],
];

export const PLAY_PRESETS: Record<PlayPresetId, PlayPresetMeta> = {
  'baseline-block': {
    id: 'baseline-block',
    title: 'Q4 00:08.4 — Baseline Block',
    clockLabel: 'Q4 00:08.4',
    durationSec: 4.0,
    fps: 60,
    description:
      'Ball handler drives from the right wing along the baseline toward the right hoop; help rim protector rotates across the paint and meets him at the rim at frame 165 for a dramatic weak-side swat while teammates space the arc.',
    keyMomentFrame: 165,
  },
  'corner-three': {
    id: 'corner-three',
    title: 'Q2 04:12.0 — Corner 3 Biomechanics',
    clockLabel: 'Q2 04:12.0',
    durationSec: 4.0,
    fps: 60,
    description:
      'Drive-and-kick catch-and-shoot high-arc corner three from the right corner with full elbow-and-wrist release extension against a sprinting closeout contest.',
    keyMomentFrame: 118,
  },
  'fast-break-oop': {
    id: 'fast-break-oop',
    title: 'Q3 07:45.2 — Transition Alley-Oop',
    clockLabel: 'Q3 07:45.2',
    durationSec: 4.0,
    fps: 60,
    description:
      'Transition fast-break lob from top of the key to weak-side cutter soaring above the right rim for a two-handed alley-oop flush.',
    keyMomentFrame: 158,
  },
};

export interface EncodeSplatSegmentOptions {
  playId: PlayPresetId;
  segmentIndex: number;
  quality?: 'full' | 'proxy';
  baselineDegraded?: boolean;
  psnrDb?: number;
  activeCamMaskLow?: number;
  activeCamMaskHigh?: number;
  frameCount?: number;
}

export interface EncodedSplatSegmentWithTiming {
  buffer: ArrayBuffer;
  byteLength: number;
  splatsPerFrame: number;
  frameCount: number;
  totalSplats: number;
  synthMs: number;
  encodeMs: number;
}

type Vec3 = [number, number, number];

interface PlayerPoseSpec {
  rootX: number;
  rootZ: number;
  yaw: number;
  jumpY: number;
  crouch: number;
  lean: number;
  stridePhase: number;
  strideAmp: number;
  heightScale: number;
  leftHandTarget?: Vec3;
  rightHandTarget?: Vec3;
  defensiveStance?: boolean;
  armsUp?: number; // 0..1
}

interface FrameScene {
  ball: [number, number, number, number];
  ballVelocity: Vec3;
  skeletons: Float32Array; // PLAYER_COUNT * JOINTS_PER_PLAYER * 3
}

interface SplatAttachment {
  boneIndex: number;
  u: number;
  radialAngle: number;
  radialFrac: number;
  radiusMm: number;
  zone: 'jersey' | 'shorts' | 'skin' | 'head' | 'shoe' | 'trim';
  shade: number; // 0.85..1.12
}

export function getSegmentByteLength(
  splatsPerFrame: number,
  frameCount: number = FRAMES_PER_SEGMENT,
  playerCount: number = PLAYER_COUNT,
  jointsPerPlayer: number = JOINTS_PER_PLAYER,
): number {
  const perFrame = 16 + playerCount * jointsPerPlayer * 12 + splatsPerFrame * 12;
  return ARNP_HEADER_BYTES + frameCount * perFrame;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function lerpVec3(a: Vec3, b: Vec3, t: number): Vec3 {
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}

/** Deterministic fast 32-bit hash returning [0, 1) */
function hash01(seed: number): number {
  let x = (seed | 0) ^ 0x9e3779b9;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b);
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35);
  x = (x ^ (x >>> 16)) >>> 0;
  return x / 4294967296;
}

/** Analytical 2-bone IK solver for natural arm reaching (shoulder -> elbow -> wrist) */
function solveTwoBoneIK(
  shoulder: Vec3,
  target: Vec3,
  l1: number,
  l2: number,
  bendHint: Vec3,
): { elbow: Vec3; wrist: Vec3 } {
  const dx = target[0] - shoulder[0];
  const dy = target[1] - shoulder[1];
  const dz = target[2] - shoulder[2];
  const rawDist = Math.hypot(dx, dy, dz);
  const maxReach = (l1 + l2) * 0.992;
  const minReach = Math.abs(l1 - l2) + 0.04;
  const dist = clamp(rawDist, minReach, maxReach);

  const dirX = rawDist > 1e-5 ? dx / rawDist : 1;
  const dirY = rawDist > 1e-5 ? dy / rawDist : 0;
  const dirZ = rawDist > 1e-5 ? dz / rawDist : 0;

  const wrist: Vec3 = [
    shoulder[0] + dirX * dist,
    shoulder[1] + dirY * dist,
    shoulder[2] + dirZ * dist,
  ];

  // Orthogonalize bendHint against shoulder->wrist axis
  const dot = bendHint[0] * dirX + bendHint[1] * dirY + bendHint[2] * dirZ;
  let px = bendHint[0] - dot * dirX;
  let py = bendHint[1] - dot * dirY;
  let pz = bendHint[2] - dot * dirZ;
  const pLen = Math.hypot(px, py, pz);
  if (pLen > 1e-5) {
    px /= pLen;
    py /= pLen;
    pz /= pLen;
  } else {
    px = 0;
    py = -1;
    pz = 0;
  }

  const cosAngle = clamp((l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist), -1, 1);
  const sinAngle = Math.sqrt(Math.max(0, 1 - cosAngle * cosAngle));

  const elbow: Vec3 = [
    shoulder[0] + dirX * (l1 * cosAngle) + px * (l1 * sinAngle),
    shoulder[1] + dirY * (l1 * cosAngle) + py * (l1 * sinAngle),
    shoulder[2] + dirZ * (l1 * cosAngle) + pz * (l1 * sinAngle),
  ];

  return { elbow, wrist };
}

function writeJoint(out: Float32Array, base: number, jointIdx: number, v: Vec3): void {
  const o = base + jointIdx * 3;
  out[o] = v[0];
  out[o + 1] = v[1];
  out[o + 2] = v[2];
}

function buildPlayerSkeleton(
  out: Float32Array,
  playerIdx: number,
  spec: PlayerPoseSpec,
): void {
  const base = playerIdx * JOINTS_PER_PLAYER * 3;
  const s = spec.heightScale;
  const fx = Math.cos(spec.yaw);
  const fz = Math.sin(spec.yaw);
  // Right vector in Y-up RH system: forward x up = (fx,0,fz) x (0,1,0) = (-fz, 0, fx)
  const rx = -fz;
  const rz = fx;

  const strideSin = Math.sin(spec.stridePhase);
  const strideCos = Math.cos(spec.stridePhase);
  const bob = spec.jumpY > 0.02 ? 0 : Math.abs(strideCos) * 0.035 * spec.strideAmp;

  const pelvisY = (0.99 - spec.crouch * 0.24) * s + spec.jumpY + bob;
  const pelvis: Vec3 = [spec.rootX, pelvisY, spec.rootZ];

  const leanDist = spec.lean * 0.28 * s;
  const spine: Vec3 = [
    pelvis[0] + fx * (leanDist * 0.35),
    pelvis[1] + 0.20 * s,
    pelvis[2] + fz * (leanDist * 0.35),
  ];
  const chest: Vec3 = [
    spine[0] + fx * (leanDist * 0.45),
    spine[1] + 0.25 * s,
    spine[2] + fz * (leanDist * 0.45),
  ];
  const neck: Vec3 = [
    chest[0] + fx * (leanDist * 0.20),
    chest[1] + 0.14 * s,
    chest[2] + fz * (leanDist * 0.20),
  ];
  const head: Vec3 = [
    neck[0] + fx * (leanDist * 0.08),
    neck[1] + 0.19 * s,
    neck[2] + fz * (leanDist * 0.08),
  ];

  const shoulderHalf = 0.22 * s;
  const lShoulder: Vec3 = [
    chest[0] - rx * shoulderHalf,
    chest[1] - 0.02 * s,
    chest[2] - rz * shoulderHalf,
  ];
  const rShoulder: Vec3 = [
    chest[0] + rx * shoulderHalf,
    chest[1] - 0.02 * s,
    chest[2] + rz * shoulderHalf,
  ];

  const hipHalf = 0.115 * s;
  const lHip: Vec3 = [
    pelvis[0] - rx * hipHalf,
    pelvis[1] - 0.04 * s,
    pelvis[2] - rz * hipHalf,
  ];
  const rHip: Vec3 = [
    pelvis[0] + rx * hipHalf,
    pelvis[1] - 0.04 * s,
    pelvis[2] + rz * hipHalf,
  ];

  // Legs: grounded gait or athletic jump tuck
  const airFactor = clamp(spec.jumpY / 0.45, 0, 1);
  const stanceWide = spec.defensiveStance ? 0.16 : 0.02;

  const lStrideF = strideSin * 0.42 * spec.strideAmp * (1 - 0.55 * airFactor) + airFactor * 0.18;
  const rStrideF = -strideSin * 0.42 * spec.strideAmp * (1 - 0.55 * airFactor) - airFactor * 0.08;

  const lFootLift = Math.max(0, strideCos) * 0.14 * spec.strideAmp;
  const rFootLift = Math.max(0, -strideCos) * 0.14 * spec.strideAmp;

  const lAnkle: Vec3 = [
    lHip[0] + fx * lStrideF - rx * stanceWide,
    Math.max(0.06, 0.06 + lFootLift + spec.jumpY * 0.92 - airFactor * 0.14),
    lHip[2] + fz * lStrideF - rz * stanceWide,
  ];
  const rAnkle: Vec3 = [
    rHip[0] + fx * rStrideF + rx * stanceWide,
    Math.max(0.06, 0.06 + rFootLift + spec.jumpY * 0.95 - airFactor * 0.18),
    rHip[2] + fz * rStrideF + rz * stanceWide,
  ];

  const kneeForward = (0.14 + spec.crouch * 0.18 + airFactor * 0.18) * s;
  const lKnee: Vec3 = [
    lerp(lHip[0], lAnkle[0], 0.52) + fx * kneeForward,
    lerp(lHip[1], lAnkle[1], 0.48) + 0.03 * s,
    lerp(lHip[2], lAnkle[2], 0.52) + fz * kneeForward,
  ];
  const rKnee: Vec3 = [
    lerp(rHip[0], rAnkle[0], 0.52) + fx * kneeForward,
    lerp(rHip[1], rAnkle[1], 0.48) + 0.03 * s,
    lerp(rHip[2], rAnkle[2], 0.52) + fz * kneeForward,
  ];

  // Arms: either IK to explicit target or natural athletic swing / defensive arms
  const upperArm = 0.33 * s;
  const foreArm = 0.31 * s;
  const armsUp = spec.armsUp ?? 0;

  let lArmTarget = spec.leftHandTarget;
  if (!lArmTarget) {
    const swing = -strideSin * 0.32 * spec.strideAmp;
    const defOut = spec.defensiveStance ? 0.36 : 0.08;
    lArmTarget = [
      lShoulder[0] + fx * (0.22 + swing + armsUp * 0.15) - rx * defOut,
      lShoulder[1] - 0.30 + armsUp * 0.78 + (spec.defensiveStance ? 0.12 : 0),
      lShoulder[2] + fz * (0.22 + swing + armsUp * 0.15) - rz * defOut,
    ];
  }

  let rArmTarget = spec.rightHandTarget;
  if (!rArmTarget) {
    const swing = strideSin * 0.32 * spec.strideAmp;
    const defOut = spec.defensiveStance ? 0.36 : 0.08;
    rArmTarget = [
      rShoulder[0] + fx * (0.22 + swing + armsUp * 0.15) + rx * defOut,
      rShoulder[1] - 0.30 + armsUp * 0.78 + (spec.defensiveStance ? 0.12 : 0),
      rShoulder[2] + fz * (0.22 + swing + armsUp * 0.15) + rz * defOut,
    ];
  }

  const lBendHint: Vec3 = [-fx * 0.4 - rx * 0.6, -0.7, -fz * 0.4 - rz * 0.6];
  const rBendHint: Vec3 = [-fx * 0.4 + rx * 0.6, -0.7, -fz * 0.4 + rz * 0.6];

  const lSolved = solveTwoBoneIK(lShoulder, lArmTarget, upperArm, foreArm, lBendHint);
  const rSolved = solveTwoBoneIK(rShoulder, rArmTarget, upperArm, foreArm, rBendHint);

  writeJoint(out, base, 0, pelvis);
  writeJoint(out, base, 1, spine);
  writeJoint(out, base, 2, chest);
  writeJoint(out, base, 3, neck);
  writeJoint(out, base, 4, head);
  writeJoint(out, base, 5, lShoulder);
  writeJoint(out, base, 6, lSolved.elbow);
  writeJoint(out, base, 7, lSolved.wrist);
  writeJoint(out, base, 8, rShoulder);
  writeJoint(out, base, 9, rSolved.elbow);
  writeJoint(out, base, 10, rSolved.wrist);
  writeJoint(out, base, 11, lHip);
  writeJoint(out, base, 12, lKnee);
  writeJoint(out, base, 13, lAnkle);
  writeJoint(out, base, 14, rHip);
  writeJoint(out, base, 15, rKnee);
  writeJoint(out, base, 16, rAnkle);
}

function parabola(p0: Vec3, p1: Vec3, apexExtraY: number, u: number): Vec3 {
  const x = lerp(p0[0], p1[0], u);
  const z = lerp(p0[2], p1[2], u);
  const baseY = lerp(p0[1], p1[1], u);
  const y = baseY + 4 * apexExtraY * u * (1 - u);
  return [x, y, z];
}

function synthesizeBaselineBlock(frame: number): FrameScene {
  const sec = frame / 60;
  const skeletons = new Float32Array(PLAYER_COUNT * JOINTS_PER_PLAYER * 3);

  // Player 0 (Offense ball-handler): drives right wing -> baseline -> rim apex at frame 165 -> lands past baseline
  let p0x: number;
  let p0z: number;
  let p0Yaw: number;
  let p0Jump = 0;
  let p0Crouch = 0.25;
  let p0StrideAmp = 0.85;

  if (frame < 130) {
    const u = smoothstep(0, 130, frame);
    // Curve along right wing into baseline lane
    p0x = lerp(5.4, 11.45, u);
    p0z = lerp(5.3, 1.55, Math.pow(u, 1.15)) + Math.sin(u * Math.PI) * 1.15;
    p0Yaw = Math.atan2(0.4 - p0z, 12.6 - p0x);
    p0Crouch = 0.38 - 0.12 * smoothstep(105, 130, frame);
    p0StrideAmp = 0.95;
  } else if (frame <= 198) {
    const u = (frame - 130) / 68;
    p0x = lerp(11.45, 12.95, u);
    p0z = lerp(1.55, -0.55, u);
    p0Yaw = Math.atan2(-0.2 - p0z, 12.8 - p0x);
    p0Jump = Math.sin(clamp(u, 0, 1) * Math.PI) * 0.94;
    p0Crouch = u < 0.12 ? 0.35 * (1 - u / 0.12) : 0.08;
    p0StrideAmp = 0.25;
  } else {
    const u = smoothstep(198, 239, frame);
    p0x = lerp(12.95, 13.55, u);
    p0z = lerp(-0.55, -1.45, u);
    p0Yaw = Math.atan2(2.0 - p0z, 9.0 - p0x);
    p0Crouch = 0.32 * (1 - u * 0.5);
    p0StrideAmp = 0.45 * (1 - u * 0.6);
  }

  // Ball position for baseline-block (key moment: swat at frame 165!)
  let ballPos: Vec3;
  const swatPoint: Vec3 = [12.02, 2.98, 0.28];
  if (frame < 105) {
    // Dribble ahead of right hand
    const fx = Math.cos(p0Yaw);
    const fz = Math.sin(p0Yaw);
    const rx = -fz;
    const rz = fx;
    const bouncePhase = (frame % 26) / 26;
    const bounceY = BALL_RADIUS_M + 4 * 0.88 * bouncePhase * (1 - bouncePhase);
    ballPos = [
      p0x + fx * 0.48 + rx * 0.34,
      bounceY,
      p0z + fz * 0.48 + rz * 0.34,
    ];
  } else if (frame < 130) {
    const u = smoothstep(105, 130, frame);
    const gatherStart: Vec3 = [p0x + 0.36, 1.05, p0z + 0.18];
    const gatherEnd: Vec3 = [p0x + 0.34, 1.52, p0z - 0.18];
    ballPos = lerpVec3(gatherStart, gatherEnd, u);
  } else if (frame <= 165) {
    const u = smoothstep(130, 165, frame);
    ballPos = [
      lerp(11.75, swatPoint[0], u),
      lerp(1.52, swatPoint[1], Math.pow(u, 0.82)),
      lerp(1.22, swatPoint[2], u),
    ];
  } else {
    // Swatted forcefully out toward right wing/sideline with realistic gravity + hardwood bounce!
    const dt = (frame - 165) / 60;
    const vx = -5.6;
    const vz = 4.9;
    const vy0 = 1.65;
    const rawY = swatPoint[1] + vy0 * dt - 0.5 * 9.81 * dt * dt;
    let y = rawY;
    if (rawY < BALL_RADIUS_M) {
      // Bounce time tBounce ≈ 0.96s (~58 frames after swat -> frame 223)
      const tBounce = 0.966;
      const dt2 = Math.max(0, dt - tBounce);
      y = Math.max(BALL_RADIUS_M, BALL_RADIUS_M + 4.4 * dt2 - 0.5 * 9.81 * dt2 * dt2);
    }
    ballPos = [swatPoint[0] + vx * dt, y, swatPoint[2] + vz * dt];
  }

  // Player 3 (Defense Rim Protector): rotates across paint -> vertical leap -> meets ball at frame 165!
  let p3x: number;
  let p3z: number;
  let p3Yaw: number;
  let p3Jump = 0;
  let p3Crouch = 0.22;
  let p3Stride = 0.7;

  if (frame < 50) {
    const u = smoothstep(0, 50, frame);
    p3x = lerp(9.2, 9.8, u);
    p3z = lerp(-2.4, -1.9, u);
    p3Yaw = Math.atan2(p0z - p3z, p0x - p3x);
    p3Stride = 0.35;
  } else if (frame < 134) {
    const u = smoothstep(50, 134, frame);
    p3x = lerp(9.8, 11.72, u);
    p3z = lerp(-1.9, -0.05, u);
    p3Yaw = Math.atan2(p0z - p3z, p0x - p3x);
    p3Crouch = 0.34;
    p3Stride = 1.0;
  } else if (frame <= 202) {
    const u = (frame - 134) / 68;
    p3x = lerp(11.72, 11.88, u);
    p3z = lerp(-0.05, 0.22, u);
    p3Yaw = Math.atan2(swatPoint[2] - p3z, swatPoint[0] - p3x);
    // Peak right at frame 165 (u = 31/68 = 0.456)
    p3Jump = Math.sin(clamp(u, 0, 1) * Math.PI) * 1.06;
    p3Crouch = u < 0.1 ? 0.35 * (1 - u * 10) : 0.08;
    p3Stride = 0.15;
  } else {
    const u = smoothstep(202, 239, frame);
    p3x = lerp(11.88, 11.4, u);
    p3z = lerp(0.22, 0.85, u);
    p3Yaw = Math.atan2(ballPos[2] - p3z, ballPos[0] - p3x);
    p3Crouch = 0.28 * (1 - u * 0.5);
    p3Stride = 0.4;
  }

  const p0RightTarget: Vec3 | undefined =
    frame < 105
      ? [ballPos[0], Math.max(0.88, ballPos[1] + 0.16), ballPos[2]]
      : frame <= 168
        ? [
            frame <= 165 ? ballPos[0] : swatPoint[0] + 0.12,
            frame <= 165 ? ballPos[1] - 0.05 : swatPoint[1] - 0.1,
            frame <= 165 ? ballPos[2] : swatPoint[2] - 0.08,
          ]
        : undefined;

  const p0LeftTarget: Vec3 | undefined =
    frame >= 105 && frame < 142
      ? [ballPos[0] - 0.14, ballPos[1] - 0.06, ballPos[2] - 0.12]
      : undefined;

  const p3RightTarget: Vec3 | undefined =
    frame >= 134 && frame <= 185
      ? lerpVec3(
          [p3x + 0.2, 2.0 + p3Jump, p3z + 0.15],
          swatPoint,
          frame <= 165
            ? smoothstep(134, 165, frame)
            : 1 - smoothstep(165, 185, frame) * 0.45,
        )
      : undefined;

  // Build all 6 players
  buildPlayerSkeleton(skeletons, 0, {
    rootX: p0x,
    rootZ: p0z,
    yaw: p0Yaw,
    jumpY: p0Jump,
    crouch: p0Crouch,
    lean: frame < 165 ? 0.72 : 0.25,
    stridePhase: sec * 9.5,
    strideAmp: p0StrideAmp,
    heightScale: 1.0,
    leftHandTarget: p0LeftTarget,
    rightHandTarget: p0RightTarget,
  });

  // Player 1 (Offense Weak-Side Corner Spacer)
  const p1u = smoothstep(0, 239, frame);
  const p1x = lerp(10.8, 11.75, p1u);
  const p1z = lerp(-6.1, -6.55, p1u);
  buildPlayerSkeleton(skeletons, 1, {
    rootX: p1x,
    rootZ: p1z,
    yaw: Math.atan2(ballPos[2] - p1z, ballPos[0] - p1x),
    jumpY: 0,
    crouch: 0.26,
    lean: 0.22,
    stridePhase: sec * 4.5 + 1.2,
    strideAmp: 0.22,
    heightScale: 1.02,
    armsUp: 0.35,
  });

  // Player 2 (Offense Top-of-Key Trail Spacer)
  const p2u = smoothstep(0, 239, frame);
  const p2x = lerp(4.1, 6.25, p2u);
  const p2z = lerp(-1.8, 0.9, p2u);
  buildPlayerSkeleton(skeletons, 2, {
    rootX: p2x,
    rootZ: p2z,
    yaw: Math.atan2(ballPos[2] - p2z, ballPos[0] - p2x),
    jumpY: 0,
    crouch: 0.18,
    lean: 0.25,
    stridePhase: sec * 5.8 + 2.1,
    strideAmp: 0.45,
    heightScale: 0.98,
    armsUp: 0.22,
  });

  // Player 3 (Defense Rim Protector)
  buildPlayerSkeleton(skeletons, 3, {
    rootX: p3x,
    rootZ: p3z,
    yaw: p3Yaw,
    jumpY: p3Jump,
    crouch: p3Crouch,
    lean: frame < 134 ? 0.55 : 0.12,
    stridePhase: sec * 9.8 + 0.6,
    strideAmp: p3Stride,
    heightScale: 1.07,
    rightHandTarget: p3RightTarget,
    defensiveStance: frame < 134,
    armsUp: frame >= 134 && frame <= 190 ? 0.85 : 0.25,
  });

  // Player 4 (Defense On-Ball Chaser trailing Player 0 along baseline)
  const p4u = smoothstep(0, 165, frame);
  const p4x = lerp(6.3, 10.65, p4u);
  const p4z = lerp(4.5, 2.05, p4u) + Math.sin(p4u * Math.PI) * 0.7;
  buildPlayerSkeleton(skeletons, 4, {
    rootX: p4x,
    rootZ: p4z,
    yaw: Math.atan2(p0z - p4z, p0x - p4x),
    jumpY: 0,
    crouch: 0.34,
    lean: 0.52,
    stridePhase: sec * 9.2 + 1.5,
    strideAmp: frame < 175 ? 0.88 : 0.3,
    heightScale: 1.0,
    defensiveStance: true,
    armsUp: 0.3,
  });

  // Player 5 (Defense Weak-Side Stunt Defender)
  const p5u = smoothstep(40, 170, frame);
  const p5x = lerp(8.6, 9.7, p5u);
  const p5z = lerp(-4.7, -3.5, p5u);
  buildPlayerSkeleton(skeletons, 5, {
    rootX: p5x,
    rootZ: p5z,
    yaw: Math.atan2(ballPos[2] - p5z, ballPos[0] - p5x),
    jumpY: 0,
    crouch: 0.28,
    lean: 0.25,
    stridePhase: sec * 5.2 + 2.8,
    strideAmp: 0.35,
    heightScale: 1.03,
    defensiveStance: true,
    armsUp: 0.25,
  });

  return {
    ball: [ballPos[0], ballPos[1], ballPos[2], BALL_RADIUS_M],
    ballVelocity: frame > 165 ? [-5.6, -2.0, 4.9] : [3.2, 0.8, -1.8],
    skeletons,
  };
}

function synthesizeCornerThree(frame: number): FrameScene {
  const sec = frame / 60;
  const skeletons = new Float32Array(PLAYER_COUNT * JOINTS_PER_PLAYER * 3);

  // Player 0 (Offense PG): drives top-right key and kicks out to right corner at frame 55
  const p0u = smoothstep(0, 75, frame);
  const p0x = lerp(4.6, 9.15, p0u) - smoothstep(100, 239, frame) * 0.9;
  const p0z = lerp(0.5, 1.35, p0u);
  const p0Yaw =
    frame < 55
      ? Math.atan2(1.4 - p0z, 10.5 - p0x)
      : Math.atan2(6.85 - p0z, 11.85 - p0x);

  // Player 1 (Offense Corner 3 Shooter): sets feet in right corner (11.85, 6.85), catches at 82, releases at 118!
  const p1SetU = smoothstep(0, 72, frame);
  const p1x = lerp(11.1, 11.85, p1SetU);
  const p1z = lerp(5.95, 6.85, p1SetU);
  const p1Yaw = Math.atan2(0 - p1z, HOOP_RIGHT_X_M - p1x);
  const shotJumpU = clamp((frame - 98) / 48, 0, 1);
  const p1Jump = frame >= 98 && frame <= 146 ? Math.sin(shotJumpU * Math.PI) * 0.56 : 0;
  const p1Crouch =
    frame >= 80 && frame < 100
      ? 0.44 * smoothstep(80, 96, frame)
      : frame >= 146 && frame < 170
        ? 0.28 * (1 - smoothstep(146, 170, frame))
        : 0.16;

  // Ball trajectory
  const passStart: Vec3 = [8.65, 1.42, 1.55];
  const catchPoint: Vec3 = [11.75, 1.38, 6.55];
  const releasePoint: Vec3 = [11.92, 2.66, 6.45];
  const rimPoint: Vec3 = [HOOP_RIGHT_X_M, HOOP_Y_M, 0];

  let ballPos: Vec3;
  let ballVel: Vec3 = [0, 0, 0];

  if (frame < 55) {
    const bouncePhase = (frame % 24) / 24;
    const bounceY = BALL_RADIUS_M + 4 * 0.85 * bouncePhase * (1 - bouncePhase);
    ballPos = [p0x + 0.42, bounceY, p0z + 0.28];
    ballVel = [3.5, 0, 0.5];
  } else if (frame < 82) {
    const u = (frame - 55) / 27;
    ballPos = parabola(passStart, catchPoint, 0.42, u);
    ballVel = [6.8, 0.2, 10.5];
  } else if (frame <= 118) {
    // Dip & smooth upward shooting pocket to full wrist extension at frame 118
    const dipU = smoothstep(82, 98, frame);
    const riseU = smoothstep(98, 118, frame);
    const pocket: Vec3 = [11.82, 1.18, 6.52];
    ballPos = frame < 98 ? lerpVec3(catchPoint, pocket, dipU) : lerpVec3(pocket, releasePoint, riseU);
    ballVel = [0.2, 3.8, -0.3];
  } else if (frame <= 195) {
    // High-arc corner 3 swishing into right hoop at frame 195!
    const u = (frame - 118) / 77;
    ballPos = parabola(releasePoint, rimPoint, 2.32, u);
    ballVel = [0.65, 5.5 * (1 - 2 * u), -5.0];
  } else {
    // Swish through net and soft bounce on baseline
    const dt = (frame - 195) / 60;
    const rawY = HOOP_Y_M - 1.2 * dt - 0.5 * 9.81 * dt * dt;
    const y = rawY >= BALL_RADIUS_M ? rawY : Math.max(BALL_RADIUS_M, BALL_RADIUS_M + 1.8 * Math.abs(rawY));
    ballPos = [HOOP_RIGHT_X_M + 0.12 * dt, y, -0.45 * dt];
    ballVel = [0.1, -3.5, -0.4];
  }

  // Player 1 hands (textbook catch-and-shoot biomechanics + goose-neck follow-through)
  let p1LeftHand: Vec3 | undefined;
  let p1RightHand: Vec3 | undefined;
  if (frame >= 74 && frame <= 118) {
    p1RightHand = [ballPos[0] - 0.04, ballPos[1] - 0.1, ballPos[2] + 0.06];
    p1LeftHand = [ballPos[0] - 0.12, ballPos[1] - 0.04, ballPos[2] - 0.06];
  } else if (frame > 118 && frame <= 165) {
    // Hold high goose-neck follow through!
    p1RightHand = [11.98, 2.52 + p1Jump * 0.4, 6.32];
    p1LeftHand = [11.78, 2.28 + p1Jump * 0.4, 6.45];
  }

  // Player 3 (Defense Closeout Sprinter): sprints from paint (10.3, 2.6) -> leaps at (11.55, 5.85) at frame 120!
  const p3u = smoothstep(55, 114, frame);
  const p3x = lerp(10.35, 11.62, p3u);
  const p3z = lerp(2.55, 5.85, p3u);
  const p3JumpU = clamp((frame - 104) / 42, 0, 1);
  const p3Jump = frame >= 104 && frame <= 146 ? Math.sin(p3JumpU * Math.PI) * 0.72 : 0;

  buildPlayerSkeleton(skeletons, 0, {
    rootX: p0x,
    rootZ: p0z,
    yaw: p0Yaw,
    jumpY: 0,
    crouch: frame < 60 ? 0.34 : 0.18,
    lean: frame < 60 ? 0.48 : 0.18,
    stridePhase: sec * 8.2,
    strideAmp: frame < 75 ? 0.82 : 0.22,
    heightScale: 0.97,
    rightHandTarget:
      frame < 55
        ? [ballPos[0], Math.max(0.85, ballPos[1] + 0.18), ballPos[2]]
        : frame < 70
          ? [p0x + 0.45, 1.44, p0z + 0.45]
          : undefined,
  });

  buildPlayerSkeleton(skeletons, 1, {
    rootX: p1x,
    rootZ: p1z,
    yaw: p1Yaw,
    jumpY: p1Jump,
    crouch: p1Crouch,
    lean: 0.12,
    stridePhase: sec * 4.8 + 0.5,
    strideAmp: frame < 72 ? 0.45 : 0.05,
    heightScale: 1.01,
    leftHandTarget: p1LeftHand,
    rightHandTarget: p1RightHand,
  });

  // Player 2 (Offense Weak-Side Rebound Crasher)
  const p2u = smoothstep(90, 220, frame);
  const p2x = lerp(8.8, 11.2, p2u);
  const p2z = lerp(-4.6, -1.9, p2u);
  buildPlayerSkeleton(skeletons, 2, {
    rootX: p2x,
    rootZ: p2z,
    yaw: Math.atan2(0 - p2z, HOOP_RIGHT_X_M - p2x),
    jumpY: 0,
    crouch: 0.24,
    lean: 0.35,
    stridePhase: sec * 6.8 + 1.4,
    strideAmp: frame > 90 && frame < 220 ? 0.65 : 0.18,
    heightScale: 1.05,
    armsUp: frame > 170 ? 0.6 : 0.2,
  });

  // Player 3 (Defense Closeout Contest)
  buildPlayerSkeleton(skeletons, 3, {
    rootX: p3x,
    rootZ: p3z,
    yaw: Math.atan2(p1z - p3z, p1x - p3x),
    jumpY: p3Jump,
    crouch: frame < 104 ? 0.3 : 0.1,
    lean: frame < 104 ? 0.58 : 0.15,
    stridePhase: sec * 10.2 + 0.9,
    strideAmp: frame >= 55 && frame < 110 ? 1.0 : 0.2,
    heightScale: 1.03,
    leftHandTarget:
      frame >= 104 && frame <= 145 ? [11.72, 2.75 + p3Jump * 0.35, 6.08] : undefined,
    defensiveStance: frame < 55,
    armsUp: frame >= 104 && frame <= 148 ? 0.92 : 0.35,
  });

  // Player 4 (Defense On-Ball Wall)
  const p4u = smoothstep(0, 75, frame);
  const p4x = lerp(5.7, 10.1, p4u);
  const p4z = lerp(0.4, 1.05, p4u);
  buildPlayerSkeleton(skeletons, 4, {
    rootX: p4x,
    rootZ: p4z,
    yaw: Math.atan2(p0z - p4z, p0x - p4x),
    jumpY: 0,
    crouch: 0.32,
    lean: 0.25,
    stridePhase: sec * 7.5 + 2.2,
    strideAmp: frame < 80 ? 0.72 : 0.15,
    heightScale: 0.99,
    defensiveStance: true,
    armsUp: 0.35,
  });

  // Player 5 (Defense Box-Out Big)
  const p5u = smoothstep(95, 210, frame);
  const p5x = lerp(10.4, 11.45, p5u);
  const p5z = lerp(-2.4, -1.3, p5u);
  buildPlayerSkeleton(skeletons, 5, {
    rootX: p5x,
    rootZ: p5z,
    yaw: Math.atan2(0 - p5z, HOOP_RIGHT_X_M - p5x),
    jumpY: 0,
    crouch: 0.36,
    lean: 0.2,
    stridePhase: sec * 5.0 + 1.1,
    strideAmp: 0.28,
    heightScale: 1.08,
    defensiveStance: true,
    armsUp: frame > 175 ? 0.5 : 0.2,
  });

  return {
    ball: [ballPos[0], ballPos[1], ballPos[2], BALL_RADIUS_M],
    ballVelocity: ballVel,
    skeletons,
  };
}

function synthesizeFastBreakOop(frame: number): FrameScene {
  const sec = frame / 60;
  const skeletons = new Float32Array(PLAYER_COUNT * JOINTS_PER_PLAYER * 3);

  // Player 0 (Offense Transition PG): sprints down middle lane -> lofts lob at frame 100
  const p0u = smoothstep(0, 120, frame);
  const p0x = lerp(-3.6, 6.85, p0u) + smoothstep(120, 239, frame) * 1.4;
  const p0z = lerp(0.5, 0.95, p0u);
  const p0Yaw = Math.atan2(-0.2 - p0z, HOOP_RIGHT_X_M - p0x);

  // Player 1 (Offense High-Flying Cutter): sprints left wing -> explodes at frame 126 -> catches at 148 -> two-handed flush at 158!
  let p1x: number;
  let p1z: number;
  let p1Jump = 0;
  let p1Crouch = 0.24;
  let p1Stride = 1.0;

  if (frame < 126) {
    const u = smoothstep(0, 126, frame);
    p1x = lerp(-2.2, 11.15, u);
    p1z = lerp(-5.1, -1.15, Math.pow(u, 0.95));
    p1Crouch = frame > 114 ? 0.42 * smoothstep(114, 126, frame) : 0.24;
    p1Stride = 1.05;
  } else if (frame <= 194) {
    const u = (frame - 126) / 68;
    p1x = lerp(11.15, 12.68, smoothstep(0, 0.55, u));
    p1z = lerp(-1.15, 0.55, u);
    p1Jump = Math.sin(clamp(u, 0, 1) * Math.PI) * 1.14;
    p1Crouch = u < 0.08 ? 0.35 : 0.08;
    p1Stride = 0.12;
  } else {
    const u = smoothstep(194, 239, frame);
    p1x = lerp(12.68, 12.15, u);
    p1z = lerp(0.55, 1.35, u);
    p1Crouch = 0.34 * (1 - u * 0.65);
    p1Stride = 0.35;
  }
  const p1Yaw = Math.atan2(0 - p1z, HOOP_RIGHT_X_M - p1x);

  // Ball trajectory: dribble -> high lob -> mid-air catch -> rim flush at frame 158!
  const lobStart: Vec3 = [6.35, 1.75, 0.85];
  const catchApex: Vec3 = [12.35, 3.46, -0.22];
  const rimCenter: Vec3 = [HOOP_RIGHT_X_M, HOOP_Y_M, 0];

  let ballPos: Vec3;
  let ballVel: Vec3 = [5.0, 0, 0];

  if (frame < 96) {
    const bouncePhase = (frame % 22) / 22;
    const bounceY = BALL_RADIUS_M + 4 * 0.9 * bouncePhase * (1 - bouncePhase);
    ballPos = [p0x + 0.55, bounceY, p0z + 0.26];
    ballVel = [6.2, 0.2, 0.2];
  } else if (frame < 100) {
    const u = (frame - 96) / 4;
    ballPos = lerpVec3([p0x + 0.45, 1.2, p0z + 0.2], lobStart, u);
    ballVel = [5.5, 4.0, -0.5];
  } else if (frame <= 148) {
    const u = (frame - 100) / 48;
    ballPos = parabola(lobStart, catchApex, 1.65, u);
    ballVel = [7.5, 4.2 * (1 - 2 * u), -1.3];
  } else if (frame <= 158) {
    // Two-handed slam down into cylinder!
    const u = smoothstep(148, 158, frame);
    ballPos = lerpVec3(catchApex, rimCenter, u);
    ballVel = [2.2, -3.5, 1.2];
  } else {
    // Drops forcefully through net and bounces
    const dt = (frame - 158) / 60;
    const rawY = HOOP_Y_M - 3.6 * dt - 0.5 * 9.81 * dt * dt;
    let y = rawY;
    if (rawY < BALL_RADIUS_M) {
      const tHit = 0.47;
      const dt2 = Math.max(0, dt - tHit);
      y = Math.max(BALL_RADIUS_M, BALL_RADIUS_M + 4.1 * dt2 - 0.5 * 9.81 * dt2 * dt2);
    }
    ballPos = [HOOP_RIGHT_X_M - 0.35 * dt, y, 0.4 * dt];
    ballVel = [-0.35, -4.5, 0.4];
  }

  // Player 1 hands: reaching high for lob -> gripping ball with both hands for flush -> brief rim hang
  let p1LeftHand: Vec3 | undefined;
  let p1RightHand: Vec3 | undefined;
  if (frame >= 134 && frame <= 162) {
    const gripPos = frame < 148 ? lerpVec3([p1x + 0.25, 2.75 + p1Jump * 0.4, p1z], catchApex, smoothstep(134, 148, frame)) : ballPos;
    p1LeftHand = [gripPos[0] - 0.06, gripPos[1] - 0.04, gripPos[2] - 0.14];
    p1RightHand = [gripPos[0] - 0.06, gripPos[1] - 0.04, gripPos[2] + 0.14];
  }

  buildPlayerSkeleton(skeletons, 0, {
    rootX: p0x,
    rootZ: p0z,
    yaw: p0Yaw,
    jumpY: 0,
    crouch: 0.26,
    lean: frame < 105 ? 0.58 : 0.18,
    stridePhase: sec * 10.5,
    strideAmp: frame < 120 ? 0.98 : 0.28,
    heightScale: 0.98,
    rightHandTarget:
      frame < 96
        ? [ballPos[0], Math.max(0.9, ballPos[1] + 0.18), ballPos[2]]
        : frame <= 116
          ? [p0x + 0.45, 2.15, p0z - 0.05]
          : undefined,
  });

  buildPlayerSkeleton(skeletons, 1, {
    rootX: p1x,
    rootZ: p1z,
    yaw: p1Yaw,
    jumpY: p1Jump,
    crouch: p1Crouch,
    lean: frame < 126 ? 0.65 : 0.18,
    stridePhase: sec * 11.0 + 0.4,
    strideAmp: p1Stride,
    heightScale: 1.04,
    leftHandTarget: p1LeftHand,
    rightHandTarget: p1RightHand,
    armsUp: frame >= 126 && frame <= 172 ? 0.95 : 0.15,
  });

  // Player 2 (Offense Right-Wing Trail)
  const p2u = smoothstep(0, 210, frame);
  const p2x = lerp(-2.9, 9.6, p2u);
  const p2z = lerp(5.3, 4.7, p2u);
  buildPlayerSkeleton(skeletons, 2, {
    rootX: p2x,
    rootZ: p2z,
    yaw: Math.atan2(0 - p2z, HOOP_RIGHT_X_M - p2x),
    jumpY: 0,
    crouch: 0.2,
    lean: 0.48,
    stridePhase: sec * 9.6 + 1.8,
    strideAmp: frame < 200 ? 0.85 : 0.25,
    heightScale: 1.01,
    armsUp: frame > 158 ? 0.7 : 0.15,
  });

  // Player 3 (Defense Rim Contestant sprinting back)
  const p3u = smoothstep(0, 145, frame);
  const p3x = lerp(3.4, 11.95, p3u);
  const p3z = lerp(-0.3, 0.35, p3u);
  const p3JumpU = clamp((frame - 138) / 48, 0, 1);
  const p3Jump = frame >= 138 && frame <= 186 ? Math.sin(p3JumpU * Math.PI) * 0.84 : 0;
  buildPlayerSkeleton(skeletons, 3, {
    rootX: p3x,
    rootZ: p3z,
    yaw: Math.atan2(p1z - p3z, p1x - p3x),
    jumpY: p3Jump,
    crouch: 0.28,
    lean: frame < 138 ? 0.55 : 0.1,
    stridePhase: sec * 10.4 + 0.9,
    strideAmp: frame < 140 ? 0.95 : 0.2,
    heightScale: 1.07,
    defensiveStance: frame < 138,
    armsUp: frame >= 138 && frame <= 184 ? 0.95 : 0.2,
  });

  // Player 4 & 5 (Trail defenders sprinting into paint)
  const p4u = smoothstep(0, 200, frame);
  const p4x = lerp(0.9, 9.4, p4u);
  const p4z = lerp(2.6, 2.1, p4u);
  buildPlayerSkeleton(skeletons, 4, {
    rootX: p4x,
    rootZ: p4z,
    yaw: Math.atan2(ballPos[2] - p4z, ballPos[0] - p4x),
    jumpY: 0,
    crouch: 0.26,
    lean: 0.55,
    stridePhase: sec * 9.8 + 2.4,
    strideAmp: frame < 195 ? 0.9 : 0.25,
    heightScale: 1.0,
  });

  const p5u = smoothstep(0, 200, frame);
  const p5x = lerp(1.4, 9.9, p5u);
  const p5z = lerp(-3.6, -2.5, p5u);
  buildPlayerSkeleton(skeletons, 5, {
    rootX: p5x,
    rootZ: p5z,
    yaw: Math.atan2(ballPos[2] - p5z, ballPos[0] - p5x),
    jumpY: 0,
    crouch: 0.26,
    lean: 0.55,
    stridePhase: sec * 9.5 + 0.3,
    strideAmp: frame < 195 ? 0.88 : 0.25,
    heightScale: 1.02,
  });

  return {
    ball: [ballPos[0], ballPos[1], ballPos[2], BALL_RADIUS_M],
    ballVelocity: ballVel,
    skeletons,
  };
}

function synthesizeFrameScene(playId: PlayPresetId, globalFrame: number): FrameScene {
  switch (playId) {
    case 'baseline-block':
      return synthesizeBaselineBlock(globalFrame);
    case 'corner-three':
      return synthesizeCornerThree(globalFrame);
    case 'fast-break-oop':
      return synthesizeFastBreakOop(globalFrame);
  }
}

/**
 * Deterministic limb-attached volumetric splat template so splats stay
 * temporally coherent on articulated players across all 240 frames.
 */
function buildPlayerSplatTemplate(splatsPerPlayer: number, isProxy: boolean): SplatAttachment[] {
  // Bone weights: torso/jersey heaviest, thighs/shorts medium, head & limbs balanced
  const boneWeights: Array<{
    boneIndex: number;
    weight: number;
    maxRadialM: number;
    radiusMm: number;
    zone: SplatAttachment['zone'];
  }> = [
    { boneIndex: 0, weight: 9, maxRadialM: 0.16, radiusMm: 92, zone: 'shorts' }, // pelvis->spine lower jersey/waist
    { boneIndex: 1, weight: 14, maxRadialM: 0.19, radiusMm: 102, zone: 'jersey' }, // spine->chest torso
    { boneIndex: 2, weight: 4, maxRadialM: 0.10, radiusMm: 68, zone: 'trim' }, // chest->neck collar
    { boneIndex: 3, weight: 6, maxRadialM: 0.105, radiusMm: 72, zone: 'head' }, // neck->head
    { boneIndex: 4, weight: 4, maxRadialM: 0.08, radiusMm: 64, zone: 'jersey' }, // chest->lShoulder
    { boneIndex: 5, weight: 4, maxRadialM: 0.06, radiusMm: 54, zone: 'skin' }, // lShoulder->lElbow
    { boneIndex: 6, weight: 3, maxRadialM: 0.05, radiusMm: 46, zone: 'skin' }, // lElbow->lWrist
    { boneIndex: 7, weight: 4, maxRadialM: 0.08, radiusMm: 64, zone: 'jersey' }, // chest->rShoulder
    { boneIndex: 8, weight: 4, maxRadialM: 0.06, radiusMm: 54, zone: 'skin' }, // rShoulder->rElbow
    { boneIndex: 9, weight: 3, maxRadialM: 0.05, radiusMm: 46, zone: 'skin' }, // rElbow->rWrist
    { boneIndex: 10, weight: 3, maxRadialM: 0.11, radiusMm: 72, zone: 'shorts' }, // pelvis->lHip
    { boneIndex: 11, weight: 5, maxRadialM: 0.095, radiusMm: 68, zone: 'shorts' }, // lHip->lKnee
    { boneIndex: 12, weight: 4, maxRadialM: 0.065, radiusMm: 54, zone: 'skin' }, // lKnee->lAnkle
    { boneIndex: 13, weight: 3, maxRadialM: 0.11, radiusMm: 72, zone: 'shorts' }, // pelvis->rHip
    { boneIndex: 14, weight: 5, maxRadialM: 0.095, radiusMm: 68, zone: 'shorts' }, // rHip->rKnee
    { boneIndex: 15, weight: 4, maxRadialM: 0.065, radiusMm: 54, zone: 'skin' }, // rKnee->rAnkle
  ];

  const totalWeight = boneWeights.reduce((acc, b) => acc + b.weight, 0);
  const template: SplatAttachment[] = [];
  const proxyScale = isProxy ? 1.38 : 1.0;

  for (let i = 0; i < splatsPerPlayer; i++) {
    // Stratified sampling across bone weights
    const pick = ((i + 0.5) / splatsPerPlayer) * totalWeight;
    let acc = 0;
    let chosen = boneWeights[0];
    for (const bw of boneWeights) {
      acc += bw.weight;
      if (pick <= acc) {
        chosen = bw;
        break;
      }
    }

    const h1 = hash01(i * 7919 + chosen.boneIndex * 104729 + 17);
    const h2 = hash01(i * 6271 + chosen.boneIndex * 31337 + 53);
    const h3 = hash01(i * 4219 + chosen.boneIndex * 9973 + 97);

    let zone = chosen.zone;
    // Lower end of calf -> basketball sneakers!
    if ((chosen.boneIndex === 12 || chosen.boneIndex === 15) && h1 > 0.72) {
      zone = 'shoe';
    }
    // Lower half of thigh -> skin knee
    if ((chosen.boneIndex === 11 || chosen.boneIndex === 14) && h1 > 0.74) {
      zone = 'skin';
    }

    template.push({
      boneIndex: chosen.boneIndex,
      u: h1,
      radialAngle: h2 * Math.PI * 2,
      radialFrac: (0.35 + 0.65 * Math.sqrt(h3)) * chosen.maxRadialM,
      radiusMm: Math.round(chosen.radiusMm * proxyScale * (0.86 + 0.28 * h3)),
      zone,
      shade: 0.86 + 0.24 * h2,
    });
  }

  return template;
}

const FULL_TEMPLATE = buildPlayerSplatTemplate(58, false); // 58 * 6 = 348 + 12 ball/trail = 360
const PROXY_TEMPLATE = buildPlayerSplatTemplate(19, true); // 19 * 6 = 114 + 6 ball/trail = 120

const SKIN_PALETTE: [number, number, number][] = [
  [148, 98, 70],
  [184, 128, 96],
  [112, 72, 50],
  [168, 114, 84],
  [132, 86, 60],
  [196, 144, 112],
];

function getZoneColor(
  playerIdx: number,
  zone: SplatAttachment['zone'],
  shade: number,
): [number, number, number] {
  const isOffense = playerIdx < 3; // Offense: Raptors red/black #E11D48; Defense: Pacers white/gold #FACC15
  let r: number;
  let g: number;
  let b: number;

  if (zone === 'jersey') {
    if (isOffense) {
      r = 225;
      g = 29;
      b = 72; // #E11D48 Raptors Crimson
    } else {
      r = 250;
      g = 204;
      b = 21; // #FACC15 Pacers Gold
    }
  } else if (zone === 'trim') {
    if (isOffense) {
      r = 248;
      g = 250;
      b = 252; // white jersey piping
    } else {
      r = 30;
      g = 58;
      b = 138; // #1E3A8A navy collar
    }
  } else if (zone === 'shorts') {
    if (isOffense) {
      r = 28;
      g = 28;
      b = 34; // Raptors black shorts
    } else {
      r = 244;
      g = 246;
      b = 250; // Pacers crisp white shorts
    }
  } else if (zone === 'shoe') {
    if (isOffense) {
      r = 240;
      g = 52;
      b = 92;
    } else {
      r = 250;
      g = 210;
      b = 45;
    }
  } else if (zone === 'head') {
    const skin = SKIN_PALETTE[playerIdx % SKIN_PALETTE.length];
    r = skin[0] * 0.92;
    g = skin[1] * 0.92;
    b = skin[2] * 0.92;
  } else {
    const skin = SKIN_PALETTE[playerIdx % SKIN_PALETTE.length];
    r = skin[0];
    g = skin[1];
    b = skin[2];
  }

  return [
    clamp(Math.round(r * shade), 0, 255),
    clamp(Math.round(g * shade), 0, 255),
    clamp(Math.round(b * shade), 0, 255),
  ];
}

export function encodeSplatSegmentWithTiming(
  opts: EncodeSplatSegmentOptions,
): EncodedSplatSegmentWithTiming {
  const isProxy = opts.quality === 'proxy';
  const baselineDegraded = Boolean(opts.baselineDegraded);
  const frameCount = opts.frameCount ?? FRAMES_PER_SEGMENT;
  const splatsPerFrame = isProxy ? PROXY_SPLATS_PER_FRAME : FULL_SPLATS_PER_FRAME;
  const psnrDb = opts.psnrDb ?? (baselineDegraded ? 32.1 : 36.4);
  const activeCamMaskLow = opts.activeCamMaskLow ?? (baselineDegraded ? 0xffffff03 : 0xffffffff);
  const activeCamMaskHigh = opts.activeCamMaskHigh ?? 0x000000ff;

  const tSynth0 = performance.now();
  const scenes: FrameScene[] = new Array(frameCount);
  const startGlobalFrame = opts.segmentIndex * frameCount;
  for (let f = 0; f < frameCount; f++) {
    scenes[f] = synthesizeFrameScene(opts.playId, startGlobalFrame + f);
  }
  const tSynth1 = performance.now();

  const byteLength = getSegmentByteLength(splatsPerFrame, frameCount, PLAYER_COUNT, JOINTS_PER_PLAYER);
  const buffer = new ArrayBuffer(byteLength);
  const view = new DataView(buffer);

  // Header (32 bytes, little-endian)
  const flags = (isProxy ? 1 : 0) | (baselineDegraded ? 2 : 0);
  view.setUint32(0, ARNP_MAGIC, true);
  view.setUint16(4, ARNP_VERSION, true);
  view.setUint16(6, opts.segmentIndex, true);
  view.setUint16(8, frameCount, true);
  view.setUint16(10, splatsPerFrame, true);
  view.setUint16(12, PLAYER_COUNT, true);
  view.setUint16(14, JOINTS_PER_PLAYER, true);
  view.setUint32(16, activeCamMaskLow >>> 0, true);
  view.setUint32(20, activeCamMaskHigh >>> 0, true);
  view.setUint32(24, Math.round(psnrDb * 100) >>> 0, true);
  view.setUint32(28, flags >>> 0, true);

  const template = isProxy ? PROXY_TEMPLATE : FULL_TEMPLATE;
  const ballSplatCount = splatsPerFrame - template.length * PLAYER_COUNT;
  let offset = ARNP_HEADER_BYTES;

  for (let f = 0; f < frameCount; f++) {
    const globalFrame = startGlobalFrame + f;
    const scene = scenes[f];

    // 1) Ball state (16 bytes)
    view.setFloat32(offset, scene.ball[0], true);
    view.setFloat32(offset + 4, scene.ball[1], true);
    view.setFloat32(offset + 8, scene.ball[2], true);
    view.setFloat32(offset + 12, scene.ball[3], true);
    offset += 16;

    // 2) Player skeletons (PLAYER_COUNT * JOINTS_PER_PLAYER * 3 * 4 bytes)
    const skel = scene.skeletons;
    for (let i = 0; i < skel.length; i++) {
      view.setFloat32(offset, skel[i], true);
      offset += 4;
    }

    // 3) Volumetric splats (splatsPerFrame * 12 bytes)
    // 3a) Articulated player splats
    for (let p = 0; p < PLAYER_COUNT; p++) {
      const pBase = p * JOINTS_PER_PLAYER * 3;
      for (let s = 0; s < template.length; s++) {
        const att = template[s];
        const [jA, jB] = SKELETON_BONES[att.boneIndex];
        const aO = pBase + jA * 3;
        const bO = pBase + jB * 3;

        const ax = skel[aO];
        const ay = skel[aO + 1];
        const az = skel[aO + 2];
        const bx = skel[bO];
        const by = skel[bO + 1];
        const bz = skel[bO + 2];

        const dx = bx - ax;
        const dy = by - ay;
        const dz = bz - az;
        const len = Math.hypot(dx, dy, dz) || 1;
        const tx = dx / len;
        const ty = dy / len;
        const tz = dz / len;

        // Orthonormal basis around bone axis
        const refX = Math.abs(ty) < 0.9 ? 0 : 1;
        const refY = Math.abs(ty) < 0.9 ? 1 : 0;
        const refZ = 0;

        let u1x = ty * refZ - tz * refY;
        let u1y = tz * refX - tx * refZ;
        let u1z = tx * refY - ty * refX;
        const u1Len = Math.hypot(u1x, u1y, u1z) || 1;
        u1x /= u1Len;
        u1y /= u1Len;
        u1z /= u1Len;

        const u2x = ty * u1z - tz * u1y;
        const u2y = tz * u1x - tx * u1z;
        const u2z = tx * u1y - ty * u1x;

        const ca = Math.cos(att.radialAngle) * att.radialFrac;
        const sa = Math.sin(att.radialAngle) * att.radialFrac;

        let sx = ax + dx * att.u + u1x * ca + u2x * sa;
        let sy = ay + dy * att.u + u1y * ca + u2y * sa;
        let sz = az + dz * att.u + u1z * ca + u2z * sa;

        const noiseSeed = globalFrame * 1315423911 + p * 65537 + s * 257;
        let conf = 0.88 + 0.11 * hash01(noiseSeed);

        if (baselineDegraded && sx > 8.5) {
          const depthFactor = clamp((sx - 8.5) / 5.5, 0.25, 1.0);
          const jx = (hash01(noiseSeed + 11) - 0.5) * 0.16 * depthFactor;
          const jy = (hash01(noiseSeed + 23) - 0.5) * 0.14 * depthFactor;
          const jz = (hash01(noiseSeed + 37) - 0.5) * 0.16 * depthFactor;
          sx += jx;
          sy = Math.max(0.02, sy + jy);
          sz += jz;
          conf = 0.32 + 0.23 * hash01(noiseSeed + 59); // 0.32..0.55
        }

        const [r, g, b] = getZoneColor(p, att.zone, att.shade);

        view.setInt16(offset, clamp(Math.round(sx * 1000), -32768, 32767), true);
        view.setInt16(offset + 2, clamp(Math.round(sy * 1000), -32768, 32767), true);
        view.setInt16(offset + 4, clamp(Math.round(sz * 1000), -32768, 32767), true);
        view.setUint16(offset + 6, clamp(att.radiusMm, 1, 65535), true);
        view.setUint8(offset + 8, r);
        view.setUint8(offset + 9, g);
        view.setUint8(offset + 10, b);
        view.setUint8(offset + 11, clamp(Math.round(conf * 255), 0, 255));
        offset += 12;
      }
    }

    // 3b) Basketball core + subtle motion trail splats
    for (let k = 0; k < ballSplatCount; k++) {
      const isCore = k < Math.ceil(ballSplatCount / 2);
      const trailFrac = isCore ? 0 : (k - Math.ceil(ballSplatCount / 2) + 1) / Math.max(1, ballSplatCount / 2);
      const h1 = hash01(globalFrame * 997 + k * 7919 + 3);
      const h2 = hash01(globalFrame * 997 + k * 7919 + 19);
      const theta = h1 * Math.PI * 2;
      const phi = (h2 - 0.5) * Math.PI;
      const shellR = isCore ? 0.065 : 0.035;

      let bx =
        scene.ball[0] -
        scene.ballVelocity[0] * trailFrac * 0.045 +
        Math.cos(theta) * Math.cos(phi) * shellR;
      let by = Math.max(
        0.04,
        scene.ball[1] -
          scene.ballVelocity[1] * trailFrac * 0.045 +
          Math.sin(phi) * shellR,
      );
      let bz =
        scene.ball[2] -
        scene.ballVelocity[2] * trailFrac * 0.045 +
        Math.sin(theta) * Math.cos(phi) * shellR;

      let conf = isCore ? 0.98 : clamp(0.68 - trailFrac * 0.35, 0.25, 0.85);
      if (baselineDegraded && bx > 8.5) {
        bx += (h1 - 0.5) * 0.08;
        bz += (h2 - 0.5) * 0.08;
        conf = 0.36 + 0.18 * h1; // 0.36..0.54
      }

      const radMm = isCore ? (isProxy ? 115 : 96) : Math.round(62 * (1 - trailFrac * 0.4));
      view.setInt16(offset, clamp(Math.round(bx * 1000), -32768, 32767), true);
      view.setInt16(offset + 2, clamp(Math.round(by * 1000), -32768, 32767), true);
      view.setInt16(offset + 4, clamp(Math.round(bz * 1000), -32768, 32767), true);
      view.setUint16(offset + 6, clamp(radMm, 1, 65535), true);
      // Basketball orange (#F97316) fading to warm amber trail
      view.setUint8(offset + 8, isCore ? 249 : 251);
      view.setUint8(offset + 9, isCore ? 115 : 146);
      view.setUint8(offset + 10, isCore ? 22 : 60);
      view.setUint8(offset + 11, clamp(Math.round(conf * 255), 0, 255));
      offset += 12;
    }
  }

  const tEncode1 = performance.now();

  return {
    buffer,
    byteLength,
    splatsPerFrame,
    frameCount,
    totalSplats: frameCount * splatsPerFrame,
    synthMs: Math.max(0.01, tSynth1 - tSynth0),
    encodeMs: Math.max(0.01, tEncode1 - tSynth1),
  };
}

export function encodeSplatSegment(opts: EncodeSplatSegmentOptions): ArrayBuffer {
  return encodeSplatSegmentWithTiming(opts).buffer;
}

export function decodeSplatSegment(
  input: ArrayBuffer | ArrayBufferView,
): DecodedSplatSegment {
  let view: DataView;
  if (input instanceof ArrayBuffer) {
    view = new DataView(input);
  } else if (ArrayBuffer.isView(input)) {
    view = new DataView(input.buffer, input.byteOffset, input.byteLength);
  } else {
    throw new Error('ARNP decode error: input must be an ArrayBuffer or ArrayBufferView');
  }

  if (view.byteLength < ARNP_HEADER_BYTES) {
    throw new Error(
      `ARNP decode error: buffer too small (${view.byteLength} bytes, minimum header is ${ARNP_HEADER_BYTES} bytes)`,
    );
  }

  const magic = view.getUint32(0, true);
  if (magic !== ARNP_MAGIC) {
    throw new Error(
      `ARNP decode error: invalid magic 0x${magic.toString(16).padStart(8, '0')} (expected 0x${ARNP_MAGIC.toString(16)})`,
    );
  }

  const version = view.getUint16(4, true);
  if (version !== ARNP_VERSION) {
    throw new Error(
      `ARNP decode error: unsupported version ${version} (expected ${ARNP_VERSION})`,
    );
  }

  const segmentIndex = view.getUint16(6, true);
  const frameCount = view.getUint16(8, true);
  const splatsPerFrame = view.getUint16(10, true);
  const playerCount = view.getUint16(12, true);
  const jointsPerPlayer = view.getUint16(14, true);
  // 16..19 activeCamMaskLow, 20..23 activeCamMaskHigh
  const psnrTimes100 = view.getUint32(24, true);
  const flags = view.getUint32(28, true);

  if (frameCount === 0 || splatsPerFrame === 0 || playerCount === 0 || jointsPerPlayer === 0) {
    throw new Error(
      `ARNP decode error: invalid dimensions (frames=${frameCount}, splats=${splatsPerFrame}, players=${playerCount}, joints=${jointsPerPlayer})`,
    );
  }

  const expectedByteLength = getSegmentByteLength(
    splatsPerFrame,
    frameCount,
    playerCount,
    jointsPerPlayer,
  );
  if (view.byteLength !== expectedByteLength) {
    throw new Error(
      `ARNP decode error: byte length mismatch (expected ${expectedByteLength} bytes, got ${view.byteLength} bytes)`,
    );
  }

  const skelFloatCount = playerCount * jointsPerPlayer * 3;
  const frames: DecodedSplatFrame[] = new Array(frameCount);
  let offset = ARNP_HEADER_BYTES;

  for (let f = 0; f < frameCount; f++) {
    const ball: [number, number, number, number] = [
      view.getFloat32(offset, true),
      view.getFloat32(offset + 4, true),
      view.getFloat32(offset + 8, true),
      view.getFloat32(offset + 12, true),
    ];
    offset += 16;

    const skeletons = new Float32Array(skelFloatCount);
    for (let i = 0; i < skelFloatCount; i++) {
      skeletons[i] = view.getFloat32(offset, true);
      offset += 4;
    }

    const positions = new Float32Array(splatsPerFrame * 3);
    const colors = new Float32Array(splatsPerFrame * 3);
    const sizes = new Float32Array(splatsPerFrame);
    const confidence = new Float32Array(splatsPerFrame);

    for (let s = 0; s < splatsPerFrame; s++) {
      const p3 = s * 3;
      positions[p3] = view.getInt16(offset, true) / 1000;
      positions[p3 + 1] = view.getInt16(offset + 2, true) / 1000;
      positions[p3 + 2] = view.getInt16(offset + 4, true) / 1000;
      sizes[s] = view.getUint16(offset + 6, true) / 1000;
      colors[p3] = view.getUint8(offset + 8) / 255;
      colors[p3 + 1] = view.getUint8(offset + 9) / 255;
      colors[p3 + 2] = view.getUint8(offset + 10) / 255;
      confidence[s] = view.getUint8(offset + 11) / 255;
      offset += 12;
    }

    frames[f] = {
      frameIndex: segmentIndex * frameCount + f,
      ball,
      skeletons,
      positions,
      colors,
      sizes,
      confidence,
    };
  }

  return {
    version,
    segmentIndex,
    frameCount,
    splatsPerFrame,
    playerCount,
    jointsPerPlayer,
    psnrDb: psnrTimes100 / 100,
    isProxy: (flags & 1) !== 0,
    baselineDegraded: (flags & 2) !== 0,
    byteLength: view.byteLength,
    frames,
  };
}
