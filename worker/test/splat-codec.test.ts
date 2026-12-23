import { describe, expect, it } from 'vitest';
import type { PlayPresetId } from '../../shared/types';
import {
  ARNP_HEADER_BYTES,
  ARNP_MAGIC,
  FRAMES_PER_SEGMENT,
  FULL_SPLATS_PER_FRAME,
  HOOP_RIGHT_X_M,
  HOOP_Y_M,
  JOINTS_PER_PLAYER,
  PLAYER_COUNT,
  PLAY_PRESETS,
  PROXY_SPLATS_PER_FRAME,
  SKELETON_BONES,
  decodeSplatSegment,
  encodeSplatSegment,
  getSegmentByteLength,
} from '../../shared/splat-codec';

const ALL_PLAYS: PlayPresetId[] = ['baseline-block', 'corner-three', 'fast-break-oop'];

describe('splat-codec (ARNP v1)', () => {
  it('defines 3 realistic 4s 60fps basketball play presets and a valid 17-joint skeleton', () => {
    expect(Object.keys(PLAY_PRESETS).sort()).toEqual([...ALL_PLAYS].sort());
    for (const id of ALL_PLAYS) {
      const meta = PLAY_PRESETS[id];
      expect(meta.durationSec).toBe(4.0);
      expect(meta.fps).toBe(60);
      expect(meta.keyMomentFrame).toBeGreaterThan(60);
      expect(meta.keyMomentFrame).toBeLessThan(220);
    }

    expect(SKELETON_BONES.length).toBe(16);
    const seen = new Set<number>();
    for (const [a, b] of SKELETON_BONES) {
      expect(a).toBeGreaterThanOrEqual(0);
      expect(a).toBeLessThan(JOINTS_PER_PLAYER);
      expect(b).toBeGreaterThanOrEqual(0);
      expect(b).toBeLessThan(JOINTS_PER_PLAYER);
      seen.add(a);
      seen.add(b);
    }
    expect(seen.size).toBe(JOINTS_PER_PLAYER);
  });

  it('roundtrips full-quality ARNP v1 segments cleanly for all 3 plays', () => {
    const expectedFullBytes = getSegmentByteLength(FULL_SPLATS_PER_FRAME, FRAMES_PER_SEGMENT);
    expect(expectedFullBytes).toBe(166832);

    for (const playId of ALL_PLAYS) {
      for (const segmentIndex of [0, 3, 5, 7]) {
        const buf = encodeSplatSegment({
          playId,
          segmentIndex,
          quality: 'full',
          baselineDegraded: false,
          psnrDb: 36.4,
        });
        expect(buf.byteLength).toBe(expectedFullBytes);

        const decoded = decodeSplatSegment(buf);
        expect(decoded.version).toBe(1);
        expect(decoded.segmentIndex).toBe(segmentIndex);
        expect(decoded.frameCount).toBe(FRAMES_PER_SEGMENT);
        expect(decoded.splatsPerFrame).toBe(FULL_SPLATS_PER_FRAME);
        expect(decoded.playerCount).toBe(PLAYER_COUNT);
        expect(decoded.jointsPerPlayer).toBe(JOINTS_PER_PLAYER);
        expect(decoded.psnrDb).toBeCloseTo(36.4, 2);
        expect(decoded.isProxy).toBe(false);
        expect(decoded.baselineDegraded).toBe(false);
        expect(decoded.byteLength).toBe(expectedFullBytes);
        expect(decoded.frames.length).toBe(FRAMES_PER_SEGMENT);

        const firstFrame = decoded.frames[0];
        const lastFrame = decoded.frames[FRAMES_PER_SEGMENT - 1];
        expect(firstFrame.frameIndex).toBe(segmentIndex * FRAMES_PER_SEGMENT);
        expect(lastFrame.frameIndex).toBe(segmentIndex * FRAMES_PER_SEGMENT + FRAMES_PER_SEGMENT - 1);

        expect(firstFrame.skeletons.length).toBe(PLAYER_COUNT * JOINTS_PER_PLAYER * 3);
        expect(firstFrame.positions.length).toBe(FULL_SPLATS_PER_FRAME * 3);
        expect(firstFrame.colors.length).toBe(FULL_SPLATS_PER_FRAME * 3);
        expect(firstFrame.sizes.length).toBe(FULL_SPLATS_PER_FRAME);
        expect(firstFrame.confidence.length).toBe(FULL_SPLATS_PER_FRAME);

        // Sanity bounds on ball and splats
        expect(firstFrame.ball[1]).toBeGreaterThanOrEqual(0.1);
        expect(firstFrame.ball[3]).toBeCloseTo(0.121, 2);
        for (let i = 0; i < firstFrame.confidence.length; i++) {
          expect(firstFrame.confidence[i]).toBeGreaterThanOrEqual(0);
          expect(firstFrame.confidence[i]).toBeLessThanOrEqual(1);
          expect(firstFrame.sizes[i]).toBeGreaterThan(0);
        }
      }
    }
  });

  it('produces biomechanically accurate key moments for each basketball play', () => {
    // 1) Baseline block: swat at frame 165 (segment 5, local frame 15) reverses ball X direction
    const blockSeg = decodeSplatSegment(
      encodeSplatSegment({ playId: 'baseline-block', segmentIndex: 5 }),
    );
    const f164 = blockSeg.frames[14];
    const f165 = blockSeg.frames[15];
    const f175 = blockSeg.frames[25];
    expect(f165.frameIndex).toBe(165);
    expect(f165.ball[0]).toBeGreaterThan(11.5);
    expect(f165.ball[1]).toBeGreaterThan(2.7);
    // Ball was moving toward rim before swat, and recoils backward after swat
    expect(f165.ball[0]).toBeGreaterThan(f164.ball[0]);
    expect(f175.ball[0]).toBeLessThan(f165.ball[0] - 0.5);

    // 2) Corner three: high arc > 4.5m and arrives at right hoop at frame 195 (segment 6, local frame 15)
    const threeMid = decodeSplatSegment(
      encodeSplatSegment({ playId: 'corner-three', segmentIndex: 5 }),
    );
    const threeSwish = decodeSplatSegment(
      encodeSplatSegment({ playId: 'corner-three', segmentIndex: 6 }),
    );
    const peakBallY = Math.max(...threeMid.frames.map((f) => f.ball[1]));
    expect(peakBallY).toBeGreaterThan(4.5);
    const f195 = threeSwish.frames[15];
    expect(f195.frameIndex).toBe(195);
    expect(f195.ball[0]).toBeCloseTo(HOOP_RIGHT_X_M, 1);
    expect(f195.ball[1]).toBeCloseTo(HOOP_Y_M, 1);
    expect(Math.abs(f195.ball[2])).toBeLessThan(0.2);

    // 3) Fast break alley-oop: two-handed flush at right hoop at frame 158 (segment 5, local frame 8)
    const oopSeg = decodeSplatSegment(
      encodeSplatSegment({ playId: 'fast-break-oop', segmentIndex: 5 }),
    );
    const f158 = oopSeg.frames[8];
    expect(f158.frameIndex).toBe(158);
    expect(f158.ball[0]).toBeCloseTo(HOOP_RIGHT_X_M, 1);
    expect(f158.ball[1]).toBeCloseTo(HOOP_Y_M, 1);
  });

  it('produces compact proxy segments with 3x fewer splats per frame', () => {
    const fullBuf = encodeSplatSegment({
      playId: 'baseline-block',
      segmentIndex: 5,
      quality: 'full',
    });
    const proxyBuf = encodeSplatSegment({
      playId: 'baseline-block',
      segmentIndex: 5,
      quality: 'proxy',
    });

    const fullDec = decodeSplatSegment(fullBuf);
    const proxyDec = decodeSplatSegment(proxyBuf);

    expect(fullDec.splatsPerFrame).toBe(FULL_SPLATS_PER_FRAME);
    expect(proxyDec.splatsPerFrame).toBe(PROXY_SPLATS_PER_FRAME);
    expect(fullDec.splatsPerFrame / proxyDec.splatsPerFrame).toBe(3);
    expect(proxyDec.isProxy).toBe(true);
    expect(proxyBuf.byteLength).toBe(80432);
    expect(proxyBuf.byteLength).toBeLessThan(fullBuf.byteLength * 0.5);
  });

  it('degrades baseline-side splats (x > 8.5) confidence and adds radial jitter when baselineDegraded=true', () => {
    const healthy = decodeSplatSegment(
      encodeSplatSegment({
        playId: 'baseline-block',
        segmentIndex: 5,
        quality: 'full',
        baselineDegraded: false,
      }),
    );
    const degraded = decodeSplatSegment(
      encodeSplatSegment({
        playId: 'baseline-block',
        segmentIndex: 5,
        quality: 'full',
        baselineDegraded: true,
      }),
    );

    expect(degraded.baselineDegraded).toBe(true);

    const frameH = healthy.frames[15]; // frame 165 — action right at baseline hoop!
    const frameD = degraded.frames[15];

    let baselineCount = 0;
    let healthyConfSum = 0;
    let degradedConfSum = 0;
    let posDeltaSum = 0;

    for (let s = 0; s < FULL_SPLATS_PER_FRAME; s++) {
      const hx = frameH.positions[s * 3];
      if (hx > 8.5) {
        baselineCount += 1;
        healthyConfSum += frameH.confidence[s];
        degradedConfSum += frameD.confidence[s];
        expect(frameD.confidence[s]).toBeGreaterThanOrEqual(0.31);
        expect(frameD.confidence[s]).toBeLessThanOrEqual(0.56);

        const dx = frameD.positions[s * 3] - hx;
        const dy = frameD.positions[s * 3 + 1] - frameH.positions[s * 3 + 1];
        const dz = frameD.positions[s * 3 + 2] - frameH.positions[s * 3 + 2];
        posDeltaSum += Math.hypot(dx, dy, dz);
      }
    }

    expect(baselineCount).toBeGreaterThan(100);
    expect(healthyConfSum / baselineCount).toBeGreaterThan(0.84);
    expect(degradedConfSum / baselineCount).toBeLessThan(0.55);
    expect(posDeltaSum / baselineCount).toBeGreaterThan(0.015);
  });

  it('is strictly deterministic across repeated encodes', () => {
    const opts = {
      playId: 'corner-three' as PlayPresetId,
      segmentIndex: 4,
      quality: 'full' as const,
      baselineDegraded: true,
      psnrDb: 32.4,
    };
    const a = new Uint8Array(encodeSplatSegment(opts));
    const b = new Uint8Array(encodeSplatSegment(opts));
    expect(a.byteLength).toBe(b.byteLength);
    expect(Buffer.compare(a, b)).toBe(0);
  });

  it('validates magic, version, dimensions, and byte length with descriptive errors', () => {
    // 1) Too small
    expect(() => decodeSplatSegment(new ArrayBuffer(12))).toThrow(/too small/i);

    // 2) Bad magic
    const badMagic = encodeSplatSegment({ playId: 'baseline-block', segmentIndex: 0 });
    new DataView(badMagic).setUint32(0, 0xdeadbeef, true);
    expect(() => decodeSplatSegment(badMagic)).toThrow(/invalid magic/i);

    // 3) Bad version
    const badVer = encodeSplatSegment({ playId: 'baseline-block', segmentIndex: 0 });
    new DataView(badVer).setUint16(4, 99, true);
    expect(() => decodeSplatSegment(badVer)).toThrow(/unsupported version/i);

    // 4) Truncated payload
    const valid = encodeSplatSegment({ playId: 'baseline-block', segmentIndex: 0 });
    expect(() => decodeSplatSegment(valid.slice(0, valid.byteLength - 24))).toThrow(
      /length mismatch/i,
    );

    // 5) Zero frameCount
    const zeroFrames = new ArrayBuffer(ARNP_HEADER_BYTES);
    const zv = new DataView(zeroFrames);
    zv.setUint32(0, ARNP_MAGIC, true);
    zv.setUint16(4, 1, true);
    zv.setUint16(8, 0, true);
    expect(() => decodeSplatSegment(zeroFrames)).toThrow(/invalid dimensions/i);
  });
});
