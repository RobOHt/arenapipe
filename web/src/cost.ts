/** How much decoding it takes to read one frame of a video file. The same rules as arenapipe/rig.py. */

export interface FileSample {
  /** Presentation and decode time in the file's own units. */
  pts: number;
  size: number;
  key: boolean;
}

export interface FileCost {
  frames: number;
  keyframes: number;
  /** Frames between keyframes: smallest, median, largest. */
  spacing: { min: number; median: number; max: number };
  /** Frames through the decoder to read one frame at random, on average, itself included. */
  decodedPerRead: number;
  worstRead: number;
  bytes: number;
  /** Compressed bytes that have to be fetched for that read, on average. */
  bytesPerRead: number;
}

/** `samples` are in file order, which is the order a decoder reads them. */
export function fileCost(samples: FileSample[]): FileCost {
  if (samples.length === 0) throw new Error('This file has no frames.');
  if (!samples[0]!.key) throw new Error("This file doesn't start with a keyframe.");
  const keys: number[] = [];
  const before = new Float64Array(samples.length + 1);
  samples.forEach((s, i) => {
    if (s.key) keys.push(i);
    before[i + 1] = before[i]! + s.size;
  });

  let decoded = 0;
  let read = 0;
  let worst = 0;
  let k = 0;
  samples.forEach((s, i) => {
    if (k + 1 < keys.length && keys[k + 1]! <= i) k += 1;
    // A frame shown before its keyframe leans on the keyframe before that one as well.
    const start = k > 0 && s.pts < samples[keys[k]!]!.pts ? keys[k - 1]! : keys[k]!;
    decoded += i - start + 1;
    read += before[i + 1]! - before[start]!;
    worst = Math.max(worst, i - start + 1);
  });

  const gaps = keys.map((at, n) => (keys[n + 1] ?? samples.length) - at);
  // The last group is often cut short by the end of the file, so it only counts when it's the only one.
  const full = (gaps.length > 1 ? gaps.slice(0, -1) : gaps).sort((a, b) => a - b);
  return {
    frames: samples.length,
    keyframes: keys.length,
    spacing: { min: full[0]!, median: full[Math.floor(full.length / 2)]!, max: full[full.length - 1]! },
    decodedPerRead: decoded / samples.length,
    worstRead: worst,
    bytes: before[samples.length]!,
    bytesPerRead: read / samples.length,
  };
}

/** Frames that have to be decoded to show one moment from every camera, when each file has a keyframe every `window`. */
export function momentCost(moment: number, window: number, cameras: number): number {
  return cameras * ((moment % window) + 1);
}

export function formatBytes(bytes: number): string {
  if (bytes < 1000) return `${Math.round(bytes)} B`;
  const units = ['KB', 'MB', 'GB', 'TB'];
  let value = bytes / 1000;
  let unit = 0;
  while (value >= 999.5 && unit < units.length - 1) {
    value /= 1000;
    unit += 1;
  }
  return `${value >= 100 ? Math.round(value) : value.toFixed(value >= 10 ? 1 : 2).replace(/\.?0+$/, '')} ${units[unit]}`;
}

export function formatCount(n: number): string {
  return Math.round(n).toLocaleString('en-CA');
}
