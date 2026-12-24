/** Reads the frame table of MP4 and MOV files in the browser. Nothing is uploaded and no video is decoded. */
import { fileCost, type FileCost, type FileSample } from './cost';

export interface Checked {
  name: string;
  codec: string;
  width: number;
  height: number;
  fps: number;
  cost: FileCost;
}

const PIECE = 1 << 20;
const PATIENCE = 512 << 20;

/** Anything with slices of bytes, so the same code runs on a dropped file and in the tests. */
export interface Bytes {
  name: string;
  size: number;
  slice(from: number, to: number): { arrayBuffer(): Promise<ArrayBuffer> };
}

export async function checkFile(file: Bytes): Promise<Checked> {
  const { createFile, MP4BoxBuffer } = await import('mp4box');
  const mp4 = createFile(false);
  let track: { id: number; codec: string; width: number; height: number } | undefined;
  let ready = false;
  let problem = '';
  let fragmented = false;
  mp4.onError = (_module: string, message: string) => (problem ||= message);
  mp4.onReady = (info) => {
    ready = true;
    fragmented = info.isFragmented;
    const video = info.videoTracks[0];
    if (video) track = { id: video.id, codec: video.codec, width: video.video?.width ?? 0, height: video.video?.height ?? 0 };
  };

  let at = 0;
  let read = 0;
  while (at < file.size && !problem && (!ready || fragmented)) {
    if (read > PATIENCE) break;
    const piece = await file.slice(at, Math.min(file.size, at + PIECE)).arrayBuffer();
    read += piece.byteLength;
    const next = mp4.appendBuffer(MP4BoxBuffer.fromArrayBuffer(piece, at));
    at = next !== undefined && next > at ? next : at + piece.byteLength;
  }
  mp4.flush();
  if (!ready) throw new Error(problem || "This isn't an MP4 or MOV file, or its frame table is missing.");
  if (!track) throw new Error('There is no video in this file.');

  const info = mp4.getTrackSamplesInfo(track.id);
  const samples: FileSample[] = info.map((s) => ({ pts: s.cts, size: s.size, key: s.is_sync }));
  const cost = fileCost(samples);
  const first = info[0]!;
  const last = info[info.length - 1]!;
  const seconds = (last.dts + last.duration - first.dts) / first.timescale;
  return { name: file.name, codec: track.codec, width: track.width, height: track.height, fps: seconds > 0 ? samples.length / seconds : 0, cost };
}
