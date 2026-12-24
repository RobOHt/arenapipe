/** Loads the play. A row is one camera over two seconds, a column is one moment from every camera. */
import { decode, type Stream } from './decode';
import { headerBytes, unpack, type Packet } from './pack';

export interface Play {
  width: number;
  height: number;
  fps: number;
  cameras: number;
  moments: number;
  /** Frames between keyframes in a camera file. */
  window: number;
  firstSecond: number;
  codec: { cam: string; moment: string };
  setup: { cam: number[]; moment: number[] };
  camSizes: number[][][];
  momentBytes: number[];
  rig: [number, number, number][];
  /** Folder with the video files, named after their contents. */
  files: string;
  hd: { width: number; height: number; codec: string; setup: number[]; momentBytes: number[] } | null;
}

export interface Trial {
  how: 'cameras' | 'moment';
  moment: number;
  decoded: number;
  used: number;
  bytes: number;
  fetchMs: number;
  decodeMs: number;
}

export type OnDecoded = (camera: number, moment: number, kept: boolean) => void;

const release = (pictures: Iterable<ImageBitmap>) => {
  for (const p of pictures) p.close();
};

/** Keeps the last few sets of pictures and frees the rest. */
class Shelf {
  private held = new Map<string, ImageBitmap[]>();
  constructor(private room: number) {}

  get(key: string): ImageBitmap[] | undefined {
    const found = this.held.get(key);
    if (found) {
      this.held.delete(key);
      this.held.set(key, found);
    }
    return found;
  }

  peek(key: string): ImageBitmap[] | undefined {
    return this.held.get(key);
  }

  put(key: string, pictures: ImageBitmap[]): void {
    const old = this.held.get(key);
    if (old) release(old);
    this.held.delete(key);
    this.held.set(key, pictures);
    while (this.held.size > this.room) {
      const [first, gone] = this.held.entries().next().value!;
      this.held.delete(first);
      release(gone);
    }
  }
}

export class Footage {
  readonly rows = new Shelf(3);
  readonly columns = new Shelf(1);
  readonly hd = new Shelf(1);
  private readonly cam: Stream;
  private readonly moment: Stream;
  private readonly sharp: Stream | null;

  constructor(
    readonly play: Play,
    private readonly base: string,
  ) {
    const { width, height, codec, setup, hd } = play;
    this.cam = { codec: codec.cam, setup: new Uint8Array(setup.cam), width, height };
    this.moment = { codec: codec.moment, setup: new Uint8Array(setup.moment), width, height };
    this.sharp = hd && { codec: hd.codec, setup: new Uint8Array(hd.setup), width: hd.width, height: hd.height };
  }

  get stream(): Stream {
    return this.cam;
  }

  windowOf(moment: number): number {
    return Math.floor(moment / this.play.window);
  }

  /** The best picture in memory right now, if there is one. */
  picture(camera: number, moment: number): ImageBitmap | undefined {
    return (
      this.hd.peek(`${moment}`)?.[camera] ??
      this.columns.peek(`${moment}`)?.[camera] ??
      this.rows.peek(`${camera}/${this.windowOf(moment)}`)?.[moment % this.play.window]
    );
  }

  async row(camera: number, window: number, signal: AbortSignal, onDecoded?: OnDecoded): Promise<void> {
    const key = `${camera}/${window}`;
    if (this.rows.get(key)) return;
    const bytes = await this.get(`cam/${camera}-${window}.bin`, signal);
    this.rows.put(key, await this.pictures(this.cam, unpack(bytes), signal, (i) =>
      onDecoded?.(camera, window * this.play.window + i, false)));
  }

  async column(moment: number, signal: AbortSignal, onDecoded?: OnDecoded): Promise<void> {
    if (this.columns.get(`${moment}`)) return;
    const bytes = await this.get(`moment/${moment}.bin`, signal);
    this.columns.put(`${moment}`, await this.pictures(this.moment, unpack(bytes), signal, (i) =>
      onDecoded?.(i, moment, true)));
  }

  async sharpen(moment: number, signal: AbortSignal): Promise<void> {
    if (!this.sharp || this.hd.get(`${moment}`)) return;
    const bytes = await this.get(`hd/${moment}.bin`, signal);
    this.hd.put(`${moment}`, await this.pictures(this.sharp, unpack(bytes), signal));
  }

  /** What a camera file has to give up before one of its frames can be shown. */
  need(camera: number, moment: number): { packets: number; bytes: number } {
    const packets = (moment % this.play.window) + 1;
    const sizes = this.play.camSizes[camera]![this.windowOf(moment)]!;
    return { packets, bytes: headerBytes(sizes.length) + sizes.slice(0, packets).reduce((a, b) => a + b, 0) };
  }

  /** Get one moment from all cameras, one of two ways, and measure it. The pictures stay on the shelf. */
  async trial(how: Trial['how'], moment: number, signal: AbortSignal, onDecoded: OnDecoded): Promise<Trial> {
    const { cameras, window } = this.play;
    const started = performance.now();
    const packets: Packet[] = [];
    const place: { camera: number; moment: number; kept: boolean }[] = [];
    let bytes = 0;
    if (how === 'cameras') {
      const files = await Promise.all(Array.from({ length: cameras }, async (_, c) => {
        const need = this.need(c, moment);
        return { need, data: await this.get(`cam/${c}-${this.windowOf(moment)}.bin`, signal, need.bytes) };
      }));
      files.forEach(({ need, data }, c) => {
        bytes += data.byteLength;
        unpack(data, need.packets).forEach((p, i) => {
          packets.push(p);
          place.push({ camera: c, moment: this.windowOf(moment) * window + i, kept: i === need.packets - 1 });
        });
      });
    } else {
      const data = await this.get(`moment/${moment}.bin`, signal);
      bytes = data.byteLength;
      unpack(data).forEach((p, c) => {
        packets.push(p);
        place.push({ camera: c, moment, kept: true });
      });
    }
    const arrived = performance.now();
    const kept: Promise<ImageBitmap>[] = [];
    await decode(how === 'cameras' ? this.cam : this.moment, packets, (i, picture) => {
      const at = place[i]!;
      onDecoded(at.camera, at.moment, at.kept);
      if (at.kept) kept.push(createImageBitmap(picture).finally(() => picture.close()));
      else picture.close();
    }, signal);
    const pictures = await Promise.all(kept);
    const done = performance.now();
    this.columns.put(`${moment}`, pictures);
    return { how, moment, decoded: packets.length, used: pictures.length, bytes, fetchMs: arrived - started, decodeMs: done - arrived };
  }

  private async pictures(stream: Stream, packets: Packet[], signal: AbortSignal, each?: (i: number) => void): Promise<ImageBitmap[]> {
    const jobs: Promise<ImageBitmap>[] = [];
    try {
      await decode(stream, packets, (i, picture) => {
        jobs.push(createImageBitmap(picture).finally(() => picture.close()));
        each?.(i);
      }, signal);
      return await Promise.all(jobs);
    } catch (e) {
      const settled = await Promise.allSettled(jobs);
      release(settled.flatMap((s) => (s.status === 'fulfilled' ? [s.value] : [])));
      throw e;
    }
  }

  /** Fetch a file, or only its first bytes. */
  private async get(path: string, signal: AbortSignal, first?: number): Promise<Uint8Array> {
    const res = await fetch(`${this.base}${path}`, { signal, headers: first ? { Range: `bytes=0-${first - 1}` } : {} });
    if (!res.ok) throw new Error(`${path} came back with ${res.status}`);
    const data = new Uint8Array(await res.arrayBuffer());
    if (first && data.byteLength < first) throw new Error(`${path} is cut short`);
    return first ? data.subarray(0, first) : data;
  }
}
