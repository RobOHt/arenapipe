/** Shows one picture out of the 36 x 150, and decides what to load so the next one is ready. */
import type { Footage, OnDecoded, Trial } from './footage';
import { type DecodeMap, PASSED, USED } from './map';

export interface View {
  camera: number;
  moment: number;
  playing: boolean;
}

interface Hooks {
  onView: (view: View) => void;
  onBusy: (busy: boolean) => void;
  onError: (error: unknown) => void;
}

/** A load that a newer one replaces. */
class Slot {
  private current: AbortController | null = null;
  key = '';

  start(key: string): AbortSignal | null {
    if (this.key === key) return null;
    this.stop();
    this.key = key;
    this.current = new AbortController();
    return this.current.signal;
  }

  finish(key: string): void {
    if (this.key === key) this.key = '';
  }

  stop(): void {
    this.current?.abort();
    this.current = null;
    this.key = '';
  }
}

export class Player {
  private view: View;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly rows = new Slot();
  private readonly ahead = new Slot();
  private readonly column = new Slot();
  private readonly sharp = new Slot();
  private readonly trials = new Slot();
  private clock = { moment: 0, at: 0 };
  private rest = 0;
  private spin = 0;
  private scrubbing = false;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly footage: Footage,
    private readonly map: DecodeMap,
    start: { camera: number; moment: number },
    private readonly hooks: Hooks,
  ) {
    this.view = { ...start, playing: false };
    this.ctx = canvas.getContext('2d', { alpha: false })!;
    new ResizeObserver(() => this.draw()).observe(canvas);
    this.listen();
    document.addEventListener('visibilitychange', () => document.hidden && this.freeze());
  }

  get now(): View {
    return { ...this.view };
  }

  /** Move to another camera at the same moment. */
  turn(camera: number): void {
    const { cameras } = this.footage.play;
    this.view.camera = ((camera % cameras) + cameras) % cameras;
    this.refresh();
  }

  /** Move to another moment. While dragging, only the current camera's file is used. */
  seek(moment: number, dragging = false, camera = this.view.camera): void {
    this.cancelSpin();
    this.pause();
    const changed = moment !== this.view.moment;
    if (changed) this.map.clear();
    this.scrubbing = dragging;
    this.view.moment = Math.min(this.footage.play.moments - 1, Math.max(0, moment));
    this.view.camera = camera;
    this.refresh();
  }

  togglePlay(): void {
    if (this.view.playing) this.freeze();
    else this.play();
  }

  play(): void {
    this.cancelSpin();
    this.trials.stop();
    this.column.stop();
    this.sharp.stop();
    this.scrubbing = false;
    this.view.playing = true;
    this.map.clear();
    this.clock = { moment: this.view.moment, at: performance.now() };
    this.refresh();
    requestAnimationFrame((t) => this.tick(t));
  }

  freeze(): void {
    if (!this.view.playing) return;
    this.pause();
    this.map.clear();
    this.refresh();
  }

  /** One slow trip round the court, so it's clear that the picture can be turned. */
  swing(): void {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const { cameras } = this.footage.play;
    const from = this.view.camera;
    const began = performance.now();
    const step = (t: number) => {
      const x = Math.min(1, (t - began) / 3200);
      const eased = x < 0.5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2;
      this.turn(from + Math.round(eased * cameras));
      this.spin = x < 1 ? requestAnimationFrame(step) : 0;
    };
    this.spin = requestAnimationFrame(step);
  }

  async trial(how: Trial['how'], moment: number): Promise<Trial | null> {
    this.cancelSpin();
    this.pause();
    for (const slot of [this.rows, this.ahead, this.column, this.sharp]) slot.stop();
    this.trials.stop();
    const key = `${how}/${moment}/${performance.now()}`;
    const signal = this.trials.start(key)!;
    this.scrubbing = false;
    this.map.clear();
    this.hooks.onBusy(true);
    try {
      const result = await this.footage.trial(how, moment, signal, this.light);
      this.view.moment = moment;
      this.trials.finish(key);
      this.refresh();
      return result;
    } catch (e) {
      if (!signal.aborted) this.hooks.onError(e);
      return null;
    } finally {
      this.trials.finish(key);
      this.hooks.onBusy(false);
    }
  }

  private light: OnDecoded = (camera, moment, kept) => this.map.mark(camera, moment, kept ? USED : PASSED);

  private pause(): void {
    this.view.playing = false;
    this.ahead.stop();
  }

  private cancelSpin(): void {
    if (this.spin) cancelAnimationFrame(this.spin);
    this.spin = 0;
  }

  private refresh(): void {
    this.draw();
    this.map.point(this.view.camera, this.view.moment);
    this.hooks.onView(this.now);
    void this.load();
  }

  private async load(): Promise<void> {
    const { footage } = this;
    const { camera, moment, playing } = this.view;
    if (this.trials.key) return;
    if (playing || this.scrubbing) {
      const window = footage.windowOf(moment);
      const needed = this.run(this.rows, `${camera}/${window}`, (s) => footage.row(camera, window, s, this.light));
      if (playing) {
        await needed;
        const next = (window + 1) % Math.ceil(footage.play.moments / footage.play.window);
        if (this.view.playing) void this.run(this.ahead, `${camera}/${next}`, (s) => footage.row(camera, next, s, this.light));
      }
      return;
    }
    this.rows.stop();
    await this.run(this.column, `${moment}`, (s) => footage.column(moment, s, this.light));
    clearTimeout(this.rest);
    this.rest = window.setTimeout(() => {
      if (this.view.playing || this.scrubbing || this.view.moment !== moment || !this.wantsSharp()) return;
      void this.run(this.sharp, `${moment}`, (s) => footage.sharpen(moment, s));
    }, 350);
  }

  private wantsSharp(): boolean {
    const saver = (navigator as { connection?: { saveData?: boolean } }).connection?.saveData === true;
    return this.footage.play.hd !== null && this.canvas.clientWidth >= 720 && !saver;
  }

  private async run(slot: Slot, key: string, job: (signal: AbortSignal) => Promise<void>): Promise<void> {
    const signal = slot.start(key);
    if (!signal) return;
    const slow = window.setTimeout(() => !this.hasPicture() && this.hooks.onBusy(true), 180);
    try {
      await job(signal);
      this.draw();
    } catch (e) {
      if (!signal.aborted) this.hooks.onError(e);
    } finally {
      clearTimeout(slow);
      slot.finish(key);
      if (!signal.aborted) this.hooks.onBusy(false);
    }
  }

  private hasPicture(): boolean {
    return this.footage.picture(this.view.camera, this.view.moment) !== undefined;
  }

  private draw(): void {
    const { canvas, ctx } = this;
    const scale = Math.min(devicePixelRatio || 1, 1920 / Math.max(1, canvas.clientWidth));
    const w = Math.round(canvas.clientWidth * scale);
    const h = Math.round(canvas.clientHeight * scale);
    if (!w || !h) return;
    const picture = this.footage.picture(this.view.camera, this.view.moment);
    if (!picture) return;
    if (canvas.width !== w || canvas.height !== h) [canvas.width, canvas.height] = [w, h];
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(picture, 0, 0, w, h);
    canvas.dataset.shown = `${this.view.camera}/${this.view.moment}`;
  }

  private tick(t: number): void {
    if (!this.view.playing) return;
    const { fps, moments } = this.footage.play;
    const due = (this.clock.moment + Math.max(0, Math.floor(((t - this.clock.at) * fps) / 1000))) % moments;
    if (due !== this.view.moment) {
      if (this.footage.picture(this.view.camera, due)) {
        if (due < this.view.moment) this.map.clear();
        this.view.moment = due;
        this.map.mark(this.view.camera, due, USED);
        this.refresh();
      } else {
        // The next picture isn't decoded yet, so hold the clock here.
        this.clock = { moment: this.view.moment, at: t };
        void this.load();
      }
    }
    requestAnimationFrame((n) => this.tick(n));
  }

  /** Dragging sideways walks round the court, half way round for the width of the picture. */
  private listen(): void {
    const { canvas } = this;
    const { cameras } = this.footage.play;
    let from: { x: number; camera: number } | null = null;
    let trail: { x: number; t: number }[] = [];
    canvas.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      this.cancelSpin();
      canvas.setPointerCapture(e.pointerId);
      from = { x: e.clientX, camera: this.view.camera };
      trail = [{ x: e.clientX, t: e.timeStamp }];
    });
    canvas.addEventListener('pointermove', (e) => {
      if (!from) return;
      const turned = Math.round(((e.clientX - from.x) / canvas.clientWidth) * (cameras / 2));
      trail = [...trail.filter((p) => e.timeStamp - p.t < 90), { x: e.clientX, t: e.timeStamp }];
      if (from.camera + turned !== this.view.camera) this.turn(from.camera + turned);
    });
    const end = (e: PointerEvent) => {
      if (!from) return;
      from = null;
      const first = trail[0]!;
      const speed = (e.clientX - first.x) / Math.max(16, e.timeStamp - first.t);
      if (Math.abs(speed) > 0.35) this.coast(speed);
    };
    canvas.addEventListener('pointerup', end);
    canvas.addEventListener('pointercancel', () => (from = null));
    canvas.addEventListener('keydown', (e) => {
      const { camera, moment } = this.view;
      const keys: Record<string, () => void> = {
        ArrowLeft: () => (this.cancelSpin(), this.turn(camera - 1)),
        ArrowRight: () => (this.cancelSpin(), this.turn(camera + 1)),
        ArrowUp: () => this.seek(moment + 1),
        ArrowDown: () => this.seek(moment - 1),
        ' ': () => this.togglePlay(),
      };
      const act = keys[e.key];
      if (!act) return;
      e.preventDefault();
      act();
    });
  }

  /** Let go while moving and the view carries on a little. */
  private coast(speed: number): void {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const from = this.view.camera;
    const reach = Math.max(-14, Math.min(14, speed * 9));
    const began = performance.now();
    const step = (t: number) => {
      const x = Math.min(1, (t - began) / 700);
      this.turn(from + Math.round(reach * (1 - (1 - x) ** 3)));
      this.spin = x < 1 ? requestAnimationFrame(step) : 0;
    };
    this.spin = requestAnimationFrame(step);
  }
}
