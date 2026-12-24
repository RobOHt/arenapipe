/** The grid under the picture. One row per camera, one column per moment, lit as frames leave the decoder. */

export const IDLE = 0;
export const PASSED = 1;
export const USED = 2;

export class DecodeMap {
  private readonly cells: Uint8Array;
  private readonly ctx: CanvasRenderingContext2D;
  private cursor = { camera: 0, moment: 0 };
  private queued = false;
  private colours = { idle: '', key: '', passed: '', used: '', cursor: '' };

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly cameras: number,
    private readonly moments: number,
    private readonly window: number,
    onPick: (camera: number, moment: number, done: boolean) => void,
  ) {
    this.cells = new Uint8Array(cameras * moments);
    this.ctx = canvas.getContext('2d')!;
    const css = getComputedStyle(canvas);
    for (const name of Object.keys(this.colours) as (keyof typeof this.colours)[]) {
      this.colours[name] = css.getPropertyValue(`--cell-${name}`).trim();
    }
    new ResizeObserver(() => this.redraw()).observe(canvas);

    let held = false;
    const pick = (e: PointerEvent, done: boolean) => {
      const box = canvas.getBoundingClientRect();
      const m = Math.floor(((e.clientX - box.left) / box.width) * moments);
      const c = Math.floor(((e.clientY - box.top) / box.height) * cameras);
      onPick(Math.min(cameras - 1, Math.max(0, c)), Math.min(moments - 1, Math.max(0, m)), done);
    };
    canvas.addEventListener('pointerdown', (e) => {
      held = true;
      canvas.setPointerCapture(e.pointerId);
      pick(e, false);
    });
    canvas.addEventListener('pointermove', (e) => held && pick(e, false));
    canvas.addEventListener('pointerup', (e) => {
      if (held) pick(e, true);
      held = false;
    });
    canvas.addEventListener('pointercancel', () => (held = false));
  }

  clear(): void {
    this.cells.fill(IDLE);
    this.redraw();
  }

  mark(camera: number, moment: number, state: number): void {
    const at = camera * this.moments + moment;
    if (this.cells[at]! < state) {
      this.cells[at] = state;
      this.redraw();
    }
  }

  count(state: number): number {
    return this.cells.reduce((n, c) => n + (c === state ? 1 : 0), 0);
  }

  point(camera: number, moment: number): void {
    this.cursor = { camera, moment };
    this.redraw();
  }

  private redraw(): void {
    if (this.queued) return;
    this.queued = true;
    requestAnimationFrame(() => {
      this.queued = false;
      this.paint();
    });
  }

  private paint(): void {
    const { canvas, ctx, cameras, moments, window: every, colours } = this;
    const scale = devicePixelRatio || 1;
    const w = Math.round(canvas.clientWidth * scale);
    const h = Math.round(canvas.clientHeight * scale);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) [canvas.width, canvas.height] = [w, h];
    ctx.clearRect(0, 0, w, h);
    const x = (m: number) => Math.round((m * w) / moments);
    const y = (c: number) => Math.round((c * h) / cameras);
    const gap = Math.max(1, Math.round(scale * 0.75));
    for (let c = 0; c < cameras; c++) {
      for (let m = 0; m < moments; m++) {
        const state = this.cells[c * moments + m]!;
        ctx.fillStyle = state === USED ? colours.used : state === PASSED ? colours.passed : m % every === 0 ? colours.key : colours.idle;
        ctx.fillRect(x(m), y(c), x(m + 1) - x(m) - gap, y(c + 1) - y(c) - gap);
      }
    }
    const { camera, moment } = this.cursor;
    ctx.strokeStyle = colours.cursor;
    ctx.lineWidth = Math.max(1, scale);
    ctx.strokeRect(x(moment) - gap, 0.5 * scale, x(moment + 1) - x(moment) + gap, h - scale);
    ctx.strokeRect(0.5 * scale, y(camera) - gap, w - scale, y(camera + 1) - y(camera) + gap);
  }
}
