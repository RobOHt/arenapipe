/** The court from above with the 36 cameras where they really stood. Works as a dial. */

const NS = 'http://www.w3.org/2000/svg';

function add(parent: SVGElement, name: string, attrs: Record<string, string | number>): SVGElement {
  const el = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  parent.append(el);
  return el;
}

export class Ring {
  private readonly dots: SVGElement[];
  private readonly sight: SVGElement;
  private camera = 0;

  constructor(
    private readonly svg: SVGSVGElement,
    private readonly rig: [number, number, number][],
    private readonly target: [number, number],
    onTurn: (camera: number) => void,
  ) {
    svg.setAttribute('viewBox', '-60 -48 120 96');
    const court = add(svg, 'g', { class: 'court' });
    add(court, 'rect', { x: -14, y: -7.5, width: 28, height: 15 });
    add(court, 'line', { x1: 0, y1: -7.5, x2: 0, y2: 7.5 });
    add(court, 'circle', { cx: 0, cy: 0, r: 1.8 });
    for (const side of [-1, 1]) add(court, 'rect', { x: side < 0 ? -14 : 8.2, y: -2.45, width: 5.8, height: 4.9, class: 'lane' });
    this.sight = add(svg, 'polygon', { class: 'sight' });
    this.dots = rig.map(([x, y]) => add(svg, 'circle', { cx: x, cy: -y, r: 1.5, class: 'camera' }));

    const at = (e: PointerEvent) => {
      const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM()!.inverse());
      const angle = Math.atan2(-p.y, p.x);
      let best = 0;
      let gap = Infinity;
      rig.forEach(([x, y], c) => {
        const d = Math.abs(Math.atan2(Math.sin(angle - Math.atan2(y, x)), Math.cos(angle - Math.atan2(y, x))));
        if (d < gap) [gap, best] = [d, c];
      });
      if (best !== this.camera) onTurn(best);
    };
    let held = false;
    svg.addEventListener('pointerdown', (e) => {
      held = true;
      svg.setPointerCapture(e.pointerId);
      at(e);
    });
    svg.addEventListener('pointermove', (e) => held && at(e));
    for (const stop of ['pointerup', 'pointercancel'] as const) svg.addEventListener(stop, () => (held = false));
    svg.addEventListener('keydown', (e) => {
      const step = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key];
      if (!step) return;
      e.preventDefault();
      onTurn((this.camera + step + rig.length) % rig.length);
    });
  }

  point(camera: number): void {
    this.dots[this.camera]!.classList.remove('on');
    this.dots[camera]!.classList.add('on');
    this.camera = camera;
    const [x, y] = this.rig[camera]!;
    const [tx, ty] = this.target;
    const length = Math.hypot(tx - x, ty - y);
    const [nx, ny] = [(-(ty - y) / length) * 6.5, ((tx - x) / length) * 6.5];
    this.sight.setAttribute('points', `${x},${-y} ${tx + nx},${-(ty + ny)} ${tx - nx},${-(ty - ny)}`);
    this.svg.setAttribute('aria-valuenow', String(camera + 1));
    this.svg.setAttribute('aria-valuetext', `Camera ${camera + 1} of ${this.rig.length}`);
  }
}
