/** The tables under "Training", built from the files the benchmark wrote. */
import summary from '../../bench/results/summary.json';
import { formatBytes, formatCount } from './cost';

export interface Row {
  label: string;
  detail: string;
  bytes: number;
  decodedPerView: number;
  samplesPerSecond: number;
  ours: boolean;
  /** The README lists every row, the page only the ones that change the story. */
  page: boolean;
}

export interface RigResult {
  title: string;
  detail: string;
  rows: Row[];
}

export const rate = (n: number): string => (n >= 10 ? formatCount(n) : n.toFixed(1));
export const ratio = (n: number): string => (n >= 99.5 ? formatCount(n) : n.toFixed(1));

function cell(tag: 'td' | 'th', text = '', className = ''): HTMLTableCellElement {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  // On a phone the rows are laid out as blocks, and without a role they'd stop being a table to a screen reader.
  node.setAttribute('role', tag === 'td' ? 'cell' : 'columnheader');
  return node;
}

function table(rig: RigResult): HTMLElement {
  const wrap = document.createElement('div');
  wrap.className = 'bench';
  const t = document.createElement('table');
  t.setAttribute('role', 'table');
  const caption = t.createCaption();
  caption.append(
    Object.assign(document.createElement('strong'), { textContent: rig.title }),
    Object.assign(document.createElement('span'), { textContent: rig.detail }),
  );
  const head = t.createTHead().insertRow();
  head.setAttribute('role', 'row');
  head.append(cell('th', 'What is on disk'), cell('th', 'Size'), cell('th', 'Decoded per frame used'), cell('th', 'Samples per second', 'speed'));
  const rows = rig.rows.filter((r) => r.page);
  const top = Math.max(...rows.map((r) => r.samplesPerSecond));
  const body = t.createTBody();
  for (const r of rows) {
    const row = body.insertRow();
    row.setAttribute('role', 'row');
    if (r.ours) row.className = 'ours';
    const name = cell('th', r.label);
    name.scope = 'row';
    name.setAttribute('role', 'rowheader');
    name.append(Object.assign(document.createElement('small'), { textContent: r.detail }));
    const speed = cell('td', '', 'speed');
    const meter = document.createElement('div');
    meter.className = 'meter';
    const track = document.createElement('span');
    const bar = document.createElement('i');
    bar.style.width = `${(100 * r.samplesPerSecond) / top}%`;
    track.append(bar);
    meter.append(track, Object.assign(document.createElement('b'), { textContent: rate(r.samplesPerSecond) }));
    speed.append(meter);
    row.append(name, cell('td', formatBytes(r.bytes), 'size'), cell('td', ratio(r.decodedPerView), 'decoded'), speed);
  }
  wrap.append(t);
  return wrap;
}

export function showBenchmarks(target: HTMLElement): void {
  target.replaceChildren(...(summary.rigs as RigResult[]).map(table));
}
