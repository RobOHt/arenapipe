/** The drop zone and the report for the visitor's own files. */
import { checkFile, type Checked } from './check';
import { formatBytes, formatCount } from './cost';

const VIEWS = 8;

function el<K extends keyof HTMLElementTagNameMap>(name: K, text = '', className = ''): HTMLElementTagNameMap[K] {
  const node = document.createElement(name);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

const oneDecimal = (n: number) => (n >= 100 ? formatCount(n) : n.toFixed(1).replace(/\.0$/, ''));

/** What stands out across the files, in the order it matters. */
export function findings(files: Checked[]): string[] {
  const out: string[] = [];
  const distinct = <T,>(f: (c: Checked) => T) => new Set(files.map(f)).size;
  if (files.length > 1) {
    if (distinct((f) => f.cost.frames) > 1) out.push("The files don't all have the same number of frames, so a moment can't be found by frame number alone.");
    if (distinct((f) => Math.round(f.fps * 100)) > 1) out.push("The files don't all run at the same frame rate.");
    if (distinct((f) => f.cost.spacing.median) > 1) out.push("Keyframes aren't spaced the same in every file.");
  }
  if (files.every((f) => f.cost.decodedPerRead < 1.01)) out.push('Every frame is a keyframe, so random reads are already as cheap as they get. The price is file size.');
  else if (files.some((f) => f.cost.keyframes === 1 && f.cost.frames > 1)) out.push('At least one file has a single keyframe at the start, so every read decodes from the beginning.');
  return out;
}

export function headline(files: Checked[]): string {
  const mean = (f: (c: Checked) => number) => files.reduce((a, c) => a + f(c), 0) / files.length;
  const decoded = mean((c) => c.cost.decodedPerRead);
  if (decoded < 1.01) return 'One random frame takes one decoded frame.';
  const bytes = mean((c) => c.cost.bytesPerRead);
  return `One random frame takes ${oneDecimal(decoded)} decoded frames and ${formatBytes(bytes)} of video on average. A sample of ${VIEWS} views takes about ${formatCount(decoded * VIEWS)}.`;
}

function report(files: Checked[], failed: { name: string; why: string }[]): Node[] {
  const out: Node[] = [];
  if (files.length) {
    out.push(el('p', headline(files), 'headline'));
    for (const line of findings(files)) out.push(el('p', line));
    const table = el('table');
    const head = el('tr');
    for (const name of ['File', 'Video', 'Frames', 'Keyframe every', 'Decoded per read', 'Worst read', 'Size']) head.append(el('th', name));
    table.append(el('thead'), el('tbody'));
    table.tHead!.append(head);
    for (const f of files) {
      const { cost } = f;
      const row = el('tr');
      const name = el('th', f.name);
      name.scope = 'row';
      name.title = f.name;
      const spacing = cost.keyframes === 1 ? 'only one' : cost.spacing.min === cost.spacing.max
        ? formatCount(cost.spacing.median) : `${formatCount(cost.spacing.min)} to ${formatCount(cost.spacing.max)}`;
      row.append(name, ...[
        `${f.width} × ${f.height} ${f.codec.split('.')[0]}, ${oneDecimal(f.fps)} fps`, formatCount(cost.frames), spacing,
        oneDecimal(cost.decodedPerRead), formatCount(cost.worstRead), formatBytes(cost.bytes),
      ].map((text) => el('td', text)));
      table.tBodies[0]!.append(row);
    }
    const scroll = el('div', '', 'scroll');
    scroll.append(table);
    out.push(scroll);
  }
  for (const { name, why } of failed) out.push(el('p', `${name}. ${why}`, 'bad'));
  return out;
}

export function wireChecker(drop: HTMLElement, input: HTMLInputElement, note: HTMLElement, out: HTMLElement): void {
  const usual = note.textContent;
  const check = async (list: File[]) => {
    if (!list.length) return;
    out.replaceChildren();
    const files: Checked[] = [];
    const failed: { name: string; why: string }[] = [];
    for (const [i, file] of list.entries()) {
      note.textContent = `Reading ${i + 1} of ${list.length}`;
      try {
        files.push(await checkFile(file));
      } catch (e) {
        failed.push({ name: file.name, why: e instanceof Error ? e.message : String(e) });
      }
    }
    note.textContent = usual;
    out.replaceChildren(...report(files, failed));
  };
  input.addEventListener('change', async () => {
    await check([...(input.files ?? [])]);
    input.value = '';
  });
  for (const over of ['dragenter', 'dragover'] as const) {
    drop.addEventListener(over, (e) => (e.preventDefault(), drop.classList.add('over')));
  }
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (e) => {
    e.preventDefault();
    drop.classList.remove('over');
    void check([...(e.dataTransfer?.files ?? [])]);
  });
}
