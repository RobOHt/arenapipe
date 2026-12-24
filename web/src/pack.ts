/** The page's own container: a count, the size of every packet, then the packets. See tools/make_play.py. */

export interface Packet {
  data: Uint8Array;
  key: boolean;
}

export function headerBytes(count: number): number {
  return 2 + 4 * count;
}

/** Sizes of all packets, readable as soon as the header has arrived. */
export function packetSizes(bytes: Uint8Array): number[] {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < 2) throw new Error('The file is empty.');
  const count = view.getUint16(0, true);
  if (count === 0 || bytes.byteLength < headerBytes(count)) throw new Error('The file is cut short.');
  return Array.from({ length: count }, (_, i) => view.getUint32(2 + 4 * i, true));
}

/** The first `upto` packets. Only the first one is a keyframe. */
export function unpack(bytes: Uint8Array, upto = Infinity): Packet[] {
  const sizes = packetSizes(bytes).slice(0, upto);
  let at = headerBytes(new DataView(bytes.buffer, bytes.byteOffset).getUint16(0, true));
  return sizes.map((size, i) => {
    if (at + size > bytes.byteLength) throw new Error('The file is cut short.');
    const data = bytes.subarray(at, at + size);
    at += size;
    return { data, key: i === 0 };
  });
}
