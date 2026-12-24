/** A thin layer over the browser's own video decoder. */
import type { Packet } from './pack';

export interface Stream {
  codec: string;
  setup: Uint8Array;
  width: number;
  height: number;
}

export const FRAME_US = 40_000;

export function canDecode(): boolean {
  return typeof VideoDecoder !== 'undefined' && typeof EncodedVideoChunk !== 'undefined';
}

export async function supports(stream: Stream): Promise<boolean> {
  if (!canDecode()) return false;
  try {
    return (await VideoDecoder.isConfigSupported(config(stream))).supported === true;
  } catch {
    return false;
  }
}

function config(stream: Stream): VideoDecoderConfig {
  return {
    codec: stream.codec,
    description: stream.setup,
    codedWidth: stream.width,
    codedHeight: stream.height,
    optimizeForLatency: true,
  };
}

/**
 * Send packets through one decoder and hand over every picture that comes out, in order.
 * The callback owns the picture and has to close it.
 */
export async function decode(
  stream: Stream,
  packets: Packet[],
  onPicture: (index: number, picture: VideoFrame) => void,
  signal?: AbortSignal,
): Promise<void> {
  signal?.throwIfAborted();
  let failure: unknown;
  let next = 0;
  const decoder = new VideoDecoder({
    output: (picture) => {
      if (signal?.aborted || failure) {
        picture.close();
        return;
      }
      onPicture(next, picture);
      next += 1;
    },
    error: (e) => {
      failure ??= e;
    },
  });
  const stop = () => {
    if (decoder.state !== 'closed') decoder.close();
  };
  signal?.addEventListener('abort', stop, { once: true });
  try {
    decoder.configure(config(stream));
    for (let i = 0; i < packets.length; i++) {
      while (decoder.decodeQueueSize > 24 && !failure && !signal?.aborted) {
        await new Promise<void>((go) => {
          const timer = setTimeout(go, 20);
          decoder.addEventListener('dequeue', () => (clearTimeout(timer), go()), { once: true });
        });
      }
      signal?.throwIfAborted();
      if (failure) throw failure;
      const { data, key } = packets[i]!;
      decoder.decode(new EncodedVideoChunk({ type: key ? 'key' : 'delta', timestamp: i * FRAME_US, data }));
    }
    await decoder.flush();
    if (failure) throw failure;
    if (next !== packets.length) throw new Error(`The decoder returned ${next} of ${packets.length} pictures.`);
  } catch (e) {
    signal?.throwIfAborted();
    throw failure ?? e;
  } finally {
    signal?.removeEventListener('abort', stop);
    stop();
  }
}
