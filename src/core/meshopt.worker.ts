import { meshopt } from "./meshopt";

/** Unpacks one buffer after the other for Babylon's own loader (`meshoptAside`). */
export type Unpack = { id: number; count: number; size: number; source: Uint8Array; mode: string; filter?: string };
onmessage = async (e: MessageEvent<Unpack>) => {
  const { id, count, size, source, mode, filter } = e.data;
  try {
    const out = new Uint8Array(count * size);
    (await meshopt()).decodeGltfBuffer(out, count, size, source, mode as never, filter as never);
    postMessage({ id, out }, { transfer: [out.buffer] });
  } catch (x) { postMessage({ id, why: String(x) }); }
};
