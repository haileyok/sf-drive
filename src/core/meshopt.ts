import { MeshoptDecoder } from "meshoptimizer/decoder";
import type { Unpack } from "./meshopt.worker";

export type Meshopt = Pick<typeof MeshoptDecoder, "decodeGltfBuffer">;
let plain: Promise<Meshopt> | null = null;

/** Unpacks meshopt. Where a browser has no WebAssembly (Chrome leaves it out when its just-in-time compiler is switched off, by a setting or a company's policy) the same in plain JavaScript. */
export async function meshopt(): Promise<Meshopt> {
  if (MeshoptDecoder.supported) { await MeshoptDecoder.ready; return MeshoptDecoder; }
  return (plain ??= import("../vendor/meshoptPlain.js").then((m) => ({ ...m.MeshoptDecoder, useWorkers: () => {} }))); // Babylon calls that one too
}

/**
 * The decoder Babylon's loader looks for, at work in a worker: where the browser compiles nothing, the landmarks alone kept the page busy for two seconds.
 * The worker goes when nothing has been asked of it for a while.
 */
export function meshoptAside(): { ready: Promise<void>; supported: true; useWorkers(): void; decodeGltfBufferAsync(count: number, size: number, source: Uint8Array, mode: string, filter?: string): Promise<Uint8Array> } {
  const open = new Map<number, { done: (b: Uint8Array) => void; fail: (e: Error) => void }>();
  let worker: Worker | null = null, last = 0, rest = 0;
  return {
    ready: Promise.resolve(), supported: true, useWorkers: () => {},
    decodeGltfBufferAsync: (count, size, source, mode, filter) => new Promise((done, fail) => {
      if (!worker) {
        worker = new Worker(new URL("./meshopt.worker.ts", import.meta.url), { type: "module" });
        worker.onmessage = (e: MessageEvent<{ id: number; out?: Uint8Array; why?: string }>) => {
          const { id, out, why } = e.data, o = open.get(id);
          open.delete(id);
          if (out) o?.done(out); else o?.fail(new Error(why));
          clearTimeout(rest);
          if (!open.size) rest = window.setTimeout(() => { if (!open.size) { worker?.terminate(); worker = null; } }, 5000);
        };
        worker.onerror = (e) => { for (const o of open.values()) o.fail(new Error(e.message ?? "the unpacker didn't start")); open.clear(); worker?.terminate(); worker = null; };
      }
      open.set(++last, { done, fail });
      const own = source.slice();                                          // the loader's own view lies in the whole file
      worker.postMessage({ id: last, count, size, source: own, mode, filter } satisfies Unpack, [own.buffer]);
    }),
  };
}
