import type { Ask, Table } from "./maps.worker";

interface Kinds { heights: Uint16Array; surface: Uint8Array; sky: Uint16Array | null; skyline: Uint16Array }
let worker: Worker | null = null, last = 0;
const open = new Map<number, { done: (t: never) => void; fail: (e: Error) => void }>();

/** One of the tables of the whole map, unpacked by a worker (maps.worker.ts). */
export function mapTable<K extends keyof Kinds>(what: K): Promise<null extends Kinds[K] ? Table<NonNullable<Kinds[K]>> | null : Table<Kinds[K]>> {
  if (!worker) {
    worker = new Worker(new URL("./maps.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (e: MessageEvent<{ id: number; got?: unknown; why?: string }>) => {
      const { id, got, why } = e.data, o = open.get(id);
      open.delete(id);
      if (why === undefined) o?.done(got as never); else o?.fail(new Error(why));
      if (!open.size && last >= 4) { worker?.terminate(); worker = null; }                    // all four are there: its copy of the heights may go
    };
    worker.onerror = (e) => { for (const o of open.values()) o.fail(new Error(e.message)); open.clear(); };
  }
  return new Promise((done, fail) => {
    open.set(++last, { done: done as (t: never) => void, fail });
    worker!.postMessage({ id: last, what, base: location.href } satisfies Ask);
  });
}
