import type { Ask, Table } from "./maps.worker";

interface Kinds { heights: Uint16Array; surface: Uint8Array; sky: Uint16Array | null; skyline: Uint16Array }
/** One of two workers. `left`: how many tables it is still to be asked for; after the last its copy of the heights may go. */
interface Hand { worker: Worker | null; left: number; open: Map<number, { done: (t: never) => void; fail: (e: Error) => void }> }
const hands: Hand[] = [{ worker: null, left: 3, open: new Map() }, { worker: null, left: 1, open: new Map() }];
let last = 0;

/** One of the tables of the whole map, unpacked by a worker (maps.worker.ts). The kinds of ground need no heights and have a worker of their own: both are waited for at the start. */
export function mapTable<K extends keyof Kinds>(what: K): Promise<null extends Kinds[K] ? Table<NonNullable<Kinds[K]>> | null : Table<Kinds[K]>> {
  const hand = hands[what === "surface" ? 1 : 0], { open } = hand;
  if (!hand.worker) {
    const w = (hand.worker = new Worker(new URL("./maps.worker.ts", import.meta.url), { type: "module" }));
    w.onmessage = (e: MessageEvent<{ id: number; got?: unknown; why?: string }>) => {
      const { id, got, why } = e.data, o = open.get(id);
      open.delete(id);
      if (why === undefined) o?.done(got as never); else o?.fail(new Error(why));
      if (!open.size && hand.left <= 0) { w.terminate(); hand.worker = null; }
    };
    w.onerror = (e) => { for (const o of open.values()) o.fail(new Error(e.message)); open.clear(); };
  }
  hand.left--;
  return new Promise((done, fail) => {
    open.set(++last, { done: done as (t: never) => void, fail });
    hand.worker!.postMessage({ id: last, what, base: location.href } satisfies Ask);
  });
}
