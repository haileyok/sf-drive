import { type FirstMaps, partsOf } from "./firstMaps";
import type { Ask, Table } from "./maps.worker";
import type { MeshData } from "./sfm";

/** The coarse ground of the whole map, and the same for the sun's maps (land.ts). */
export interface Land { land: MeshData; hills: MeshData }
interface Kinds { heights: Uint16Array; surface: Uint8Array; sky: Uint16Array | null; skyline: Uint16Array; land: Land }
/** One of two workers. `left`: how many tables it is still to be asked for; after the last its copy of the heights may go. */
interface Hand { worker: Worker | null; left: number; open: Map<number, { done: (t: never) => void; fail: (e: Error) => void }> }
const hands: Hand[] = [{ worker: null, left: 4, open: new Map() }, { worker: null, left: 1, open: new Map() }];
let last = 0;

/**
 * One of the tables of the whole map, unpacked by a worker (maps.worker.ts). The kinds of ground need no heights and have a worker of their own: both are waited for at the start.
 * `first`: the table as a visit begins with it; the table itself is still to be asked for.
 */
export function mapTable<K extends keyof Kinds>(what: K, first: FirstMaps | null = null): Promise<Kinds[K] extends Land ? Land : null extends Kinds[K] ? Table<NonNullable<Kinds[K]>> | null : Table<Kinds[K]>> {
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
  if (!first) hand.left--;
  return new Promise((done, fail) => {
    open.set(++last, { done: done as (t: never) => void, fail });
    hand.worker!.postMessage({ id: last, what, base: location.href, first: first && partsOf(first, ...(what === "surface" ? ["surface" as const] : ["height" as const, "sky" as const])) } satisfies Ask);
  });
}
