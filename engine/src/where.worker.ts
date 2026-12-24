/**
 * The tiles round where one is, fetched, opened and put together away from the page's thread (src/where.ts asks; where_tiles.ts does the work).
 * In: { base, want: [i, j][], index: string[] | null }: the tiles wanted now (all others are forgotten), and those that have a file at all (null: try each).
 * Out: { tiles: grids of tiles the page hasn't had (heights and kinds, their buffers handed over), drop: tiles it should forget, map: one collision map of the wanted
 * tiles that are there, the others shut or, with no file in the index, sea (where_tiles.ts merge()), have, shut }.
 */
import { openTile, merge, type Tile } from "./where_tiles";

interface Ask { seq: number; base: string; want: [number, number][]; index: string[] | null }
const key = (i: number, j: number) => `${i}_${j}`;
/** opened tiles (their maps; the grids went to the page), tiles whose file failed, tiles with no file (the bay, beyond the city), those on their way, those the page holds */
const got = new Map<string, Tile>(), none = new Set<string>(), sea = new Set<string>(), coming = new Set<string>(), sent = new Set<string>();
let ask: Ask | null = null, index: Set<string> | null = null, timer = 0;

async function fetchTile(base: string, k: string): Promise<ArrayBuffer | null> {
  for (const [url, packed] of [[`${base}/walk/${k}.bin.gz`, true], [`${base}/walk/${k}.bin`, false]] as const) {
    try {
      const r = await fetch(url); if (!r.ok || (r.headers.get("content-type") ?? "").includes("html")) continue;
      return packed ? await new Response(r.body!.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer() : await r.arrayBuffer();
    } catch { /* the next form */ }
  }
  return null;
}

/** What the page should know now, soon after each change (several tiles that come together make one answer). */
function tell(): void {
  if (timer) return;
  timer = setTimeout(() => {
    timer = 0; const a = ask; if (!a) return;
    const want = new Set(a.want.map(([i, j]) => key(i, j))), have: [number, number][] = [], shut: [number, number][] = [], bay: [number, number][] = [], tiles: Tile[] = [], fresh: Omit<Tile, "map">[] = [], drop: string[] = [];
    for (const k of sent) if (!want.has(k)) { sent.delete(k); drop.push(k); }
    for (const [i, j] of a.want) {
      const k = key(i, j), t = got.get(k);
      if (t) { have.push([i, j]); tiles.push(t); if (!sent.has(k) && t.h.length) { fresh.push({ i, j, x0: t.x0, z0: t.z0, step: t.step, n: t.n, base: t.base, scale: t.scale, h: t.h, k: t.k, low: t.low }); sent.add(k); } }
      else if (sea.has(k)) bay.push([i, j]);
      else shut.push([i, j]);
    }
    let i0 = Infinity, i1 = -Infinity, j0 = Infinity, j1 = -Infinity;
    for (const [i, j] of a.want) { i0 = Math.min(i0, i); i1 = Math.max(i1, i); j0 = Math.min(j0, j); j1 = Math.max(j1, j); }
    const map = merge(tiles, shut, [i0, i1, j0, j1], bay);
    const moving: Transferable[] = [map.circles.buffer, map.boxes.buffer, map.polys.buffer, map.corners.buffer, map.start.buffer, map.list.buffer];
    for (const f of fresh) { moving.push(f.h.buffer, f.k.buffer); if (f.low) moving.push(f.low.h.buffer); }
    (postMessage as (m: unknown, t: Transferable[]) => void)({ seq: a.seq, tiles: fresh, drop, map, have, shut, waiting: [...coming].filter((k) => want.has(k)) }, moving);
    // the grids are the page's now: what is kept here is the map
    for (const f of fresh) { const t = got.get(key(f.i, f.j)); if (t) { t.h = new Uint16Array(0); t.k = new Uint8Array(0); t.low = undefined; } }
  }, 30) as unknown as number;
}

onmessage = (e: MessageEvent<Ask>) => {
  ask = e.data; if (e.data.index) index = new Set(e.data.index);
  const want = new Set(ask.want.map(([i, j]) => key(i, j)));
  // forget what is far; a tile the page gave up must come again whole
  for (const k of got.keys()) if (!want.has(k)) got.delete(k);
  for (const [i, j] of ask.want) {
    const k = key(i, j);
    if (got.has(k) || none.has(k) || sea.has(k) || coming.has(k)) continue;
    if (index && !index.has(k)) { sea.add(k); continue; }
    coming.add(k);
    const base = ask.base;
    void fetchTile(base, k).then((b) => {
      coming.delete(k);
      if (!b) { none.add(k); tell(); return; }
      try { const t = openTile(b); if (ask?.want.some(([a, c]) => key(a, c) === k)) got.set(k, t); } catch (x) { console.warn(`walk tile ${k}: ${x}`); none.add(k); }
      tell();
    });
  }
  tell();
};
