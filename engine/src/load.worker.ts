/** Fetches packs of units and opens them (gzip), away from the page's own thread. */
import { tops } from "./tree";
export interface Ask { url: string; parts: { unit: number; at: number; bytes: number; /** corners, triangles, nodes */ n: [number, number, number]; whole: number }[]; keep: boolean }
export type Got = { unit: number; data: ArrayBuffer; tops: Float32Array<ArrayBuffer> } | { bytes: number } | { failed: string; units: number[] };
const kept = new Map<string, Promise<ArrayBuffer>>(), say = (g: Got, t: Transferable[] = []) => (postMessage as (m: unknown, t: Transferable[]) => void)(g, t);
async function get(url: string): Promise<ArrayBuffer> {
  for (let k = 0; ; k++) try { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); const read = r.body!.getReader(), got: Uint8Array[] = []; let n = 0; for (;;) { const { done, value } = await read.read(); if (done) break; got.push(value); n += value.length; say({ bytes: value.length }); } const b = new Uint8Array(n); let o = 0; for (const g of got) { b.set(g, o); o += g.length; } return b.buffer; } catch (e) { if (k > 3) throw e; await new Promise((r) => setTimeout(r, 400 * 2 ** k)); }
}
onmessage = async (e: MessageEvent<Ask>) => {
  const { url, parts, keep } = e.data;
  try {
    let p = kept.get(url); if (!p) { p = get(url); if (keep) { kept.set(url, p); p.catch(() => kept.delete(url)); if (kept.size > 48) kept.delete(kept.keys().next().value!); } } const pack = await p;
    for (const q of parts) {
      const out = new Uint8Array(q.whole), read = new Blob([new Uint8Array(pack, q.at, q.bytes)]).stream().pipeThrough(new DecompressionStream("gzip")).getReader(); let n = 0; for (;;) { const { done, value } = await read.read(); if (done) break; out.set(value, n); n += value.length; }
      if (n !== q.whole) throw new Error(`${url}: ${n} of ${q.whole} bytes`); const up = tops(out, ...q.n); say({ unit: q.unit, data: out.buffer, tops: up }, [out.buffer, up.buffer]);
    }
  } catch (x) { say({ failed: String(x), units: parts.map((q) => q.unit) }); }
};
