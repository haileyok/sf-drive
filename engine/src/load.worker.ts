/** Fetches packs of units and opens them (gzip), away from the page's own thread. */
export interface Ask { url: string; parts: { unit: number; at: number; bytes: number; /** corners, triangles, nodes */ n: [number, number, number] }[]; keep: boolean; /** bytes of the whole pack */ size: number }
export type Got = { unit: number; data: ArrayBuffer } | { bytes: number } | { /** one more on its way over the line, or one less */ line: number } | { failed: string; units: number[] };
const kept = new Map<string, Promise<{ b: ArrayBuffer; at: number }>>(), say = (g: Got, t: Transferable[] = []) => (postMessage as (m: unknown, t: Transferable[]) => void)(g, t);
/** `from`, `to`: only these bytes of it (what comes back says from where on it is). */
async function get(url: string, from = 0, to = 0): Promise<{ b: ArrayBuffer; at: number }> {
  for (let k = 0; ; k++) try { say({ line: 1 }); try { const r = await fetch(url, to ? { headers: { range: `bytes=${from}-${to - 1}` } } : undefined); if (!r.ok) throw new Error(`${url}: ${r.status}`); const read = r.body!.getReader(), got: Uint8Array[] = []; let n = 0; for (;;) { const { done, value } = await read.read(); if (done) break; got.push(value); n += value.length; say({ bytes: value.length }); } const b = new Uint8Array(n); let o = 0; for (const g of got) { b.set(g, o); o += g.length; } return { b: b.buffer, at: r.status === 206 ? from : 0 }; } finally { say({ line: -1 }); } } catch (e) { if (k > 3) throw e; await new Promise((r) => setTimeout(r, 400 * 2 ** k)); }
}
onmessage = async (e: MessageEvent<Ask>) => {
  const { url, parts, keep, size } = e.data; const wanted = parts.reduce((a, q) => a + q.bytes, 0);
  // of a pack that holds much else only the parts, those side by side in one go
  if (size && !kept.has(url) && wanted < size * 0.7) {
    const runs: Ask["parts"][] = []; for (const q of [...parts].sort((a, b) => a.at - b.at)) { const r = runs.at(-1), l = r?.at(-1); if (r && l && q.at - (l.at + l.bytes) < 12000) r.push(q); else runs.push([q]); }
    await Promise.all(runs.map((r) => open_(url, r, get(url, r[0].at, r.at(-1)!.at + r.at(-1)!.bytes)))); return;
  }
  let p = kept.get(url); if (!p) { p = get(url); if (keep) { kept.set(url, p); p.catch(() => kept.delete(url)); if (kept.size > 48) kept.delete(kept.keys().next().value!); } } await open_(url, parts, p);
};
async function open_(url: string, parts: Ask["parts"], p: Promise<{ b: ArrayBuffer; at: number }>) {
  try {
    const pack = await p;
    for (const q of parts) {
      const small = new Uint8Array(pack.b, q.at - pack.at, q.bytes), out = new Uint8Array(new DataView(pack.b, small.byteOffset + q.bytes - 4, 4).getUint32(0, true)), read = new Blob([small]).stream().pipeThrough(new DecompressionStream("gzip")).getReader(); let n = 0; for (;;) { const { done, value } = await read.read(); if (done) break; out.set(value, n); n += value.length; }
      if (n !== out.length) throw new Error(`${url}: ${n} of ${out.length} bytes`); say({ unit: q.unit, data: out.buffer }, [out.buffer]);
    }
  } catch (x) { say({ failed: String(x), units: parts.map((q) => q.unit) }); }
}
