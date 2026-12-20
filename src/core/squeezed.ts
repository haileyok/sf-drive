/**
 * The largest files of the map come in a smaller form where tools/squeeze.py has made one (all copies to play in have them; while working there are only
 * the originals): every value is stored as its difference to what the neighbours suggest, and packs three times as well.
 */
async function bytes(url: string): Promise<Uint8Array | null> {
  const r = await fetch(url);
  return r.ok && !r.headers.get("content-type")?.includes("html") ? new Uint8Array(await r.arrayBuffer()) : null;
}

let heights: Promise<Uint16Array> | null = null;
/** data/height.bin, `nx` values per row; loaded once for all who ask. */
export function heightData(nx: number): Promise<Uint16Array> {
  return (heights ??= (async () => {
    const z = await bytes("data/height.z");
    if (!z) return new Uint16Array(await (await fetch("data/height.bin")).arrayBuffer());
    const n = z.length / 2, a = new Uint16Array(n);
    for (let i = 0; i < n; i++) {
      const q = z[i] | (z[i + n] << 8), e = (q >>> 1) ^ -(q & 1), left = i % nx !== 0, below = i >= nx;
      a[i] = e + (left ? a[i - 1] : 0) + (below ? a[i - nx] : 0) - (left && below ? a[i - nx - 1] : 0);
    }
    return a;
  })());
}

/** data/skyvis.bin: two bytes per cell, `w` cells per row. */
export async function skyData(w: number): Promise<Uint8Array | null> {
  const z = await bytes("data/skyvis.z");
  if (!z) return bytes("data/skyvis.bin");
  const n = z.length / 2, a = new Uint8Array(n * 2);
  for (let c = 0; c < 2; c++)
    for (let i = 0; i < n; i++) {
      const o = i * 2 + c, left = i % w !== 0, below = i >= w;
      a[o] = z[c * n + i] + (left ? a[o - 2] : 0) + (below ? a[o - w * 2] : 0) - (left && below ? a[o - w * 2 - 2] : 0);
    }
  return a;
}
