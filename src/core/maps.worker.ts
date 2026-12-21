import type { HeightMeta } from "./heights";
import { X0, X1, Z0, Z1 } from "./extent";
import type { FirstMaps } from "./firstMaps";
import { coarseLand } from "./land";
import { pack } from "./sfm";

/*
 * Unpacks the pictures and tables of the whole map: heights, kinds of ground, what the sky and the windows see. Millions of cells each, one after the other,
 * and on a core of its own, so that the page's own thread has time for everything else (and most of all where the browser doesn't compile what it runs).
 *
 * The largest of them come in a smaller form where tools/squeeze.py has made one (all copies to play in have them; while working there are only
 * the originals): every value is stored as its difference to what the neighbours suggest, and packs three times as well.
 */
export type Ask = { id: number; what: "heights" | "surface" | "sky" | "skyline" | "land"; base: string; /** begin with these */ first: FirstMaps | null };
export interface Table<T> { data: T; w: number; h: number }

let base = "";
const get = (path: string): Promise<Response> => fetch(new URL(path, base));
async function bytes(path: string): Promise<Uint8Array | null> {
  const r = await get(path);
  return r.ok && !r.headers.get("content-type")?.includes("html") ? new Uint8Array(await r.arrayBuffer()) : null;
}
/** A picture's pixels, four bytes each as one number: red is the lowest byte. The smaller copy without loss (tools/squeeze.py) where there is one. */
async function pixels(path: string): Promise<Table<Uint32Array>> {
  const small = await get(path.replace(".png", ".webp")).catch(() => null), r = small?.ok && small.headers.get("content-type")?.includes("webp") ? small : await get(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" }), { width: w, height: h } = bmp;
  const c = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true })!;
  c.drawImage(bmp, 0, 0);
  bmp.close();
  return { data: new Uint32Array(c.getImageData(0, 0, w, h).data.buffer), w, h };
}
const picture = (b: Uint8Array<ArrayBuffer>) => createImageBitmap(new Blob([b], { type: "image/webp" }), { colorSpaceConversion: "none", premultiplyAlpha: "none" });

/** Numbers as half floats: what each sign and exponent becomes, and how far the rest moves. */
const START = new Uint16Array(512), SHIFT = new Uint8Array(512).fill(24);
for (let i = 0; i < 256; i++) {
  const e = i - 127;
  let b = 0x7c00, s = 24;
  if (e < -24) b = 0; else if (e < -14) { b = 0x400 >> (-e - 14); s = -e - 1; } else if (e <= 15) { b = (e + 15) << 10; s = 13; }
  START[i] = b; START[i | 256] = b | 0x8000; SHIFT[i] = SHIFT[i | 256] = s;
}
/** Writes a row of numbers into every fourth place of `out`. */
function halves(bits: Uint32Array, n: number, out: Uint16Array, o: number): void {
  for (let i = 0; i < n; i++, o += 4) { const b = bits[i], e = b >>> 23; out[o] = START[e] + ((b & 0x7fffff) >> SHIFT[e]); }
}

/** Heights whose differences to what the neighbours suggest are stored, `nx` in a row (tools/squeeze.py). */
function unpack(z: Uint8Array, nx: number): Uint16Array {
  const n = z.length / 2, a = new Uint16Array(n), above = new Uint16Array(nx);
  for (let i = 0; i < n; ) {
    let left = 0, corner = 0;
    for (let k = 0; k < nx; k++, i++) {
      const q = z[i] | (z[i + n] << 8), up = above[k];
      a[i] = left = above[k] = ((q >>> 1) ^ -(q & 1)) + left + up - corner;
      left = a[i];
      corner = up;
    }
  }
  return a;
}
interface Ground { meta: HeightMeta; data: Uint16Array }
/** data/height.bin, `nx` values per row. */
async function whole(): Promise<Ground> {
  const meta = (await (await get("data/height.json")).json()) as HeightMeta, z = await bytes("data/height.z");
  return { meta, data: z ? unpack(z, meta.nx) : new Uint16Array(await (await get("data/height.bin")).arrayBuffer()) };
}
/** The same as a visit begins with it: every fourth value and straight lines between them, in the box all of them. */
async function begun({ box: [west, south, east], parts }: FirstMaps): Promise<Ground> {
  const meta = (await (await get("data/height.json")).json()) as HeightMeta, { nx, nz, x0, z0, step } = meta, w = ((nx - 1) >> 2) + 1, low = unpack(parts["height.low"], w), a = new Uint16Array(nx * nz), row = new Int32Array(w);
  for (let k = 0; k < nz; k++) {
    const j = Math.min(k >> 2, w - 2) * w, v = k - (j / w) * 4, o = k * nx;
    for (let i = 0; i < w; i++) row[i] = low[j + i] * (4 - v) + low[j + w + i] * v;
    for (let i = 0, p = o; i < w - 1; i++, p += 4) { const l = row[i] * 4 + 8, d = row[i + 1] - row[i]; a[p] = l >> 4; a[p + 1] = (l + d) >> 4; a[p + 2] = (l + 2 * d) >> 4; a[p + 3] = (l + 3 * d) >> 4; }
    a[o + nx - 1] = (row[w - 1] + 2) >> 2;
  }
  const n = (east - west) / step + 1, exact = unpack(parts["height.box"], n), at = ((south - z0) / step) * nx + (west - x0) / step;
  for (let k = 0; k * n < exact.length; k++) a.set(exact.subarray(k * n, (k + 1) * n), at + k * nx);
  return { meta, data: a };
}
let ground: Promise<Ground> | null = null, early = false;
/** The heights that are there, even if they are those of the beginning. */
const heights = () => (ground ??= whole());
const exact = () => { if (early) { early = false; ground = whole(); } return heights(); };

/** Heights at the middles of `w` cells of 2 m, for row `k` counted from the south edge of the map. */
function rows(w: number, { meta: { nx, nz, x0, z0, step, base: low, scale }, data: d }: Ground): (k: number, out: Float32Array) => void {
  return (k, out) => {
    const fz = Math.min(nz - 1.001, Math.max(0, (Z0 + (k + 0.5) * 2 - z0) / step)), j = Math.floor(fz), v = fz - j, A = d.subarray(j * nx, (j + 1) * nx), B = d.subarray((j + 1) * nx, (j + 2) * nx);
    const p = scale * (1 - v), q = scale * v;
    let f = (X0 + 1 - x0) / step;
    for (let i = 0; i < w; i++, f += 2 / step) {
      const g = f < 0 ? 0 : f > nx - 1.001 ? nx - 1.001 : f, c = g | 0, u = g - c, t = 1 - u;
      out[i] = low + p * (A[c] * t + A[c + 1] * u) + q * (B[c] * t + B[c + 1] * u);
    }
  };
}

/** data/surface.png: one byte per square metre. At the beginning only the box has any. */
async function surface(first: FirstMaps | null): Promise<Table<Uint8Array<ArrayBuffer>>> {
  if (first) {
    const { box: [west, , , north], parts } = first, bmp = await picture(parts["surface.box"]), { width: n, height: m } = bmp, c = new OffscreenCanvas(n, m).getContext("2d", { willReadFrequently: true })!, w = X1 - X0, h = Z1 - Z0, out = new Uint8Array(w * h);
    c.drawImage(bmp, 0, 0);
    bmp.close();
    const px = new Uint32Array(c.getImageData(0, 0, n, m).data.buffer);
    for (let k = 0, i = 0; k < m; k++) for (let o = (Z1 - north + k) * w + west - X0, e = o + n; o < e; o++, i++) out[o] = px[i];
    return { data: out, w, h };
  }
  const { data: px, w, h } = await pixels("data/surface.png"), out = new Uint8Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = px[i];
  return { data: out, w, h };
}

/** The two halves of skyvis.webp: at the beginning cells of 8 m, and over them the box. */
async function begunSky({ box: [west, south], parts }: FirstMaps, w: number, h: number): Promise<Table<Uint32Array>> {
  const c = new OffscreenCanvas(w, h * 2).getContext("2d", { willReadFrequently: true })!, low = await picture(parts["sky.low"]), box = await picture(parts["sky.box"]), n = box.width, m = box.height / 2, l = low.height / 2;
  for (let i = 0; i < 2; i++) c.drawImage(low, 0, i * l, low.width, l, 0, i * h, w, h);
  for (let i = 0; i < 2; i++) c.drawImage(box, 0, i * m, n, m, (west - X0) / 2, i * h + (south - Z0) / 2, n, m);
  low.close();
  box.close();
  return { data: new Uint32Array(c.getImageData(0, 0, w, h * 2).data.buffer), w, h: h * 2 };
}

/** data/skyvis.bin, two bytes per cell, with the height of the ground: four half floats each. The smaller copy is a grey picture: how much sky, and north of it how high the roofs. */
async function sky(first: FirstMaps | null): Promise<Table<Uint16Array<ArrayBuffer>> | null> {
  const w = (X1 - X0) / 2, h = (Z1 - Z0) / 2, n = w * h, small = await (first ? begunSky(first, w, h) : pixels("data/skyvis.webp")).catch(() => null), b = small ? null : await bytes("data/skyvis.bin");
  if (small ? small.w !== w || small.h !== 2 * h : b?.length !== n * 2) return null;
  const table = (f: number) => { const t = new Uint16Array(256 * 4); halves(new Uint32Array(Float32Array.from({ length: 256 }, (_, i) => i * f).buffer), 256, t, 0); return t; };
  const out = new Uint16Array(n * 4), T = [table(1 / 255), table(1)], line = new Float32Array(w), bits = new Uint32Array(line.buffer), at = rows(w, await (first ? heights : exact)());
  for (let c = 0; c < 2; c++) {
    const t = T[c];
    if (small) { const px = small.data, from = c * n; for (let i = 0; i < n; i++) out[i * 4 + c] = t[(px[from + i] & 255) << 2]; }
    else for (let i = 0; i < n; i++) out[i * 4 + c] = t[b![i * 2 + c] << 2];
  }
  for (let k = 0; k < h; k++) { at(k, line); halves(bits, w, out, k * w * 4 + 2); }
  return { data: out, w, h };
}

/** What windows mirror (pipeline/buildings_skyline.py): one texel per 2 m, heights above the sea. R = roof, G = top of a tree crown, B = middle of the crown, A = ground. */
async function skyline(): Promise<Table<Uint16Array<ArrayBuffer>>> {
  const { data: px, w, h } = await pixels("data/skyline.png"), out = new Uint16Array(w * h * 4), at = rows(w, await exact()), g = new Float32Array(w), v = new Float32Array(w), bits = new Uint32Array(v.buffer);
  const roof = Float32Array.from({ length: 256 }, (_, b) => (b <= 160 ? b / 2.5 : 64 + (b - 160) * 2));
  for (let k = 0; k < h; k++) {
    const o = k * w;
    at(k, g);
    for (let i = 0; i < w; i++) v[i] = g[i] + roof[px[o + i] & 255];
    halves(bits, w, out, o * 4);
    for (let i = 0; i < w; i++) v[i] = g[i] + ((px[o + i] >>> 8) & 255) / 8;
    halves(bits, w, out, o * 4 + 1);
    for (let i = 0; i < w; i++) v[i] = g[i] + ((px[o + i] >>> 16) & 255) / 8;
    halves(bits, w, out, o * 4 + 2);
    v.set(g);
    halves(bits, w, out, o * 4 + 3);
  }
  return { data: out, w, h };
}

/** One after the other: whoever asks first gets it first. */
let queue: Promise<unknown> = Promise.resolve();
onmessage = (e: MessageEvent<Ask>) => {
  const { id, what, first } = e.data;
  base = e.data.base;
  queue = queue.then(async () => {
    try {
      if (what === "land") {
        const { meta, data } = await heights(), m = coarseLand(meta, data), got = { land: pack(m.land), hills: pack(m.hills) };
        postMessage({ id, got }, { transfer: [got.land, got.hills].flatMap((d) => [d.index.buffer, d.pieces!.buffer, d.packed!.bytes.buffer]) });
        return;
      }
      if (first && !ground && what !== "surface") { early = true; ground = begun(first); }
      const got = what === "heights" ? await (first ? heights : exact)().then(({ data }) => ({ data: data.slice(), w: 0, h: 0 })) : await { surface, sky, skyline }[what](first);
      postMessage({ id, got }, { transfer: got ? [got.data.buffer] : [] });
    } catch (x) { postMessage({ id, why: String(x) }); }
  });
};
