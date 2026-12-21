import { lookAround } from "./around";
import { I0, I1, J0, J1, TILE } from "./extent";
import type { HeightMeta } from "./heights";

/** Looks around for view.ts, on a core of its own: a thousand samples in each of hundreds of directions are too much for the time of a picture. */
let meta: HeightMeta, top: Uint16Array | null = null;
/**
 * The same, but every house and hill narrower by one cell of the map, and by two. What such a house hides from one place stays hidden from all places within
 * that distance; the corner of a real one nearby may let something appear after two steps. There a moment after the start: until then each question looks for the
 * lowest cells itself. Whoever stands still asks only once, and what the full width of the houses hides may well be in sight.
 */
const narrow: Uint16Array[] = [];

interface Start { meta: HeightMeta; ground: Uint16Array; url: string }
interface Look { x: number; y: number; z: number; lift: number; roam: number; slope: Float32Array<ArrayBuffer> }

async function start(m: Start): Promise<void> {
  meta = m.meta;
  const { nx, nz, scale } = meta, small = await fetch(m.url).catch(() => null), r = small?.ok && small.headers.get("content-type")?.includes("webp") ? small : await fetch(m.url.replace(".webp", ".png"));
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none" });
  if (bmp.width !== nx || bmp.height !== nz) throw new Error(`${bmp.width} x ${bmp.height}`);
  const c = new OffscreenCanvas(nx, nz).getContext("2d", { willReadFrequently: true })!;
  c.drawImage(bmp, 0, 0);
  const px = new Uint32Array(c.getImageData(0, 0, nx, nz).data.buffer), T = m.ground, G = T.slice(), low = Math.round(0.4 / scale), per = 0.5 / scale;
  for (let i = 0; i < T.length; i++) { const t = T[i] - low + (px[i] & 255) * per; T[i] = t < 0 ? 0 : t > 65535 ? 65535 : t; }
  top = T;
  postMessage({ ready: true, levels: tops(G, px, nx, nz, per), roofs: roofs(G, px) }, { transfer: [] });
}

/** How high the highest of each tile of the map stands, in metres, row by row. The map of the houses ends at 127 m: whatever reaches that far may be higher. */
function roofs(G: Uint16Array, px: Uint32Array): Float32Array {
  const { nx, nz, x0, z0, step, base, scale } = meta, W = I1 - I0, out = new Float32Array(W * (J1 - J0)).fill(-1e3);
  for (let j = 0, o = 0; j < nz; j++) {
    const r = Math.floor((z0 + j * step) / TILE) - J0;
    if (r < 0 || r >= J1 - J0) { o += nx; continue; }
    for (let i = 0; i < nx; i++, o++) {
      const c = Math.floor((x0 + i * step) / TILE) - I0, h = px[o] & 255, y = h === 255 ? 1e3 : base + G[o] * scale + h * 0.5;
      if (c >= 0 && c < W && y > out[r * W + c]) out[r * W + c] = y;
    }
  }
  return out;
}

/** The lowest of 3 x 3 cells, some rows at a time: questions come in between. */
async function narrower(T: Uint16Array, nx: number, nz: number): Promise<Uint16Array> {
  const A = new Uint16Array(T.length), B = new Uint16Array(T.length), pause = () => new Promise((go) => setTimeout(go));
  for (let j = 0; j < nz; j++) {
    if (j % 64 === 63) await pause();
    for (let i = 0, o = j * nx; i < nx; i++, o++) { let t = T[o]; if (i > 0 && T[o - 1] < t) t = T[o - 1]; if (i < nx - 1 && T[o + 1] < t) t = T[o + 1]; A[o] = t; }
  }
  for (let j = 0; j < nz; j++) {
    if (j % 64 === 63) await pause();
    for (let i = 0, o = j * nx; i < nx; i++, o++) { let t = A[o]; if (j > 0 && A[o - nx] < t) t = A[o - nx]; if (j < nz - 1 && A[o + nx] < t) t = A[o + nx]; B[o] = t; }
  }
  return B;
}

/** For the light of the sky (skyField.ts): height of the ground and of the houses in pairs, then the highest of 2 x 2, 4 x 4 ... of them. */
function tops(G: Uint16Array, px: Uint32Array, nx: number, nz: number, per: number): Uint16Array[] {
  let w = nx, h = nz, a = new Uint16Array(nx * nz * 2);
  for (let i = 0; i < G.length; i++) { const t = G[i] + (px[i] & 255) * per; a[i * 2] = G[i]; a[i * 2 + 1] = t > 65535 ? 65535 : t; }
  const all = [a];
  for (let l = 1; l < 7; l++) {
    const W = nx >> l, H = nz >> l, b = new Uint16Array(W * H * 2);
    for (let j = 0, o = 0; j < H; j++) for (let i = 0; i < W; i++, o += 2) {
      const p = (j * 2 * w + i * 2) * 2, q = p + w * 2;
      b[o] = Math.max(a[p], a[p + 2], a[q], a[q + 2]); b[o + 1] = Math.max(a[p + 1], a[p + 3], a[q + 1], a[q + 3]);
    }
    all.push(b); a = b; w = W; h = H;
  }
  void h;
  return all;
}

onmessage = async (e: MessageEvent<Start | Look>) => {
  const m = e.data;
  if ("ground" in m) {
    try { await start(m); } catch (x) { postMessage({ ready: false, why: String(x) }); return; }
    narrow[0] = await narrower(top!, meta.nx, meta.nz);
    narrow[1] = await narrower(narrow[0], meta.nx, meta.nz);
    return;
  }
  const t0 = performance.now(), ready = Math.min(narrow.length, m.roam + 1), known = lookAround(top!, ready ? narrow[ready - 1] : top!, m.roam + 1 - ready, meta, m.x, m.y, m.z, m.lift, m.slope);
  postMessage({ ...m, known, cost: performance.now() - t0 }, { transfer: [m.slope.buffer] });
};
