import { lookAround } from "./around";
import type { HeightMeta } from "./heights";

/** Looks around for view.ts, on a core of its own: a thousand samples in each of hundreds of directions are too much for the time of a picture. */
let meta: HeightMeta, top: Uint16Array | null = null;

interface Start { meta: HeightMeta; ground: Uint16Array; url: string }
interface Look { x: number; y: number; z: number; lift: number; slope: Float32Array<ArrayBuffer> }

async function start(m: Start): Promise<void> {
  meta = m.meta;
  const { nx, nz, scale } = meta, r = await fetch(m.url);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none" });
  if (bmp.width !== nx || bmp.height !== nz) throw new Error(`${bmp.width} x ${bmp.height}`);
  const c = new OffscreenCanvas(nx, nz).getContext("2d", { willReadFrequently: true })!;
  c.drawImage(bmp, 0, 0);
  const px = new Uint32Array(c.getImageData(0, 0, nx, nz).data.buffer), T = m.ground, G = T.slice(), low = Math.round(0.4 / scale), per = 0.5 / scale;
  for (let i = 0; i < T.length; i++) { const t = T[i] - low + (px[i] & 255) * per; T[i] = t < 0 ? 0 : t > 65535 ? 65535 : t; }
  top = T;
  postMessage({ ready: true, levels: tops(G, px, nx, nz, per) }, { transfer: [] });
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
    try { await start(m); } catch (x) { postMessage({ ready: false, why: String(x) }); }
    return;
  }
  const t0 = performance.now(), known = lookAround(top!, meta, m.x, m.y, m.z, m.lift, m.slope);
  postMessage({ ...m, known, cost: performance.now() - t0 }, { transfer: [m.slope.buffer] });
};
