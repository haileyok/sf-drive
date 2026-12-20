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
  const px = new Uint32Array(c.getImageData(0, 0, nx, nz).data.buffer), T = m.ground, low = Math.round(0.4 / scale), per = 0.5 / scale;
  for (let i = 0; i < T.length; i++) { const t = T[i] - low + (px[i] & 255) * per; T[i] = t < 0 ? 0 : t > 65535 ? 65535 : t; }
  top = T;
}

onmessage = async (e: MessageEvent<Start | Look>) => {
  const m = e.data;
  if ("ground" in m) {
    try { await start(m); postMessage({ ready: true }); } catch (x) { postMessage({ ready: false, why: String(x) }); }
    return;
  }
  const t0 = performance.now(), known = lookAround(top!, meta, m.x, m.y, m.z, m.lift, m.slope);
  postMessage({ ...m, known, cost: performance.now() - t0 }, { transfer: [m.slope.buffer] });
};
