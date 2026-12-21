/** Unpacks one of the maps of the whole city (net.ts, `cityPicture`): 100 megabytes and more, turned upside down for the card and cut into strips. */
import { X0, X1, Z0, Z1 } from "./extent";
import type { FirstMaps } from "./firstMaps";
import { steady } from "./steady";

steady(2, (what) => console.error(what));
export interface Strips { w: number; h: number; rows: number; strips: ImageBitmap[]; /** the four values of the pixel that is texel 0, 0 on the card */ corner: Uint8ClampedArray; bytes: number }

/** Red, green, blue and alpha as four grey pictures one below the other (tools/squeeze.py): put together again strip by strip. */
async function planes(whole: ImageBitmap | OffscreenCanvas, size: number, texels: number, plain: ImageBitmapOptions): Promise<[Strips, Transferable[]]> {
  const { width: w } = whole, h = whole.height / 4, rows = Math.max(1, Math.floor(texels / w)), strips: ImageBitmap[] = [];
  const c = new OffscreenCanvas(w, rows * 4), g = c.getContext("2d", { willReadFrequently: true })!;
  let corner = new Uint8ClampedArray(4);
  for (let y = 0; y < h; y += rows) {
    const n = Math.min(rows, h - y);
    for (let k = 0; k < 4; k++) g.drawImage(whole, 0, k * h + y, w, n, 0, k * n, w, n);
    const from = new Uint32Array(g.getImageData(0, 0, w, n * 4).data.buffer), to = new ImageData(w, n), px = new Uint32Array(to.data.buffer), size = w * n;
    for (let i = 0; i < size; i++) px[i] = (from[i] & 255) | (from[i + size] & 255) << 8 | (from[i + 2 * size] & 255) << 16 | from[i + 3 * size] << 24;
    if (!y) corner = to.data.slice(0, 4);
    strips.push(await createImageBitmap(to, plain));
  }
  if ("close" in whole) whole.close();
  return [{ w, h, rows, strips, corner, bytes: size }, strips];
}
/** The streets' map as a visit begins with it (firstMaps.ts): cells of 16 m, and over them the box around the start. */
async function begun({ box: [west, , , north], parts }: FirstMaps, plain: ImageBitmapOptions): Promise<OffscreenCanvas> {
  const of = (name: string) => createImageBitmap(new Blob([parts[name]], { type: "image/webp" }), plain), low = await of("road.low"), box = await of("road.box"), w = (X1 - X0) / 2, h = (Z1 - Z0) / 2;
  const c = new OffscreenCanvas(w, h * 4), g = c.getContext("2d", { willReadFrequently: true })!, l = low.height / 4, m = box.height / 4;
  for (let k = 0; k < 4; k++) {
    g.imageSmoothingEnabled = k < 3;                               // the last one is made of bits
    g.drawImage(low, 0, k * l, low.width, l, 0, k * h, w, h);
    g.drawImage(box, 0, k * m, box.width, m, (west - X0) / 2, k * h + (Z1 - north) / 2, box.width, m);
  }
  low.close();
  box.close();
  return c;
}

self.onmessage = async (e: MessageEvent<{ urls: string[]; texels: number; flip: boolean; first: FirstMaps | null }>) => {
  const { urls, texels, flip, first } = e.data, plain: ImageBitmapOptions = { colorSpaceConversion: "none", premultiplyAlpha: "none" };
  try {
    if (first) return (self as unknown as Worker).postMessage(...(await planes(await begun(first, plain), 0, texels, plain)));
    let blob: Blob | null = null, blobUrl = "", why = "";
    for (const url of urls) {
      const r = await fetch(url), type = r.headers.get("content-type") ?? "";
      if (r.ok && type.startsWith("image/")) { blob = await r.blob(); blobUrl = url; break; }
      why = `${url}: HTTP ${r.status} ${type}`;
    }
    if (!blob) throw new Error(why);
    if (/planes/.test(blobUrl)) return (self as unknown as Worker).postMessage(...(await planes(await createImageBitmap(blob, plain), blob.size, texels, plain)));
    const whole = await createImageBitmap(blob, { ...plain, imageOrientation: flip ? "flipY" : "none" }), { width: w, height: h } = whole, rows = Math.max(1, Math.floor(texels / w)), strips: ImageBitmap[] = [];
    for (let y = 0; y < h; y += rows) strips.push(await createImageBitmap(whole, 0, y, w, Math.min(rows, h - y), plain));
    whole.close();
    const g = new OffscreenCanvas(1, 1).getContext("2d", { willReadFrequently: true })!;
    g.drawImage(strips[0], 0, 0);
    const out: Strips = { w, h, rows, strips, corner: g.getImageData(0, 0, 1, 1).data, bytes: blob.size };
    (self as unknown as Worker).postMessage(out, strips);
  } catch (err) { (self as unknown as Worker).postMessage({ error: String(err) }); }
};
