/** Unpacks one of the maps of the whole city (net.ts, `cityPicture`): 100 megabytes and more, turned upside down for the card and cut into strips. */
import { steady } from "./steady";

steady(2, (what) => console.error(what));
export interface Strips { w: number; h: number; rows: number; strips: ImageBitmap[]; /** the four values of the pixel that is texel 0, 0 on the card */ corner: Uint8ClampedArray; bytes: number }

/** Red, green, blue and alpha as four grey pictures one below the other (tools/squeeze.py): put together again strip by strip. */
async function planes(blob: Blob, texels: number, plain: ImageBitmapOptions): Promise<[Strips, Transferable[]]> {
  const whole = await createImageBitmap(blob, plain), { width: w } = whole, h = whole.height / 4, rows = Math.max(1, Math.floor(texels / w)), strips: ImageBitmap[] = [];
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
  whole.close();
  return [{ w, h, rows, strips, corner, bytes: blob.size }, strips];
}

self.onmessage = async (e: MessageEvent<{ urls: string[]; texels: number; flip: boolean }>) => {
  const { urls, texels, flip } = e.data;
  try {
    let blob: Blob | null = null, blobUrl = "", why = "";
    for (const url of urls) {
      const r = await fetch(url), type = r.headers.get("content-type") ?? "";
      if (r.ok && type.startsWith("image/")) { blob = await r.blob(); blobUrl = url; break; }
      why = `${url}: HTTP ${r.status} ${type}`;
    }
    if (!blob) throw new Error(why);
    const plain: ImageBitmapOptions = { colorSpaceConversion: "none", premultiplyAlpha: "none" };
    if (/planes/.test(blobUrl)) return (self as unknown as Worker).postMessage(...(await planes(blob, texels, plain)));
    const whole = await createImageBitmap(blob, { ...plain, imageOrientation: flip ? "flipY" : "none" }), { width: w, height: h } = whole, rows = Math.max(1, Math.floor(texels / w)), strips: ImageBitmap[] = [];
    for (let y = 0; y < h; y += rows) strips.push(await createImageBitmap(whole, 0, y, w, Math.min(rows, h - y), plain));
    whole.close();
    const g = new OffscreenCanvas(1, 1).getContext("2d", { willReadFrequently: true })!;
    g.drawImage(strips[0], 0, 0);
    const out: Strips = { w, h, rows, strips, corner: g.getImageData(0, 0, 1, 1).data, bytes: blob.size };
    (self as unknown as Worker).postMessage(out, strips);
  } catch (err) { (self as unknown as Worker).postMessage({ error: String(err) }); }
};
