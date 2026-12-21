/** Unpacks one of the maps of the whole city (net.ts, `cityPicture`): 100 megabytes and more, turned upside down for the card and cut into strips. */
import { steady } from "./steady";

steady(2, (what) => console.error(what));
export interface Strips { w: number; h: number; rows: number; strips: ImageBitmap[]; /** the four values of the pixel that is texel 0, 0 on the card */ corner: Uint8ClampedArray; bytes: number }

self.onmessage = async (e: MessageEvent<{ urls: string[]; texels: number; flip: boolean }>) => {
  const { urls, texels, flip } = e.data;
  try {
    let blob: Blob | null = null, why = "";
    for (const url of urls) {
      const r = await fetch(url), type = r.headers.get("content-type") ?? "";
      if (r.ok && type.startsWith("image/")) { blob = await r.blob(); break; }
      why = `${url}: HTTP ${r.status} ${type}`;
    }
    if (!blob) throw new Error(why);
    const plain: ImageBitmapOptions = { colorSpaceConversion: "none", premultiplyAlpha: "none" };
    const whole = await createImageBitmap(blob, { ...plain, imageOrientation: flip ? "flipY" : "none" }), { width: w, height: h } = whole, rows = Math.max(1, Math.floor(texels / w)), strips: ImageBitmap[] = [];
    for (let y = 0; y < h; y += rows) strips.push(await createImageBitmap(whole, 0, y, w, Math.min(rows, h - y), plain));
    whole.close();
    const g = new OffscreenCanvas(1, 1).getContext("2d", { willReadFrequently: true })!;
    g.drawImage(strips[0], 0, 0);
    const out: Strips = { w, h, rows, strips, corner: g.getImageData(0, 0, 1, 1).data, bytes: blob.size };
    (self as unknown as Worker).postMessage(out, strips);
  } catch (err) { (self as unknown as Worker).postMessage({ error: String(err) }); }
};
