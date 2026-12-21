/** Takes a picture apart for finer.ts: fetched and unpacked here, it goes to the page as squares, and once as a whole in the size of such a square. */
import { steady } from "./steady";

steady(2, (what) => console.error(what));
const plain: ImageBitmapOptions = { colorSpaceConversion: "none", premultiplyAlpha: "none" };

async function open(url: string, size: number): Promise<ImageBitmap> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const bmp = await createImageBitmap(await r.blob(), plain);
  return bmp.width === size && bmp.height === size ? bmp : createImageBitmap(bmp, { ...plain, resizeWidth: size, resizeHeight: size, resizeQuality: "high" });
}

self.onmessage = async (e: MessageEvent<{ id: number; urls: string[]; size: number; side: number }>) => {
  const { id, urls, size, side } = e.data;
  try {
    const whole = await Promise.all(urls.map((u) => open(u, size))), parts: ImageBitmap[][] = [];
    for (let y = 0; y < size; y += side) for (let x = 0; x < size; x += side) parts.push(await Promise.all(whole.map((b) => createImageBitmap(b, x, y, side, side, plain))));
    parts.push(await Promise.all(whole.map((b) => createImageBitmap(b, { ...plain, resizeWidth: side, resizeHeight: side, resizeQuality: "high" }))));
    for (const b of whole) b.close();
    (self as unknown as Worker).postMessage({ id, parts }, parts.flat());
  } catch (err) { (self as unknown as Worker).postMessage({ id, error: String(err) }); }
};
