/** Fetches pictures and opens them away from the page's own thread. */
export type Look = { id: number; url: string } | { id: number; blob: Blob };
/** `raw`: four bytes a pixel, which go to the card without anybody touching them again; `image` where that would lose something (colours under alpha 0) */
export type Opened = { id: number; bytes: number; raw: ArrayBuffer } | { id: number; bytes: number; image: ImageBitmap } | { id: number; failed: string };
const say = (m: Opened, t: Transferable[] = []) => (postMessage as (m: unknown, t: Transferable[]) => void)(m, t);
onmessage = async (e: MessageEvent<Look>) => {
  const q = e.data;
  try {
    let b: Blob; if ("blob" in q) b = q.blob; else { const r = await fetch(q.url); if (!r.ok) throw new Error(`${q.url}: ${r.status}`); b = await r.blob(); }
    const image = await createImageBitmap(b.slice(0, b.size, "image/avif"), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    try {
      const f = new VideoFrame(image, { timestamp: 0, alpha: "keep" }), how = { format: "RGBA", colorSpace: "srgb" } as VideoFrameCopyToOptions;
      if (f.format === "BGRX" || f.format === "RGBX") { const raw = new ArrayBuffer(f.allocationSize(how)); await f.copyTo(raw, how); f.close(); if (raw.byteLength === image.width * image.height * 4) { image.close(); say({ id: q.id, bytes: b.size, raw }, [raw]); return; } } else f.close();
    } catch { /* the other way, then */ }
    say({ id: q.id, bytes: b.size, image }, [image]);
  } catch (x) { say({ id: q.id, failed: String(x) }); }
};
