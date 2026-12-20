import { FileToolsOptions } from "@babylonjs/core/Misc/fileTools";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { InternalTexture } from "@babylonjs/core/Materials/Textures/internalTexture";
import type { ITextureCreationOptions } from "@babylonjs/core/Materials/Textures/texture";
import type { Scene } from "@babylonjs/core/scene";
import { steady, waitFor } from "./steady";
import { troubles } from "./progress";
import { Packer } from "./bc7";
import { view } from "./view";
import { inTurn } from "./turns";

/** Downloads of the page itself. The workers have their own share (tile.worker.ts). */
export function steadyPage(): void {
  steady(32, (what) => { console.error(what); if (!troubles.includes(what)) troubles.push(what); });
  // what Babylon fetches by itself
  FileToolsOptions.DefaultRetryStrategy = (_url, request, tries) => (tries < 8 && (request.status === 0 || request.status === 429 || request.status >= 500) ? waitFor(tries) : -1);
}

/** Pictures that have come, by address: materials that share one share its copy on the graphics card too, which Babylon finds by the local address. */
const pictures = new Map<string, Promise<string>>();
const LARGE = 4e6;
/** The same pictures, unpacked beside the page's own work: an `<img>` is unpacked at the moment it goes to the graphics card, and stops the frame for that. Each is used once. */
const unpacked = new Map<string, ImageBitmap>();

/** Pictures on the card that wait to be packed (bc7.ts), which leaves a quarter of their size: one in a frame, and none while moving, because it takes a few milliseconds. */
const waiting: Texture[] = [];
function pack(t: Texture): void {
  if (location.search.includes("nopack") || t.name.includes("lampmap") || waiting.push(t) > 1) return;
  const scene = t.getScene()!, engine = scene.getEngine() as unknown as { _gl: WebGL2RenderingContext; wipeCaches(all?: boolean): void; updateTextureSamplingMode(mode: number, t: InternalTexture): void };
  const seen = scene.onBeforeRenderObservable.add(() => {
    if (view.speed > 3) return;
    const it = waiting.shift()?.getInternalTexture() as (InternalTexture & { packed?: boolean }) | null | undefined;
    if (!waiting.length) scene.onBeforeRenderObservable.remove(seen);
    if (!it || it.packed || !it.isReady || !it.generateMipMaps || it._useSRGBBuffer || it.width % 4 || it.height % 4 || it.width * it.height < 65536) return;
    const p = Packer.get(engine._gl), hold = it._hardwareTexture as unknown as { underlyingResource: WebGLTexture; set(t: WebGLTexture): void };
    if (!p) return;
    const old = hold.underlyingResource;
    hold.set(p.flat(old, it.width, it.height));
    engine._gl.deleteTexture(old);
    it.packed = true;
    it._cachedAnisotropicFilteringLevel = it._cachedWrapU = it._cachedWrapV = null;
    engine.wipeCaches(true);
    engine.updateTextureSamplingMode(it.samplingMode, it);
  });
}

async function picture(urls: string[]): Promise<Blob> {
  let why = "";
  for (const url of urls) {
    const r = await fetch(url), type = r.headers.get("content-type") ?? "";
    if (r.ok && type.startsWith("image/")) return r.blob();
    why = `${url}: HTTP ${r.status} ${type}`;
  }
  throw new Error(why);
}

/**
 * A texture from a picture file. More than one address: the first that is there (a smaller copy, squeezed.ts). An `<img>`, which Babylon would use, is asked for once: if the answer is "too many requests", the texture never
 * comes, and whatever needs it is never drawn. Not ready until the picture is there.
 */
export function texture(from: string | string[], scene: Scene, options: ITextureCreationOptions = {}): Texture {
  const urls = typeof from === "string" ? [from] : from, url = urls[0], { onLoad, onError, ...rest } = options;
  const t = new Texture(null, scene, rest);
  t.name = url;
  let large = false;
  const local = pictures.get(url) ?? (async () => {
    const b = await picture(urls);
    large = b.size > LARGE;
    const at = URL.createObjectURL(b);
    // WebGL doesn't turn a bitmap upside down on its way to the card as it does with an `<img>`, so that is done here. The largest (maps of the whole city) stay as they are.
    const bits = large ? null : await createImageBitmap(b, { premultiplyAlpha: "none", colorSpaceConversion: "none", imageOrientation: rest.invertY === false ? "none" : "flipY" }).catch(() => null);
    if (bits) unpacked.set(at, bits);
    return at;
  })();
  pictures.set(url, local);
  local.then((at) => {
    const bits = unpacked.get(at) ?? null;
    unpacked.delete(at);
    // four megabytes on their way to the card hold up the page for 4 ms or more, and several often come at once
    inTurn(() => t.updateURL(at, bits, () => {
      bits?.close();
      if (large) { pictures.delete(url); URL.revokeObjectURL(at); } // the large ones are used once
      pack(t);
      onLoad?.();
    }));
  }).catch((e: Error) => { pictures.delete(url); console.error(e.message); onError?.(e.message, e); });
  return t;
}
