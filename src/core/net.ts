import { FileToolsOptions } from "@babylonjs/core/Misc/fileTools";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { ITextureCreationOptions } from "@babylonjs/core/Materials/Textures/texture";
import type { Scene } from "@babylonjs/core/scene";
import { steady, waitFor } from "./steady";
import { troubles } from "./progress";

/** Downloads of the page itself. The workers have their own share (tile.worker.ts). */
export function steadyPage(): void {
  steady(32, (what) => { console.error(what); if (!troubles.includes(what)) troubles.push(what); });
  // what Babylon fetches by itself
  FileToolsOptions.DefaultRetryStrategy = (_url, request, tries) => (tries < 8 && (request.status === 0 || request.status === 429 || request.status >= 500) ? waitFor(tries) : -1);
}

/** Pictures that have come, by address: materials that share one share its copy on the graphics card too, which Babylon finds by the local address. */
const pictures = new Map<string, Promise<string>>();
const LARGE = 4e6;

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
    return URL.createObjectURL(b);
  })();
  pictures.set(url, local);
  local.then((at) => t.updateURL(at, null, () => {
    if (large) { pictures.delete(url); URL.revokeObjectURL(at); } // the large ones are used once
    onLoad?.();
  })).catch((e: Error) => { pictures.delete(url); console.error(e.message); onError?.(e.message, e); });
  return t;
}
