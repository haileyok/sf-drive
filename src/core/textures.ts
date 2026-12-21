import { firstMaps } from "./firstMaps";
import { mapTable } from "./maps";
import { renew } from "./net";
import "@babylonjs/core/Engines/Extensions/engine.rawTexture";
import { Constants } from "@babylonjs/core/Engines/constants";
import { RawTexture2DArray } from "@babylonjs/core/Materials/Textures/rawTexture2DArray";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import type { Scene } from "@babylonjs/core/scene";
import { Packer } from "./bc7";
import { loading } from "./progress";

/** Many small pictures in one file: a hundred requests take their time even when they bring next to nothing. Null for a picture that isn't in it. */
export type Bundle = Promise<((url: string) => Blob | null) | null>;
/** The file: how long the list is (u32), the list {name: [from, bytes]}, the pictures one after the other (blender/facades/bundle.py). */
export async function openBundle(url: string): Bundle {
  try {
    const r = await fetch(url);
    if (!r.ok || /html/.test(r.headers.get("content-type") ?? "")) return null;
    const b = await r.arrayBuffer(), n = new DataView(b).getUint32(0, true), of = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))) as Record<string, [number, number]>;
    return (u) => { const at = of[u.slice(u.lastIndexOf("/") + 1)]; return at ? new Blob([new Uint8Array(b, 4 + n + at[0], at[1])], { type: "image/webp" }) : null; };
  } catch (e) { console.warn(`no bundle, the pictures come one by one: ${url}`, e); return null; }
}

/** `small`: the same pictures with 1024 pixels a side in a folder of their own (tools/small_textures.py), a quarter of the download. */
export const small = (url: string) => url.replace(/([^/]+)$/, "1k/$1");
async function picture(url: string, size: number, light: boolean, bundle?: Bundle): Promise<ImageBitmap> {
  let blob = (await bundle)?.(url) ?? null;
  if (!blob) {
    let r = light ? await fetch(small(url)) : null;
    if (!r?.ok || !r.headers.get("content-type")?.startsWith("image/")) r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: ${r.status}`);
    blob = await r.blob();
  }
  const plain: ImageBitmapOptions = { colorSpaceConversion: "none", premultiplyAlpha: "none" };
  let bmp = await createImageBitmap(blob, plain);
  if (bmp.width !== size || bmp.height !== size) {
    const other = await createImageBitmap(bmp, { ...plain, resizeWidth: size, resizeHeight: size, resizeQuality: "high" });
    bmp.close();
    bmp = other;
  }
  return bmp;
}
function pixels(bmp: ImageBitmap, size: number): Uint8ClampedArray {
  const g = new OffscreenCanvas(size, size).getContext("2d", { willReadFrequently: true })!;
  g.drawImage(bmp, 0, 0, size, size);
  return g.getImageData(0, 0, size, size).data;
}

/** A texture array that has no room yet: fillArray gives it some. */
const blank = (scene: Scene) => [null, 1, 1, 1, Constants.TEXTUREFORMAT_RGBA, scene, false, false, Texture.TRILINEAR_SAMPLINGMODE] as const;
export class LayerTexture extends RawTexture2DArray {
  /** all its layers are there; until then whatever wants it isn't drawn */
  full = false;
  constructor(scene: Scene, name: string) {
    super(...blank(scene));
    this.name = name;
  }
  override isReady(): boolean {
    return this.full && super.isReady();
  }
}

export interface Fill { alpha?: string[]; /** take the small pictures */ light?: boolean; /** after every layer */ had?: () => void; /** a layer whose picture is missing stays empty */ lenient?: boolean; /** pictures on their way at the same time, 4 if nothing is said */ many?: number; /** where they lie together */ bundle?: Bundle }

type Card = { _gl: WebGL2RenderingContext; wipeCaches(all?: boolean): void };
const packing = (gl: WebGL2RenderingContext) => (location.search.includes("nopack") ? null : Packer.get(gl));
function empty(gl: WebGL2RenderingContext, packer: Packer | null, size: number, count: number): WebGLTexture {
  if (packer) return packer.room(size, count);
  const t = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, t);
  gl.texStorage3D(gl.TEXTURE_2D_ARRAY, Math.log2(size) + 1, gl.RGBA8, size, size, count);
  return t;
}
/** Has the pictures come and puts them into a new texture on the card, or `into` layers of one that is there. */
async function build(engine: Card, size: number, rgb: string[], { alpha, light = false, had, lenient, many = 4, bundle }: Fill, turn?: () => Promise<void>, into?: { store: WebGLTexture; layer: number }): Promise<WebGLTexture> {
  loading.textures.want += rgb.length + (alpha?.length ?? 0);
  const gl = engine._gl, packer = packing(gl), T = gl.TEXTURE_2D_ARRAY;
  gl.activeTexture(gl.TEXTURE0);
  const store = into?.store ?? empty(gl, packer, size, rgb.length), first = into?.layer ?? 0;
  engine.wipeCaches(true);
  packer?.begin();
  // whoever is done takes the next one: while a page loads, waiting for the slowest of each handful costs half a second every time
  let next = 0, dead = false;
  try {
    await Promise.all(Array.from({ length: turn ? 1 : many }, async () => {
      for (let i = next++; i < rgb.length && !dead; i = next++) {
        try {
          const [c, a] = await Promise.all([picture(rgb[i], size, light, bundle), alpha ? picture(alpha[i], size, light, bundle) : null]);
          if (dead) return;
          await turn?.();
          if (packer) packer.put(store, size, first + i, c, a);
          else {
            const d = a ? pixels(c, size) : null, h = a ? pixels(a, size) : null;
            if (d && h) for (let q = 3; q < d.length; q += 4) d[q] = h[q - 3];
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(T, store);
            gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
            gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
            gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
            if (d) gl.texSubImage3D(T, 0, 0, 0, first + i, size, size, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(d.buffer));
            else gl.texSubImage3D(T, 0, 0, 0, first + i, size, size, 1, gl.RGBA, gl.UNSIGNED_BYTE, c);
          }
          c.close(); a?.close();
          engine.wipeCaches(true);
        } catch (e) {
          if (dead) return;
          if (!lenient) { dead = true; if (!into) gl.deleteTexture(store); throw e; }
          console.warn("no texture:", e);
        }
        loading.textures.have += alpha ? 2 : 1;
        had?.();
      }
    }));
  } finally { packer?.end(); }
  if (!packer) {
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(T, store);
    gl.generateMipmap(T);
  }
  return store;
}

/**
 * Fills a texture array from pictures. With `alpha`, the red channel of a second image becomes the alpha channel. Packed as BC7 where the card can
 * (bc7.ts). Every layer goes to the GPU by itself: one upload of hundreds of megabytes keeps the driver busy for everybody.
 * A texture that is full already keeps its old pictures until all the new ones are there. `turn`: one layer at a time, each when this says so.
 */
export async function fillArray(t: LayerTexture, size: number, rgb: string[], fill: Fill = {}, turn?: () => Promise<void>): Promise<void> {
  take(t, await build(t.getScene()!.getEngine() as unknown as Card, size, rgb, fill, turn), size, rgb.length);
}
/** Room for pictures that come and go one at a time (`refill`). */
export function room(scene: Scene, name: string, size: number, count: number): LayerTexture {
  const t = new LayerTexture(scene, name), engine = scene.getEngine() as unknown as Card, gl = engine._gl;
  gl.activeTexture(gl.TEXTURE0);
  take(t, empty(gl, packing(gl), size, count), size, count);
  return t;
}
/** Another picture in one layer of a texture that is in use; whoever draws with that layer sees the change in the making. */
export async function refill(t: LayerTexture, size: number, layer: number, rgb: string, alpha: string, turn: () => Promise<void>): Promise<void> {
  const engine = t.getScene()!.getEngine() as unknown as Card, store = (t.getInternalTexture()!._hardwareTexture as unknown as { underlyingResource: WebGLTexture }).underlyingResource;
  await build(engine, size, [rgb], { alpha: [alpha] }, turn, { store, layer });
}
/** Another texture of the card in place of what this one had. */
export function take(t: LayerTexture, store: WebGLTexture, size: number, depth: number): void {
  const engine = t.getScene()!.getEngine() as unknown as Card, gl = engine._gl, tex = t.getInternalTexture()!, hold = tex._hardwareTexture as unknown as { underlyingResource: WebGLTexture; set(t: WebGLTexture): void };
  gl.deleteTexture(hold.underlyingResource);
  hold.set(store);
  tex.width = tex.height = tex.baseWidth = tex.baseHeight = size;
  tex.depth = tex.baseDepth = depth;
  tex.generateMipMaps = true;
  tex._cachedAnisotropicFilteringLevel = tex._cachedWrapU = tex._cachedWrapV = null;
  engine.wipeCaches(true);
  t.updateSamplingMode(Texture.TRILINEAR_SAMPLINGMODE);
  t.full = true;
}

/** A tiling texture array that isn't ready until all its layers have come. `failed` hears of it if one doesn't. */
export function layers(scene: Scene, name: string, size: number, rgb: string[], alpha: string[] | undefined, light: boolean, failed: (e: Error) => void, bundle?: Bundle): LayerTexture {
  const t = tiling(scene, name);
  fillArray(t, size, rgb, { alpha, light, bundle }).catch(failed);
  return t;
}
function tiling(scene: Scene, name: string): LayerTexture {
  const t = new LayerTexture(scene, name);
  t.wrapU = t.wrapV = Texture.WRAP_ADDRESSMODE;
  t.anisotropicFilteringLevel = 16;
  return t;
}
/** A tiling texture array, once all its layers are there. */
export async function loadArray(scene: Scene, name: string, size: number, rgb: string[], alpha?: string[], light = false): Promise<LayerTexture> {
  const t = tiling(scene, name);
  await fillArray(t, size, rgb, { alpha, light });
  return t;
}

/** Sky visibility, roof height around and ground elevation in one half-float texture (see Env.skyMap). */
export async function loadSkyMap(scene: Scene, whole: Promise<unknown> = Promise.resolve()): Promise<RawTexture | null> {
  const first = await firstMaps(), got = await mapTable("sky", first);
  if (!got) return null;
  const { data: out, w, h } = got;
  const t = RawTexture.CreateRGBATexture(out, w, h, scene, false, false, Texture.BILINEAR_SAMPLINGMODE, Constants.TEXTURETYPE_HALF_FLOAT);
  t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
  if (first) void whole.then(() => mapTable("sky")).then((all) => { const it = t.getInternalTexture(), gl = (scene.getEngine() as unknown as Card)._gl; if (all && it) return renew(scene, it, 0, w, h, gl.RGBA, gl.HALF_FLOAT, 4, all.data); }).catch((e) => console.error("the sky's map itself didn't come:", e));
  return t;
}
