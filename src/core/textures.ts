import { mapTable } from "./maps";
import "@babylonjs/core/Engines/Extensions/engine.rawTexture";
import { Constants } from "@babylonjs/core/Engines/constants";
import { RawTexture2DArray } from "@babylonjs/core/Materials/Textures/rawTexture2DArray";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import type { Scene } from "@babylonjs/core/scene";
import { Packer } from "./bc7";
import { loading } from "./progress";

/** `small`: the same pictures with 1024 pixels a side in a folder of their own (tools/small_textures.py), a quarter of the download. */
const small = (url: string) => url.replace(/([^/]+)$/, "1k/$1");
async function picture(url: string, size: number, light: boolean): Promise<ImageBitmap> {
  let r = light ? await fetch(small(url)) : null;
  if (!r?.ok || !r.headers.get("content-type")?.startsWith("image/")) r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const plain: ImageBitmapOptions = { colorSpaceConversion: "none", premultiplyAlpha: "none" };
  let bmp = await createImageBitmap(await r.blob(), plain);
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
  constructor(scene: Scene, name: string) {
    super(...blank(scene));
    this.name = name;
  }
}

export interface Fill { alpha?: string[]; /** take the small pictures */ light?: boolean; /** after every layer */ had?: () => void; /** a layer whose picture is missing stays empty */ lenient?: boolean }

/**
 * Fills a texture array from pictures. With `alpha`, the red channel of a second image becomes the alpha channel. Packed as BC7 where the card can
 * (bc7.ts). Every layer goes to the GPU by itself: one upload of hundreds of megabytes keeps the driver busy for everybody.
 */
export async function fillArray(t: LayerTexture, size: number, rgb: string[], { alpha, light = false, had, lenient }: Fill = {}): Promise<void> {
  loading.textures.want += rgb.length + (alpha?.length ?? 0);
  const engine = t.getScene()!.getEngine() as unknown as { _gl: WebGL2RenderingContext; wipeCaches(all?: boolean): void };
  const gl = engine._gl, packer = location.search.includes("nopack") ? null : Packer.get(gl), T = gl.TEXTURE_2D_ARRAY;
  // the engine's own one pixel gives way to a texture with room for everything
  const tex = t.getInternalTexture()!, hold = tex._hardwareTexture as unknown as { underlyingResource: WebGLTexture; set(t: WebGLTexture): void };
  gl.activeTexture(gl.TEXTURE0);
  gl.deleteTexture(hold.underlyingResource);
  let store: WebGLTexture;
  if (packer) store = packer.room(size, rgb.length);
  else {
    store = gl.createTexture()!;
    gl.bindTexture(T, store);
    gl.texStorage3D(T, Math.log2(size) + 1, gl.RGBA8, size, size, rgb.length);
  }
  hold.set(store);
  tex.width = tex.height = tex.baseWidth = tex.baseHeight = size;
  tex.depth = tex.baseDepth = rgb.length;
  tex.generateMipMaps = true;
  engine.wipeCaches(true);
  packer?.begin();
  try {
    for (let i = 0; i < rgb.length; i += 4)
      await Promise.all(rgb.slice(i, i + 4).map(async (url, k) => {
        try {
          const [c, a] = await Promise.all([picture(url, size, light), alpha ? picture(alpha[i + k], size, light) : null]);
          if (packer) packer.put(store, size, i + k, c, a);
          else {
            const d = a ? pixels(c, size) : null, h = a ? pixels(a, size) : null;
            if (d && h) for (let q = 3; q < d.length; q += 4) d[q] = h[q - 3];
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(T, store);
            gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
            gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
            gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
            if (d) gl.texSubImage3D(T, 0, 0, 0, i + k, size, size, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(d.buffer));
            else gl.texSubImage3D(T, 0, 0, 0, i + k, size, size, 1, gl.RGBA, gl.UNSIGNED_BYTE, c);
          }
          c.close(); a?.close();
          engine.wipeCaches(true);
        } catch (e) {
          if (!lenient) throw e;
          console.warn("no texture:", e);
        }
        loading.textures.have += alpha ? 2 : 1;
        had?.();
      }));
  } finally { packer?.end(); }
  if (!packer) {
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(T, store);
    gl.generateMipmap(T);
  }
  engine.wipeCaches(true);
  t.updateSamplingMode(Texture.TRILINEAR_SAMPLINGMODE);
}

/** A tiling texture array, once all its layers are there. */
export async function loadArray(scene: Scene, name: string, size: number, rgb: string[], alpha?: string[], light = false): Promise<RawTexture2DArray> {
  const t = new LayerTexture(scene, name);
  t.wrapU = t.wrapV = Texture.WRAP_ADDRESSMODE;
  t.anisotropicFilteringLevel = 16;
  await fillArray(t, size, rgb, { alpha, light });
  return t;
}

/** Sky visibility, roof height around and ground elevation in one half-float texture (see Env.skyMap). */
export async function loadSkyMap(scene: Scene): Promise<RawTexture | null> {
  const got = await mapTable("sky");
  if (!got) return null;
  const { data: out, w, h } = got;
  const t = RawTexture.CreateRGBATexture(out, w, h, scene, false, false, Texture.BILINEAR_SAMPLINGMODE, Constants.TEXTURETYPE_HALF_FLOAT);
  t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
  return t;
}
