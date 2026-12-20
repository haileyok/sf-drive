import "@babylonjs/core/Engines/Extensions/engine.rawTexture";
import { Constants } from "@babylonjs/core/Engines/constants";
import { RawTexture2DArray } from "@babylonjs/core/Materials/Textures/rawTexture2DArray";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { ToHalfFloat } from "@babylonjs/core/Misc/textureTools";
import type { Scene } from "@babylonjs/core/scene";
import { X0, X1, Z0, Z1 } from "./extent";
import type { Heights } from "./heights";
import { loading } from "./progress";

/** `small`: the same pictures with 1024 pixels a side in a folder of their own (tools/small_textures.py), a quarter of the download. */
const small = (url: string) => url.replace(/([^/]+)$/, "1k/$1");
async function pixels(url: string, size: number, light: boolean): Promise<Uint8ClampedArray> {
  let r = light ? await fetch(small(url)) : null;
  if (!r?.ok || !r.headers.get("content-type")?.startsWith("image/")) r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const c = new OffscreenCanvas(size, size);
  const g = c.getContext("2d", { willReadFrequently: true })!;
  g.drawImage(bmp, 0, 0, size, size);
  bmp.close();
  loading.textures.have++;
  return g.getImageData(0, 0, size, size).data;
}

/**
 * Loads layers into one texture array. With `alpha`, the red channel of a second image becomes the alpha channel.
 * Every layer goes to the GPU by itself: one upload of hundreds of megabytes keeps the driver busy for everybody.
 */
export async function loadArray(scene: Scene, name: string, size: number, rgb: string[], alpha?: string[], light = false): Promise<RawTexture2DArray> {
  loading.textures.want += rgb.length + (alpha?.length ?? 0);
  const t = new RawTexture2DArray(null, size, size, rgb.length, Constants.TEXTUREFORMAT_RGBA, scene, false, false, Texture.TRILINEAR_SAMPLINGMODE);
  t.name = name;
  const engine = scene.getEngine() as unknown as { _gl: WebGL2RenderingContext; _bindTextureDirectly(target: number, t: unknown, a?: boolean, b?: boolean): void; _unpackFlipY(v: boolean): void };
  const gl = engine._gl, tex = t.getInternalTexture()!, levels = Math.floor(Math.log2(size)) + 1;
  const bind = () => { engine._bindTextureDirectly(gl.TEXTURE_2D_ARRAY, tex, true, true); engine._unpackFlipY(false); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4); };
  bind();
  for (let l = 0; l < levels; l++) gl.texImage3D(gl.TEXTURE_2D_ARRAY, l, gl.RGBA8, size >> l || 1, size >> l || 1, rgb.length, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  for (let i = 0; i < rgb.length; i += 4)
    await Promise.all(rgb.slice(i, i + 4).map(async (url, k) => {
      const [c, a] = await Promise.all([pixels(url, size, light), alpha ? pixels(alpha[i + k], size, light) : null]);
      if (a) for (let q = 3; q < c.length; q += 4) c[q] = a[q - 3];
      bind();
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, i + k, size, size, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(c.buffer));
    }));
  bind();
  gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
  tex.generateMipMaps = true;
  t.updateSamplingMode(Texture.TRILINEAR_SAMPLINGMODE);
  t.wrapU = t.wrapV = Texture.WRAP_ADDRESSMODE;
  t.anisotropicFilteringLevel = 16;
  return t;
}

/** Sky visibility, roof height around and ground elevation in one half-float texture (see Env.skyMap). */
export async function loadSkyMap(scene: Scene, heights: Heights, w = (X1 - X0) / 2, h = (Z1 - Z0) / 2): Promise<RawTexture | null> {
  const r = await fetch("data/skyvis.bin");
  if (!r.ok) return null;
  const b = new Uint8Array(await r.arrayBuffer());
  if (b.length !== w * h * 2) return null;
  const vis = new Uint16Array(256), up = new Uint16Array(256);
  for (let i = 0; i < 256; i++) { vis[i] = ToHalfFloat(i / 255); up[i] = ToHalfFloat(i); }
  const out = new Uint16Array(w * h * 4);
  for (let k = 0, o = 0; k < h; k++)
    for (let i = 0; i < w; i++, o++) {
      out[o * 4] = vis[b[o * 2]];
      out[o * 4 + 1] = up[b[o * 2 + 1]];
      out[o * 4 + 2] = ToHalfFloat(heights.at(X0 + (i + 0.5) * 2, Z0 + (k + 0.5) * 2));
    }
  const t = RawTexture.CreateRGBATexture(out, w, h, scene, false, false, Texture.BILINEAR_SAMPLINGMODE, Constants.TEXTURETYPE_HALF_FLOAT);
  t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
  return t;
}
