import "@babylonjs/core/Engines/Extensions/engine.rawTexture";
import { Constants } from "@babylonjs/core/Engines/constants";
import { RawTexture2DArray } from "@babylonjs/core/Materials/Textures/rawTexture2DArray";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { ToHalfFloat } from "@babylonjs/core/Misc/textureTools";
import type { Scene } from "@babylonjs/core/scene";
import type { Heights } from "./heights";

async function pixels(url: string, size: number): Promise<Uint8ClampedArray> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const c = new OffscreenCanvas(size, size);
  const g = c.getContext("2d", { willReadFrequently: true })!;
  g.drawImage(bmp, 0, 0, size, size);
  bmp.close();
  return g.getImageData(0, 0, size, size).data;
}

/** Loads layers into one texture array. With `alpha`, the red channel of a second image becomes the alpha channel. */
export async function loadArray(scene: Scene, name: string, size: number, rgb: string[], alpha?: string[]): Promise<RawTexture2DArray> {
  const data = new Uint8Array(size * size * 4 * rgb.length);
  await Promise.all(
    rgb.map(async (url, i) => {
      const [c, a] = await Promise.all([pixels(url, size), alpha ? pixels(alpha[i], size) : null]);
      const at = i * size * size * 4;
      data.set(c, at);
      if (a) for (let k = 0; k < size * size; k++) data[at + k * 4 + 3] = a[k * 4];
    }),
  );
  const t = new RawTexture2DArray(data, size, size, rgb.length, Constants.TEXTUREFORMAT_RGBA, scene, true, false, Texture.TRILINEAR_SAMPLINGMODE);
  t.name = name;
  t.wrapU = t.wrapV = Texture.WRAP_ADDRESSMODE;
  t.anisotropicFilteringLevel = 16;
  return t;
}

/** Sky visibility, roof height around and ground elevation in one half-float texture (see Env.skyMap). */
export async function loadSkyMap(scene: Scene, heights: Heights, w = 2432, h = 2432): Promise<RawTexture | null> {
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
      out[o * 4 + 2] = ToHalfFloat(heights.at(-2560 + (i + 0.5) * 2, -2304 + (k + 0.5) * 2));
    }
  const t = RawTexture.CreateRGBATexture(out, w, h, scene, false, false, Texture.BILINEAR_SAMPLINGMODE, Constants.TEXTURETYPE_HALF_FLOAT);
  t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
  return t;
}
