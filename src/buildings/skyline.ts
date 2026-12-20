import { heightData } from "../core/squeezed";
import "@babylonjs/core/Engines/Extensions/engine.rawTexture";
import { Constants } from "@babylonjs/core/Engines/constants";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { ToHalfFloat } from "@babylonjs/core/Misc/textureTools";
import type { Scene } from "@babylonjs/core/scene";
import { X0, Z0 } from "../core/extent";
import { Heights } from "../core/heights";

/**
 * What windows mirror (pipeline/buildings_skyline.py): one texel per 2 m over the core, heights above the sea in half floats.
 * R = roof, G = top of a tree crown, B = middle of the crown, A = ground. Without the file the panes mirror the bare sky.
 */
export async function loadSkyline(scene: Scene): Promise<RawTexture | null> {
  const r = await fetch("data/skyline.png");
  if (!r.ok) { console.warn("no skyline map"); return null; }
  const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const w = bmp.width, h = bmp.height, c = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true })!;
  c.drawImage(bmp, 0, 0);
  bmp.close();
  const px = c.getImageData(0, 0, w, h).data;
  const meta = await (await fetch("data/height.json")).json(), data = await heightData(meta.nx);
  const H = new Heights(meta, data, null, 0, 0), out = new Uint16Array(w * h * 4);
  for (let k = 0, o = 0; k < h; k++)
    for (let i = 0; i < w; i++, o += 4) {
      const g = H.at(X0 + (i + 0.5) * 2, Z0 + (k + 0.5) * 2), b = px[o];
      out[o] = ToHalfFloat(g + (b <= 160 ? b / 2.5 : 64 + (b - 160) * 2));
      out[o + 1] = ToHalfFloat(g + px[o + 1] / 8);
      out[o + 2] = ToHalfFloat(g + px[o + 2] / 8);
      out[o + 3] = ToHalfFloat(g);
    }
  const t = RawTexture.CreateRGBATexture(out, w, h, scene, false, false, Texture.BILINEAR_SAMPLINGMODE, Constants.TEXTURETYPE_HALF_FLOAT);
  t.name = "skyline";
  t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
  return t;
}
