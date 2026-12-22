import { mapTable } from "../core/maps";
import { renew } from "../core/net";
import "@babylonjs/core/Engines/Extensions/engine.rawTexture";
import { Constants } from "@babylonjs/core/Engines/constants";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { Scene } from "@babylonjs/core/scene";

/**
 * What windows mirror (pipeline/buildings_skyline.py): one texel per 2 m over the core, heights above the sea in half floats.
 * R = roof, G = top of a tree crown, B = middle of the crown, A = ground. Without the file the panes mirror the bare sky.
 * It is 69 MB on the card and goes there a megabyte at a time.
 */
/** The one that has been loaded, for every material that mirrors the city (mirror.ts). */
export const skyline: { texture: RawTexture | null } = { texture: null };

export async function loadSkyline(scene: Scene): Promise<RawTexture | null> {
  const { data: out, w, h } = await mapTable("skyline");
  const t = RawTexture.CreateRGBATexture(null as unknown as Uint16Array, w, h, scene, false, false, Texture.BILINEAR_SAMPLINGMODE, Constants.TEXTURETYPE_HALF_FLOAT);
  t.name = "skyline";
  t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
  const { RGBA, HALF_FLOAT } = WebGL2RenderingContext;
  await renew(scene, t.getInternalTexture()!, 0, w, h, RGBA, HALF_FLOAT, 4, out);
  skyline.texture = t;
  return t;
}
