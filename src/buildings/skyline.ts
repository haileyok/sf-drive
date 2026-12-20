import { mapTable } from "../core/maps";
import "@babylonjs/core/Engines/Extensions/engine.rawTexture";
import { Constants } from "@babylonjs/core/Engines/constants";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { Scene } from "@babylonjs/core/scene";

/**
 * What windows mirror (pipeline/buildings_skyline.py): one texel per 2 m over the core, heights above the sea in half floats.
 * R = roof, G = top of a tree crown, B = middle of the crown, A = ground. Without the file the panes mirror the bare sky.
 */
export async function loadSkyline(scene: Scene): Promise<RawTexture | null> {
  const { data: out, w, h } = await mapTable("skyline");
  const t = RawTexture.CreateRGBATexture(out, w, h, scene, false, false, Texture.BILINEAR_SAMPLINGMODE, Constants.TEXTURETYPE_HALF_FLOAT);
  t.name = "skyline";
  t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
  return t;
}
