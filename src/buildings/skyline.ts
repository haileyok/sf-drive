import { mapTable } from "../core/maps";
import "@babylonjs/core/Engines/Extensions/engine.rawTexture";
import { Constants } from "@babylonjs/core/Engines/constants";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { Scene } from "@babylonjs/core/scene";

/**
 * What windows mirror (pipeline/buildings_skyline.py): one texel per 2 m over the core, heights above the sea in half floats.
 * R = roof, G = top of a tree crown, B = middle of the crown, A = ground. Without the file the panes mirror the bare sky.
 * It is 69 MB on the card: with `turn`, which waits for the next good moment, it goes there in strips of 4 MB and nobody sees a picture held up.
 */
export async function loadSkyline(scene: Scene, turn?: () => Promise<void>): Promise<RawTexture | null> {
  const { data: out, w, h } = await mapTable("skyline");
  const t = RawTexture.CreateRGBATexture(turn ? (null as unknown as Uint16Array) : out, w, h, scene, false, false, Texture.BILINEAR_SAMPLINGMODE, Constants.TEXTURETYPE_HALF_FLOAT);
  t.name = "skyline";
  t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
  const engine = scene.getEngine() as unknown as { updateTextureData(...a: unknown[]): void }, rows = 184;
  if (turn) for (let y = 0; y < h; y += rows) {
    await turn();
    const n = Math.min(rows, h - y);
    engine.updateTextureData(t.getInternalTexture(), out.subarray(y * w * 4, (y + n) * w * 4), 0, y, w, n);
  }
  return t;
}
