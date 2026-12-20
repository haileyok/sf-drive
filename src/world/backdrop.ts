import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { Material } from "@babylonjs/core/Materials/material";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import type { Scene } from "@babylonjs/core/scene";
import { toMesh } from "../core/meshes";
import { texture } from "../core/net";
import { inPieces } from "../core/view";
import { TilePool } from "./tilePool";

/** Everything beyond the playable core: hills, bay, and plain blocks for the rest of the city. One mesh each. */
export async function loadBackdrop(scene: Scene, water: Material): Promise<void> {
  const pool = new TilePool(1, true), sfm = (url: string) => pool.request({ type: "sfm", url, join: true }, () => 0).then((m) => m ?? []);
  const land = new PBRMaterial("backdrop", scene);
  land.metallic = 0;
  land.roughness = 0.95;
  land.specularIntensity = 0.4;
  const [terrain, city] = await Promise.all([sfm("data/far_land.sfm"), sfm("data/far_city.sfm")]);
  pool.close();
  if (terrain.length) {
    const t = texture("data/backdrop.jpg", scene);
    t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
    t.anisotropicFilteringLevel = 8;
    land.albedoTexture = t;
    land.albedoColor = new Color3(0.62, 0.62, 0.62);
  }
  const blocks = new PBRMaterial("far city", scene);
  blocks.metallic = 0;
  blocks.roughness = 0.9;
  for (const d of [...terrain, ...city]) {
    const far = d.material === "far_building", m = toMesh(far ? "far city" : `backdrop ${d.name}`, d, scene);
    m.material = far ? blocks : d.material === "water" ? water : land;
    m.receiveShadows = far;
    inPieces(m, d.pieces);
    m.freezeWorldMatrix();
  }
}
