import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { Material } from "@babylonjs/core/Materials/material";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { toMesh } from "../core/meshes";
import { parseSfm } from "../core/sfm";

async function sfm(url: string) {
  const r = await fetch(url);
  if (!r.ok) return [];
  const b = await r.arrayBuffer();
  return b.byteLength > 8 && new DataView(b).getUint32(0, true) === 0x314d4653 ? parseSfm(b).meshes : [];
}

/** Everything beyond the playable core: hills, bay, and plain blocks for the rest of the city. */
export async function loadBackdrop(scene: Scene, water: Material): Promise<Mesh[]> {
  const out: Mesh[] = [];
  const land = new PBRMaterial("backdrop", scene);
  land.metallic = 0;
  land.roughness = 0.95;
  land.specularIntensity = 0.4;
  const [terrain, city] = await Promise.all([sfm("data/backdrop.sfm"), sfm("data/buildings_far.sfm")]);
  if (terrain.length) {
    const t = new Texture("data/backdrop.jpg", scene, false, true, Texture.TRILINEAR_SAMPLINGMODE);
    t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
    t.anisotropicFilteringLevel = 8;
    land.albedoTexture = t;
    land.albedoColor = new Color3(0.62, 0.62, 0.62);
  }
  const blocks = new PBRMaterial("far city", scene);
  blocks.metallic = 0;
  blocks.roughness = 0.9;
  for (const d of terrain) {
    const m = toMesh(`backdrop ${d.name}`, d, scene);
    m.material = d.material === "water" ? water : land;
    out.push(m);
  }
  for (const d of city) {
    const m = toMesh(`far city ${d.name}`, d, scene);
    m.material = blocks;
    m.receiveShadows = true;
    out.push(m);
  }
  for (const m of out) m.freezeWorldMatrix();
  return out;
}
