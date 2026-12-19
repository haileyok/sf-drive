// Reference loader for the models of blender/props and blender/landmarks.
//
// manifest.json: { kinds: { "<kind>" or "<kind>.v<n>": { glb, family, lods: [{node, tris, slots}], size, min, max } } }
// A GLB holds many kinds (a family shares one texture atlas). Every LOD is one node, named "<kind>.v<n>.l<k>".
//
// Babylon's glTF loader puts a __root__ node (180 degree turn + z mirror) above everything in a left-handed scene.
// Thin instances need geometry without it, so every primitive's world matrix is baked into its vertices, which also
// turns the winding round; after that the mesh is in the game's frame (y up, +z front, metres) and an instance matrix is
// simply Matrix.Compose(scale, RotationYawPitchRoll(heading, pitch, roll), position).
import "@babylonjs/loaders/glTF/2.0";
import { LoadAssetContainerAsync } from "@babylonjs/core/Loading/sceneLoader";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import type { Scene } from "@babylonjs/core/scene";

export interface ManifestEntry {
  family: string; glb: string; size: number[]; min: number[]; max: number[];
  lods: { node: string; tris: number; slots: string[]; to?: number }[];
  [extra: string]: unknown;
}
export interface Manifest { kinds: Record<string, ManifestEntry> }
/** meshes[lod] = one Mesh per material, transform-free, disabled until it gets thin instances */
export interface Prop { entry: ManifestEntry; lods: Mesh[][] }

export async function loadManifest(base: string): Promise<Manifest> {
  return (await fetch(base + "manifest.json", { cache: "no-cache" })).json();
}

export async function loadProps(scene: Scene, base: string, manifest: Manifest, names: string[]): Promise<Map<string, Prop>> {
  const out = new Map<string, Prop>();
  const files = new Set(names.map((n) => manifest.kinds[n].glb));
  const nodes = new Map<string, Mesh[]>();
  await Promise.all([...files].map(async (f) => {
    const c = await LoadAssetContainerAsync(base + f, scene);
    const wanted = new Set(names.flatMap((n) => manifest.kinds[n].lods.map((l) => l.node)));
    for (const m of c.meshes) {
      if (!(m instanceof Mesh) || m.getTotalVertices() === 0) continue;
      const node = m.name.replace(/_primitive\d+$/, "");
      if (!wanted.has(node)) continue;
      const w = m.computeWorldMatrix(true).clone();
      m.parent = null;
      m.rotationQuaternion = null;
      m.position.setAll(0); m.rotation.setAll(0); m.scaling.setAll(1);
      // Work on copies: meshes with equal data can share one buffer in the GLB, and baking in place would turn it twice.
      const vd = VertexData.ExtractFromMesh(m, true, true);
      vd.transform(w);
      vd.applyToMesh(m, false);
      m.computeWorldMatrix(true);
      m.setEnabled(false); // enable it with its first thin instance, or it draws once at the origin
      (nodes.get(node) ?? nodes.set(node, []).get(node)!).push(m);
    }
    c.addAllToScene();
    for (const m of [...c.meshes]) if (![...nodes.values()].some((l) => l.includes(m as Mesh))) m.dispose(false, false);
  }));
  for (const n of names) {
    const entry = manifest.kinds[n];
    out.set(n, { entry, lods: entry.lods.map((l) => nodes.get(l.node) ?? []) });
  }
  return out;
}
