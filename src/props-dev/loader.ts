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
import { MeshoptCompression } from "@babylonjs/core/Meshes/Compression/meshoptCompression";
import { MeshoptDecoder } from "meshoptimizer/decoder";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import type { Scene } from "@babylonjs/core/scene";
import { texture } from "../core/net";
import { StreetMirror } from "./streetMirror";

// Files may be packed with meshopt (blender/props/glbpack.py). Babylon wants to fetch the unpacker from its own server; ours is part of the
// bundle, so it finds the global it looks for and the script it loads for it is an empty one.
(globalThis as { MeshoptDecoder?: unknown }).MeshoptDecoder = MeshoptDecoder;
MeshoptCompression.Configuration = { decoder: { url: "data:text/javascript," } };

export interface ManifestEntry {
  family: string; glb: string; /** LOD0 on its own, fetched only near the camera (docs/VARIETY.md) */ near?: string; size: number[]; min: number[]; max: number[];
  lods: { node: string; tris: number; slots: string[]; to?: number }[];
  [extra: string]: unknown;
}
export interface SharedMaterial {
  /** texture, or "#rrggbb" (sRGB) for a plain colour */
  color: string;
  normal?: string; orm?: string; cutoff?: number; twoSided?: boolean;
  /** plain values for a material without `orm` */
  roughness?: number; metallic?: number;
  /** see-through film that keeps its full reflections: window glass, lamp covers */
  alpha?: number;
  /** clear coat: how much (0..1), or a texture with the amount in red and the roughness in green */
  coat?: number | string;
  /** "#rrggbb" it gives off; the game drives the slots in SLOTS (world/props.ts) itself */
  emissive?: string;
  /** reflects the street around it (streetMirror.ts) instead of an empty sky */
  mirror?: boolean;
}
export interface Manifest {
  kinds: Record<string, ManifestEntry>;
  /** kinds whose variants are interchangeable, with how many there are */
  looks?: Record<string, number>;
  /** materials shared by all files, by slot name */
  materials?: Record<string, SharedMaterial>;
}
/** meshes[lod] = one Mesh per material, transform-free, disabled until it gets thin instances */
export interface Prop { entry: ManifestEntry; lods: Mesh[][] }

export async function loadManifest(base: string): Promise<Manifest> {
  return (await fetch(base + "manifest.json", { cache: "no-cache" })).json();
}

const pixels = new WeakMap<Scene, { white: Texture; flat: Texture; orm: Texture }>();
/** Maps of one pixel that change nothing. */
function plain(scene: Scene): { white: Texture; flat: Texture; orm: Texture } {
  const have = pixels.get(scene);
  if (have) return have;
  const px = (r: number, g: number, b: number, srgb: boolean) => {
    const t = RawTexture.CreateRGBATexture(new Uint8Array([r, g, b, 255]), 1, 1, scene, false, false, Texture.NEAREST_SAMPLINGMODE);
    t.gammaSpace = srgb;
    return t;
  };
  const all = { white: px(255, 255, 255, true), flat: px(128, 128, 255, false), orm: px(255, 255, 255, false) };
  pixels.set(scene, all);
  return all;
}

const shared = new WeakMap<Scene, Map<string, PBRMaterial>>();
/** The one material of this slot, if the manifest lists it; made on first use. */
function sharedMaterial(scene: Scene, base: string, manifest: Manifest, slot: string): PBRMaterial | null {
  const d = manifest.materials?.[slot];
  if (!d) return null;
  const all = shared.get(scene) ?? shared.set(scene, new Map()).get(scene)!;
  const have = all.get(slot);
  if (have) return have;
  const m = new PBRMaterial(slot, scene);
  // Said outright, as Babylon's glTF loader does: left open, a mesh whose vertex colours have four channels counts as see-through,
  // and is drawn without writing depth or casting a shadow.
  m.transparencyMode = PBRMaterial.PBRMATERIAL_OPAQUE;
  m.enableSpecularAntiAliasing = true;
  const tex = (url: string, srgb: boolean) => {
    const t = texture(base + url, scene, { invertY: false });
    t.gammaSpace = srgb;
    t.anisotropicFilteringLevel = 8;
    return t;
  };
  // Colour, normal and orm are always there, if need be as one pixel: a material with fewer maps would need a shader of its own, and making one
  // stops the picture for 50 to 200 ms when its first prop comes into view.
  const one = plain(scene);
  if (d.color.startsWith("#")) m.albedoColor = Color3.FromHexString(d.color).toLinearSpace();
  m.albedoTexture = d.color.startsWith("#") ? one.white : tex(d.color, true);
  m.bumpTexture = d.normal ? tex(d.normal, false) : one.flat;
  m.metallic = d.metallic ?? (d.orm ? 1 : 0);
  m.roughness = d.roughness ?? (d.orm ? 1 : 0.8);
  m.metallicTexture = d.orm ? tex(d.orm, false) : one.orm;
  m.useAmbientOcclusionFromMetallicTextureRed = true;
  m.useRoughnessFromMetallicTextureGreen = true;
  m.useRoughnessFromMetallicTextureAlpha = false;
  m.useMetallnessFromMetallicTextureBlue = true;
  if (d.coat !== undefined) {
    const c = m.clearCoat;
    c.isEnabled = true;
    c.intensity = typeof d.coat === "number" ? d.coat : 1;
    c.roughness = typeof d.coat === "number" ? 0.04 : 1;
    if (typeof d.coat === "string") c.texture = tex(d.coat, false); // red and green of the one texture
  }
  if (d.alpha !== undefined) {
    m.alpha = d.alpha;
    m.transparencyMode = PBRMaterial.PBRMATERIAL_ALPHABLEND;
  }
  if (d.emissive) m.emissiveColor = Color3.FromHexString(d.emissive).toLinearSpace();
  if (d.cutoff !== undefined && m.albedoTexture) {
    m.albedoTexture.hasAlpha = true;
    m.transparencyMode = PBRMaterial.PBRMATERIAL_ALPHATEST;
    m.alphaCutOff = d.cutoff;
  }
  if (d.mirror) StreetMirror.for(scene).use(m);
  m.backFaceCulling = !d.twoSided;
  m.twoSidedLighting = !!d.twoSided;
  // same as Babylon's glTF loader in a left-handed scene
  m.invertNormalMapX = !scene.useRightHandedSystem;
  m.invertNormalMapY = scene.useRightHandedSystem;
  all.set(slot, m);
  return m;
}

/** `part`: "far" loads `glb`, "near" loads the LOD0 file of kinds that have one. LODs from the other file come back empty. */
export async function loadProps(scene: Scene, base: string, manifest: Manifest, names: string[], part: "far" | "near" = "far"): Promise<Map<string, Prop>> {
  const out = new Map<string, Prop>();
  const files = new Set(names.map((n) => (part === "near" ? manifest.kinds[n].near! : manifest.kinds[n].glb)));
  const nodes = new Map<string, Mesh[]>();
  await Promise.all([...files].map(async (f) => {
    // Leaves let light through, for which the loader would draw the whole scene once more every frame; only real refraction needs that.
    const r = await fetch(base + f);
    if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`);
    const c = await LoadAssetContainerAsync(new Uint8Array(await r.arrayBuffer()), scene, { rootUrl: base, pluginExtension: ".glb", name: f, pluginOptions: { gltf: { dontUseTransmissionHelper: true } } });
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
      const own = m.material;
      const one = own && sharedMaterial(scene, base, manifest, own.name.replace(/\.\d+$/, ""));
      if (one) m.material = one;
      if (one?.name.startsWith("paint")) StreetMirror.for(scene).watch(m);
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
