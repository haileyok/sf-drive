// Reference loader for the models of blender/props and blender/landmarks.
//
// manifest.json: { kinds: { "<kind>" or "<kind>.v<n>": { glb, family, lods: [{node, tris, slots}], size, min, max } } }
// A GLB holds many kinds (a family shares one texture atlas). Every LOD is one node, named "<kind>.v<n>.l<k>".
//
// Babylon's glTF loader puts a __root__ node (180 degree turn + z mirror) above everything in a left-handed scene.
// Thin instances need geometry without it, so every primitive's world matrix is baked into its vertices, which also
// turns the winding round; after that the mesh is in the game's frame (y up, +z front, metres) and an instance matrix is
// simply Matrix.Compose(scale, RotationYawPitchRoll(heading, pitch, roll), position).
// Files whose materials are all in the manifest are read by a worker that does the same (glb.ts); the rest go through Babylon's loader.
import "@babylonjs/loaders/glTF/2.0";
import { LoadAssetContainerAsync } from "@babylonjs/core/Loading/sceneLoader";
import { MeshoptCompression } from "@babylonjs/core/Meshes/Compression/meshoptCompression";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { Material } from "@babylonjs/core/Materials/material";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import type { Scene } from "@babylonjs/core/scene";
import { meshoptAside } from "../core/meshopt";
import { toMesh } from "../core/meshes";
import { TilePool } from "../world/tilePool";
import type { ShadeWish } from "./glb";
import { shadeMesh, shadeOnly } from "./shade";
import { soft, type SoftIndex } from "./soft";
import { StreetMirror } from "./streetMirror";
import { treeShadow } from "./trees";

// Files may be packed with meshopt (blender/props/glbpack.py). Babylon wants to fetch the unpacker from its own server; ours is part of the
// bundle, so it finds the global it looks for and the script it loads for it is an empty one.
MeshoptCompression.Configuration = { decoder: { url: "data:text/javascript," } };

export interface ManifestEntry {
  family: string; glb: string; /** LOD0 on its own, fetched only near the camera (docs/VARIETY.md) */ near?: string;
  /** instead of `glb`: LOD1 on its own, which may come later, and the coarser ones (blender/props/bundle.py) */ mid?: string; light?: string; size: number[]; min: number[]; max: number[];
  lods: { node: string; tris: number; slots: string[]; to?: number }[];
  /** how many of those that fall on this look keep it, 0 to 1 */ share?: number;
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
  /** small copies of all pictures (soft.ts) */
  soft?: SoftIndex;
}
/** meshes[lod] = one Mesh per material, transform-free, disabled until it gets thin instances. `shade`: those asked for that only throw a shadow. */
export interface Prop { entry: ManifestEntry; lods: Mesh[][]; shade: (Mesh | null)[] }

/** Street, traffic and landmarks read the same lists: one request for all. Nobody writes into them. */
const lists = new Map<string, Promise<unknown>>();
function list<T>(url: string, how?: RequestInit): Promise<T> {
  let l = lists.get(url);
  if (!l) lists.set(url, (l = fetch(url, how).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${url}: HTTP ${r.status}`))))));
  return l as Promise<T>;
}
export const loadManifest = (base: string): Promise<Manifest> => list(base + "manifest.json", { cache: "no-cache" });

/** Smaller portions of the same forms and small copies of the same pictures: what a street needs comes first and takes a third of the bytes. blender/props/first.py makes
 *  them and this list, under a new name each time. */
const FIRST_FILES = "first.e0a8bc41.json";
interface First { kinds: Record<string, { was: string; glb?: string; light?: string; mid?: string; near?: string }>; soft: SoftIndex }
/** The manifest with those files in place of its own, wherever a kind still is what it was when they were made. */
export async function withFirst(base: string, all: Promise<Manifest>): Promise<Manifest> {
  const first = /[?&]nofirst\b/.test(location.search) ? null : list<First>(base + FIRST_FILES).catch((e: Error) => { console.error(`${e.message}. The files of manifest.json stay.`); return null; });
  const [m, f] = await Promise.all([all, first]);
  if (!f) return m;
  const kinds = { ...m.kinds };
  for (const [key, { was, ...files }] of Object.entries(f.kinds)) {
    const e = kinds[key];
    if (e && was === [e.glb, e.near ?? "", e.light ?? "", ...e.lods.map((l) => l.tris)].join("|")) kinds[key] = { ...e, ...files };
  }
  return { ...m, kinds, soft: f.soft };
}

/** The file with the forms that everything needs. */
export const farFile = (e: ManifestEntry): string => e.light ?? e.glb;

const pixels = new WeakMap<Scene, { white: Texture; cut: Texture; flat: Texture; orm: Texture }>();
/** Maps of one pixel that change nothing. */
function plain(scene: Scene): { white: Texture; cut: Texture; flat: Texture; orm: Texture } {
  const have = pixels.get(scene);
  if (have) return have;
  const px = (r: number, g: number, b: number, srgb: boolean) => {
    const t = RawTexture.CreateRGBATexture(new Uint8Array([r, g, b, 255]), 1, 1, scene, false, false, Texture.NEAREST_SAMPLINGMODE);
    t.gammaSpace = srgb;
    return t;
  };
  const all = { white: px(255, 255, 255, true), cut: px(255, 255, 255, true), flat: px(128, 128, 255, false), orm: px(255, 255, 255, false) };
  pixels.set(scene, all);
  return all;
}

const shared = new WeakMap<Scene, Map<string, PBRMaterial>>();
/** The one material of this slot, if the manifest lists it; made on first use. */
export function slotMaterial(scene: Scene, base: string, manifest: Manifest, slot: string): PBRMaterial | null {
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
    const t = soft(base, url, scene);
    t.gammaSpace = srgb;
    t.anisotropicFilteringLevel = 8;
    return t;
  };
  // Colour, normal and orm are always there, if need be as one pixel: a material with fewer maps would need a shader of its own, and making one
  // stops the picture for 50 to 200 ms when its first prop comes into view.
  const one = plain(scene);
  if (d.color.startsWith("#")) m.albedoColor = Color3.FromHexString(d.color).toLinearSpace();
  m.albedoTexture = d.color.startsWith("#") ? (d.cutoff === undefined ? one.white : one.cut) : tex(d.color, true);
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
  if (d.mirror && d.alpha !== undefined) m.indexOfRefraction = 1.79; // a sheet of glass throws light back twice, in front and behind: 8 %, not 4
  m.backFaceCulling = !d.twoSided;
  m.twoSidedLighting = !!d.twoSided;
  // same as Babylon's glTF loader in a left-handed scene
  m.invertNormalMapX = !scene.useRightHandedSystem;
  m.invertNormalMapY = scene.useRightHandedSystem;
  all.set(slot, m);
  return m;
}

let pool: TilePool | null = null;
let sent = 0, frame: Promise<void> | null = null;
/** Before a mesh of `n` bytes goes to the graphics card: all files together get a megabyte or so per frame, more while the loading screen is there. */
async function turn(n: number): Promise<void> {
  const next = () => (frame ??= new Promise((r) => requestAnimationFrame(() => { sent = 0; frame = null; r(); })));
  while (sent && sent + n > Math.min(TilePool.room, 50) * 0.24e6 && !document.hidden) await next();
  sent += n;
  void next();
}

/** One file, unpacked by a worker (glb.ts). */
async function fromWorker(scene: Scene, base: string, manifest: Manifest, file: string, wanted: Set<string>, shades: ShadeWish[], put: (node: string, m: Mesh) => void, urgent = false): Promise<void> {
  pool ??= new TilePool(3, true); // the cars are waited for before there is a first frame
  const got = await pool.request({ type: "props", url: base + file, nodes: [...wanted], shades }, () => (urgent ? 0 : 1));
  if (!got) throw new Error(`${file} could not be read`);
  for (const d of got) {
    await turn(d.index.byteLength + (d.packed?.bytes.byteLength ?? 0));
    const m = toMesh(d.name, d, scene);
    if (d.material !== "shade") {
      const mat = (m.material = slotMaterial(scene, base, manifest, d.material)!);
      m.sideOrientation = Material.ClockWiseSideOrientation;      // as Babylon's loader says for a left-handed scene
      m.hasVertexAlpha = d.attributes.color?.size === 4;
      if (mat.name.startsWith("paint")) StreetMirror.for(scene).watch(m);
    }
    m.setEnabled(false); // enable it with its first thin instance, or it draws once at the origin
    put(d.name.replace(/_primitive\d+$/, ""), m);
  }
}

/** One file through Babylon's own loader: those with materials of their own. */
async function fromBabylon(scene: Scene, base: string, manifest: Manifest, file: string, wanted: Set<string>, put: (node: string, m: Mesh) => void): Promise<void> {
  const r = await fetch(base + file);
  if (!r.ok) throw new Error(`${file}: HTTP ${r.status}`);
  (globalThis as { MeshoptDecoder?: unknown }).MeshoptDecoder ??= meshoptAside();
  // Leaves let light through, for which the loader would draw the whole scene once more every frame; only real refraction needs that.
  const c = await LoadAssetContainerAsync(new Uint8Array(await r.arrayBuffer()), scene, { rootUrl: base, pluginExtension: ".glb", name: file, pluginOptions: { gltf: { dontUseTransmissionHelper: true } } });
  const taken = new Set<unknown>();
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
    const own = m.material, one = own && slotMaterial(scene, base, manifest, own.name.replace(/\.\d+$/, ""));
    if (one) m.material = one;
    if (one?.name.startsWith("paint")) StreetMirror.for(scene).watch(m);
    m.setEnabled(false);
    taken.add(m);
    put(node, m);
  }
  c.addAllToScene();
  for (const m of [...c.meshes]) if (!taken.has(m)) m.dispose(false, false);
}

/**
 * `part`: "far" loads `glb` (or `light`), "mid" and "near" the files of LOD1 and LOD0 of kinds that have them. LODs from other files come back empty.
 * `urgent`: before all others that wait.
 * `shades`: which meshes a kind needs that only throw its shadow; they come back in `shade`, in the same order, null where one can't be made.
 */
export async function loadProps(scene: Scene, base: string, manifest: Manifest, names: string[], part: "far" | "mid" | "near" = "far", shades: (name: string) => ShadeWish[] = () => [], urgent = false): Promise<Map<string, Prop>> {
  const out = new Map<string, Prop>(), nodes = new Map<string, Mesh[]>(), files = new Map<string, string[]>();
  for (const n of names) { const e = manifest.kinds[n], f = part === "far" ? farFile(e) : e[part]!; (files.get(f) ?? files.set(f, []).get(f)!).push(n); }
  const put = (node: string, m: Mesh) => void (nodes.get(node) ?? nodes.set(node, []).get(node)!).push(m);
  await Promise.all([...files].map(([f, kinds]) => {
    const lods = kinds.flatMap((n) => manifest.kinds[n].lods), wanted = new Set(lods.map((l) => l.node));
    return lods.every((l) => l.slots.every((s) => manifest.materials?.[s])) ? fromWorker(scene, base, manifest, f, wanted, kinds.flatMap(shades), put, urgent) : fromBabylon(scene, base, manifest, f, wanted, put);
  }));
  for (const n of names) {
    const entry = manifest.kinds[n], lods = entry.lods.map((l) => nodes.get(l.node) ?? []);
    const shade = shades(n).map((w) => {
      const made = nodes.get(w.name)?.[0];
      if (made) return shadeOnly(scene, made, "tree" in w ? (nodes.get(w.tree)?.[0]?.material ?? null) : null);
      if ("tree" in w) return treeShadow(nodes.get(w.tree) ?? []); // the file came through Babylon's loader
      const parts = w.parts.flatMap(({ node, at }) => (nodes.get(node) ?? []).map((mesh) => ({ mesh, at })));
      return parts.length ? shadeMesh(scene, w.name, parts, w.shrink) : null;
    });
    out.set(n, { entry, lods, shade });
  }
  return out;
}
