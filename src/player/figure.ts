import { VertexBuffer, Buffer } from "@babylonjs/core/Buffers/buffer";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Constants } from "@babylonjs/core/Engines/constants";
import { Material } from "@babylonjs/core/Materials/material";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Matrix, Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Geometry } from "@babylonjs/core/Meshes/geometry";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { SubMesh } from "@babylonjs/core/Meshes/subMesh";
import type { Scene } from "@babylonjs/core/scene";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { MoverPlugin, type Movers } from "../core/movers";
import { sharper, texture } from "../core/net";
import { casterLayers } from "../core/shadowCull";
import { loadArray } from "../core/textures";
import { inTurns, turning } from "../core/turns";
import { Rig, type BoneInfo } from "./rig";
import { SHOP_FLOATS } from "./shops";
import { FigurePlugin, type Looks, type Part } from "./shade";

/** corners and what they carry: places in the file (blender/player/first.mjs) */
interface Corners { corners: number; p: number; n: number; t: number; uv: number; k: number; b: number; w: number; blink?: number; smile?: number }
interface Piece extends Corners { /** corners of the full form, of which these are the first */ all: number; triangles: number; /** the full form, where there is no coarser one */ i?: number; coarse: { triangles: number; i: number }[] }
interface Head { bones: BoneInfo[]; meshes: Record<string, Piece>; shade: { corners: number; triangles: number; p: number; b: number; w: number; i: number }; step: Record<string, number>; height: number; hair: number[]; iris: number[] }
interface Rest { meshes: Record<string, Corners & { triangles: number; i: number }> }
interface File<T> { head: T; data: ArrayBuffer; at: number }

const F = VertexBuffer.FLOAT, S = VertexBuffer.SHORT, US = VertexBuffer.UNSIGNED_SHORT, UB = VertexBuffer.UNSIGNED_BYTE;

/** what a corner carries: its name in the file and in the program, how it lies on the card */
const KINDS: { key: "p" | "n" | "t" | "uv" | "k" | "b" | "w" | "blink" | "smile"; kind: string; type: number; size: number; width: number; normalized: boolean }[] = [
  { key: "p", kind: VertexBuffer.PositionKind, type: F, size: 3, width: 3, normalized: false },
  { key: "n", kind: VertexBuffer.NormalKind, type: S, size: 3, width: 4, normalized: true },
  { key: "t", kind: "figT", type: S, size: 4, width: 4, normalized: true },
  { key: "uv", kind: "figUv", type: US, size: 2, width: 2, normalized: true },
  { key: "k", kind: "fig", type: UB, size: 4, width: 4, normalized: true },
  { key: "b", kind: VertexBuffer.MatricesIndicesKind, type: UB, size: 4, width: 4, normalized: false },
  { key: "w", kind: VertexBuffer.MatricesWeightsKind, type: UB, size: 4, width: 4, normalized: true },
  { key: "blink", kind: "figBlink", type: F, size: 3, width: 3, normalized: false },
  { key: "smile", kind: "figSmile", type: F, size: 3, width: 3, normalized: false },
];
const BYTES: Record<number, number> = { [F]: 4, [S]: 2, [US]: 2, [UB]: 1 };

/** `n` rows of `w` numbers that lie in the file as differences by columns, low bytes first, in whole numbers of `step`. */
function metres(from: Uint8Array, n: number, w: number, step: number): Float32Array {
  const out = new Float32Array(n * w);
  for (let q = 0, low = 0; q < w; q++, low += 2 * n) for (let i = 0, was = 0, o = q; i < n; i++, o += w) { was = ((was + from[low + i] + (from[low + n + i] << 8)) << 16) >> 16; out[o] = was * step; }
  return out;
}
async function file<T>(url: string): Promise<File<T>> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.url}: ${r.status}`);
  const data = await r.arrayBuffer(), size = new DataView(data).getUint32(0, true);
  return { head: JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, size))) as T, data, at: 4 + size };
}

/** For what only throws a shadow: never drawn, so it needs no program. */
class Bare extends Material {
  override isReadyForSubMesh(): boolean { return true; }
}
/** metres from the camera up to which the full form is drawn, and the middle one */
const NEAR = 3.1, MIDDLE = 10;

/** A person: meshes, bones and materials from the files of blender/player/export.py. */
export class Figure {
  /** all of them */
  readonly meshes: Mesh[] = [];
  /** by fineness: 114,000, 40,000 and 10,000 triangles */
  readonly forms: Mesh[][] = [[], [], []];
  /** 5,000 for the maps of the sun */
  private shade!: Mesh;
  private form = -1;
  /** the full form is on the card */
  private fine = false;
  private readonly materials = {} as Record<Part, PBRMaterial>;
  readonly rig: Rig;
  readonly looks: Looks;
  readonly height: number;
  /** her place in the world: turn about the vertical and the point between her soles */
  readonly world = new Float32Array(16);
  private readonly place = new Matrix();

  private constructor(private readonly scene: Scene, private readonly name: string, private readonly base: string, private readonly first: File<Head>, private readonly maps: Record<string, BaseTexture>, private readonly movers?: Movers) {
    const { head, data, at } = first;
    this.rig = new Rig(scene, head.bones, movers);
    this.looks = { hair: head.hair, iris: head.iris, blink: 0, smile: 0, wet: 0, lamp: [0, 9, 0, 0], shops: new Float32Array(SHOP_FLOATS) };
    this.height = head.height;
    const of: Record<Part, Record<string, string>> = {
      skin: { figC: "skin_c", figN: "skin_n", figM: "skin_m" }, eyes: { figC: "eye", figH: "eye_h" }, tear: {}, hair: { figC: "hair" }, cloth: { figC: "cloth_c", figN: "cloth_n", figW: "weave" },
    };
    const e = scene.getEngine();
    for (const part of Object.keys(head.meshes) as Part[]) {
      const m = head.meshes[part];
      this.materials[part] = this.material(part, Object.fromEntries(Object.entries(of[part]).map(([k, v]) => [k, maps[v]])), !!movers);
      const steps = this.corners([[first, m]], m.corners);
      let s = steps.next(); while (!s.done) s = steps.next();
      const form = (l: number, triangles: number, i: number) => {
        const name = `figure.${part}${l ? `.${l}` : ""}`, o = new Mesh(name, scene), h = new Geometry(name, scene);
        for (const b of s.value as VertexBuffer[]) h.setVerticesBuffer(b, m.corners);
        h.setIndices(new Uint16Array(data, at + i, triangles * 3), m.corners);
        h.applyToMesh(o);
        this.add(o, m.corners, triangles);
        o.material = this.materials[part];
        o.layerMask = 0;
        this.forms[l].push(o);
      };
      m.coarse.forEach((c, l) => { if (c.triangles) form(l + 1, c.triangles, c.i); });
      if (m.i !== undefined) form(0, m.triangles, m.i);
    }
    const d = head.shade, o = (this.shade = new Mesh("figure.shade", scene)), h = new Geometry("figure.shade", scene);
    const give = (kind: string, raw: Uint8Array | Float32Array, type: number, size: number, bytes: number, normalized: boolean) => h.setVerticesBuffer(new VertexBuffer(e, new Buffer(e, raw, false, bytes, false, false, true), kind, { updatable: false, stride: bytes, offset: 0, size, type, normalized, useBytes: true, takeBufferOwnership: true }), d.corners);
    give(VertexBuffer.PositionKind, metres(new Uint8Array(data, at + d.p, d.corners * 6), d.corners, 3, head.step.p), F, 3, 12, false);
    give(VertexBuffer.MatricesIndicesKind, new Uint8Array(data, at + d.b, d.corners * 4), UB, 4, 4, false);
    give(VertexBuffer.MatricesWeightsKind, new Uint8Array(data, at + d.w, d.corners * 4), UB, 4, 4, true);
    h.setIndices(new Uint16Array(data, at + d.i, d.triangles * 3), d.corners);
    h.applyToMesh(o);
    this.add(o, d.corners, d.triangles);
    o.receiveShadows = false;
    o.material = new Bare("figure.shade", scene); o.material.backFaceCulling = false;
    o.layerMask = 0;
    this.level(0);
    this.put(0, 0, 0, 0);
  }

  /** The buffers of corners that lie in these files, one after the other. */
  private *corners(from: [File<unknown>, Corners][], n: number): Generator<void, VertexBuffer[]> {
    const e = this.scene.getEngine(), out: VertexBuffer[] = [], step = this.first.head.step;
    for (const { key, kind, type, size, width, normalized } of KINDS) {
      if (from[0][1][key] === undefined && from.at(-1)![1][key] === undefined) continue;
      const bytes = BYTES[type] * width, all = new Uint8Array(n * bytes);
      let to = 0;
      for (const [f, c] of from) {
        if (!c.corners) continue;
        if (step[key]) { const v = metres(new Uint8Array(f.data, f.at + c[key]!, c.corners * width * 2), c.corners, width, step[key]); all.set(new Uint8Array(v.buffer), to); }
        else all.set(new Uint8Array(f.data, f.at + c[key]!, c.corners * bytes), to);
        to += c.corners * bytes;
      }
      out.push(new VertexBuffer(e, new Buffer(e, all, false, bytes, false, false, true), kind, { updatable: false, stride: bytes, offset: 0, size, type, normalized, useBytes: true, takeBufferOwnership: true }));
      yield;
    }
    if (this.movers) {
      // the averaging of frames follows each corner with the bone that holds it most
      const id = new Float32Array(n);
      let to = 0;
      for (const [f, c] of from) { if (!c.corners) continue; const b = new Uint8Array(f.data, f.at + c.b, c.corners * 4); for (let i = 0; i < c.corners; i++) id[to++] = this.rig.mover(b[i * 4]); }
      out.push(new VertexBuffer(e, id, "mover", false, false, 1));
      yield;
    }
    return out;
  }

  private add(mesh: Mesh, corners: number, triangles: number): void {
    const r = 0.35;
    mesh.subMeshes = [];
    new SubMesh(0, 0, corners, 0, triangles * 3, mesh, undefined, false);
    mesh.setBoundingInfo(new BoundingInfo(new Vector3(-0.6 - r, -r, -0.6 - r), new Vector3(0.6 + r, this.height + r, 0.6 + r)));
    mesh.doNotSyncBoundingInfo = false;
    mesh.skeleton = this.rig.skeleton;
    mesh.numBoneInfluencers = 4;
    mesh.isPickable = false;
    mesh.receiveShadows = true;
    this.meshes.push(mesh);
  }

  /** What only shows from close by: the full form, and the pictures themselves in the place of their small copies. To be called when the first picture can be seen. */
  async finer(): Promise<void> {
    // seen from behind at first: her clothes and hair before her face
    for (const k of ["cloth_n", "hair", "cloth_c"]) await sharper(this.maps[k] as Texture);
    const rest = await file<Rest>(`${this.base}${this.name}_b.bin`), steps = this.whole(rest);
    if (turning()) await inTurns(steps, true); else while (!steps.next().done);
    for (const k of ["skin_n", "skin_c", "skin_m", "eye", "eye_h"]) await sharper(this.maps[k] as Texture);
  }
  private *whole(rest: File<Rest>): Generator<void, void> {
    const made: Mesh[] = [], scene = this.scene;
    for (const part of Object.keys(rest.head.meshes) as Part[]) {
      const a = this.first.head.meshes[part], b = rest.head.meshes[part], n = a.all, mesh = new Mesh(`figure.${part}`, scene), g = new Geometry(`figure.${part}`, scene);
      mesh.layerMask = 0;
      for (const v of yield* this.corners([[this.first, a], [rest, b]], n)) g.setVerticesBuffer(v, n);
      g.setIndices(n > 65535 ? new Uint32Array(rest.data, rest.at + b.i, b.triangles * 3) : new Uint16Array(rest.data, rest.at + b.i, b.triangles * 3), n);
      g.applyToMesh(mesh);
      yield;
      this.add(mesh, n, b.triangles);
      mesh.material = this.materials[part];
      mesh.freezeWorldMatrix(this.place);
      mesh.setEnabled(this.shade.isEnabled(false));
      made.push(mesh);
      yield;
      for (let i = 0; i < 600 && !mesh.isReady(true); i++) yield;          // its program is there already: the coarse forms use the same
    }
    this.forms[0].push(...made);
    this.fine = true;
    this.first.data = new ArrayBuffer(0);
  }

  private material(part: Part, maps: Record<string, BaseTexture>, moves: boolean): PBRMaterial {
    const m = new PBRMaterial(`figure.${part}`, this.scene);
    m.albedoColor = Color3.White();
    m.metallic = 0;
    m.roughness = 0.6;
    m.metallicF0Factor = part === "skin" ? 0.7 : part === "eyes" || part === "tear" ? 0.8 : part === "hair" ? 1 : 0.75;
    m.backFaceCulling = part === "skin" || part === "eyes";
    m.enableSpecularAntiAliasing = part === "skin" || part === "cloth";
    if (part === "tear") {
      // only the shine is added to what lies behind: no order to keep
      m.transparencyMode = PBRMaterial.PBRMATERIAL_ALPHABLEND;
      m.alphaMode = Constants.ALPHA_ADD;
      m.alpha = 0.999;
      m.disableDepthWrite = true;
      m.zOffset = -1;
    }
    new FigurePlugin(m, part, maps, this.looks);
    if (moves && part !== "tear") MoverPlugin.on(m);
    return m;
  }

  /** Files of `name` in `base`: what is enough from three metres on, the rest with `finer`. */
  static async load(scene: Scene, base: string, name: string, movers?: Movers): Promise<Figure> {
    const pic = (f: string) => {
      const small = fetch(`${base}${f}.s.webp`).then((r) => { if (!r.ok) throw new Error(`${r.url}: ${r.status}`); return r.blob(); });
      const t = texture(`${base}${f}.webp`, scene, { samplingMode: Texture.TRILINEAR_SAMPLINGMODE }, small);
      t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
      t.anisotropicFilteringLevel = 8;
      return t;
    };
    const maps: Record<string, BaseTexture> = {};
    for (const k of ["skin_c", "skin_n", "skin_m", "eye", "eye_h", "cloth_c", "cloth_n"]) maps[k] = pic(`${name}_${k}`);
    maps.hair = pic("hair");
    const [first, weave] = await Promise.all([file<Head>(`${base}${name}_a.bin`), loadArray(scene, "weave", 512, [`${base}weave0.webp`, `${base}weave1.webp`])]);
    maps.weave = weave;
    return new Figure(scene, name, base, first, maps, movers);
  }

  /** yaw: 0 looks to +z, positive to +x */
  put(x: number, y: number, z: number, yaw: number): void {
    const c = Math.cos(yaw), s = Math.sin(yaw), w = this.world;
    w.fill(0);
    w[0] = c; w[2] = -s; w[5] = 1; w[8] = s; w[10] = c; w[12] = x; w[13] = y; w[14] = z; w[15] = 1;
    Matrix.FromArrayToRef(w, 0, this.place);
    for (const m of this.meshes) m.freezeWorldMatrix(this.place);
  }

  /** anywhere, tilted too: a row-order matrix without scaling */
  hang(m: Float32Array): void {
    this.world.set(m);
    Matrix.FromArrayToRef(m, 0, this.place);
    for (const e of this.meshes) e.freezeWorldMatrix(this.place);
  }

  /** throws shadows: near by with the middle form in the sharpest map, else with a coarse one */
  casts(shadows: CascadedShadowGenerator): void {
    for (const m of [this.shade, ...this.forms[1]]) shadows.addShadowCaster(m, false);
    this.form = -1; this.level(0);
  }

  /** draws her as fine as she looks from `d` metres away */
  level(d: number): void {
    const now = this.form, l = this.fine && d < NEAR + (now === 0 ? 0.15 : 0) ? 0 : d < MIDDLE + (now === 1 ? 0.6 : 0) ? 1 : 2;
    if (l === now) return;
    this.form = l;
    this.forms.forEach((f, i) => { for (const m of f) m.layerMask = i === l ? 0x0fffffff : 0; });
    casterLayers.set(this.shade, [l === 2, true, true, true]);
    for (const m of this.forms[1]) casterLayers.set(m, [l < 2, false, false, false]);
  }

  /** what keeps her from being drawn for good: a program the browser can't make, a picture that didn't come */
  get trouble(): string {
    for (const m of this.meshes) for (const s of m.subMeshes ?? []) {
      const e = s.effect;
      if (e && !e.isReady() && e.allFallbacksProcessed() && e.getCompilationError()) return `${m.name}: ${e.getCompilationError().slice(0, 300)}`;
    }
    for (const [name, t] of Object.entries(this.maps)) if (t.loadingError) return `${name}: ${t.errorObject?.message ?? "didn't come"}`;
    return "";
  }

  get ready(): boolean { return this.meshes.every((m) => m.isReady(true)); }

  dispose(): void {
    for (const m of this.meshes) m.dispose(false, true);
    for (const t of Object.values(this.maps)) t.dispose();
    this.rig.skeleton.dispose();
  }

  set shown(on: boolean) { for (const m of this.meshes) if (m.isEnabled(false) !== on) m.setEnabled(on); }

  /** after the pose has been set */
  finish(upright = true): void {
    this.rig.skin();
    this.rig.tell(this.world, upright);
  }
}
