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
import { texture } from "../core/net";
import { casterLayers } from "../core/shadowCull";
import { loadArray } from "../core/textures";
import { Rig, type BoneInfo } from "./rig";
import { SHOP_FLOATS } from "./shops";
import { FigurePlugin, type Looks, type Part } from "./shade";

interface Piece { corners: number; triangles: number; p: number; n: number; t: number; uv: number; k: number; b: number; w: number; i: number; low: number[]; high: number[]; blink?: number; smile?: number; coarse?: { triangles: number; i: number }[] }
interface Head { bones: BoneInfo[]; meshes: Record<string, Piece>; shade: { corners: number; triangles: number; p: number; b: number; w: number; i: number }; height: number; hair: number[]; iris: number[] }

const F = VertexBuffer.FLOAT, S = VertexBuffer.SHORT, US = VertexBuffer.UNSIGNED_SHORT, UB = VertexBuffer.UNSIGNED_BYTE;

/** For what only throws a shadow: never drawn, so it needs no program. */
class Bare extends Material {
  override isReadyForSubMesh(): boolean { return true; }
}
/** metres from the camera up to which the full form is drawn, and the middle one */
const NEAR = 3.1, MIDDLE = 10;

/** A person: meshes, bones and materials from the files of blender/player/export.py. */
export class Figure {
  /** all of them, the finest first */
  readonly meshes: Mesh[] = [];
  /** by fineness: 114,000, 40,000 and 10,000 triangles */
  readonly forms: Mesh[][] = [[], [], []];
  /** 5,000 for the maps of the sun */
  private shade!: Mesh;
  private form = -1;
  readonly rig: Rig;
  readonly looks: Looks;
  readonly height: number;
  /** her place in the world: turn about the vertical and the point between her soles */
  readonly world = new Float32Array(16);
  private readonly place = new Matrix();

  private constructor(private readonly scene: Scene, head: Head, data: ArrayBuffer, at: number, private readonly maps: Record<string, BaseTexture>, movers?: Movers) {
    this.rig = new Rig(scene, head.bones, movers);
    this.looks = { hair: head.hair, iris: head.iris, blink: 0, smile: 0, wet: 0, lamp: [0, 9, 0, 0], shops: new Float32Array(SHOP_FLOATS) };
    this.height = head.height;
    const of: Record<Part, Record<string, string>> = {
      skin: { figC: "skin_c", figN: "skin_n", figM: "skin_m" }, eyes: { figC: "eye", figH: "eye_h" }, tear: {}, hair: { figC: "hair" }, cloth: { figC: "cloth_c", figN: "cloth_n", figW: "weave" },
    };
    for (const part of Object.keys(head.meshes) as Part[]) {
      const m = head.meshes[part], mesh = new Mesh(`figure.${part}`, scene), g = new Geometry(`figure.${part}`, scene), e = scene.getEngine(), n = m.corners;
      const put = (kind: string, from: number, type: number, size: number, width: number, normalized: boolean) => {
        const bytes = { [F]: 4, [S]: 2, [US]: 2, [UB]: 1 }[type]! * width, raw = new Uint8Array(data, at + from, n * bytes);
        g.setVerticesBuffer(new VertexBuffer(e, new Buffer(e, raw, false, bytes, false, false, true), kind, { updatable: false, stride: bytes, offset: 0, size, type, normalized, useBytes: true, takeBufferOwnership: true }), n);
      };
      put(VertexBuffer.PositionKind, m.p, F, 3, 3, false);
      put(VertexBuffer.NormalKind, m.n, S, 3, 4, true);
      put("figT", m.t, S, 4, 4, true);
      put("figUv", m.uv, US, 2, 2, true);
      put("fig", m.k, UB, 4, 4, true);
      put(VertexBuffer.MatricesIndicesKind, m.b, UB, 4, 4, false);
      put(VertexBuffer.MatricesWeightsKind, m.w, UB, 4, 4, true);
      if (m.blink !== undefined) put("figBlink", m.blink, F, 3, 3, false);
      if (m.smile !== undefined) put("figSmile", m.smile, F, 3, 3, false);
      if (movers) {
        // the averaging of frames follows each corner with the bone that holds it most
        const b = new Uint8Array(data, at + m.b, n * 4), id = new Float32Array(n);
        for (let i = 0; i < n; i++) id[i] = this.rig.mover(b[i * 4]);
        g.setVerticesBuffer(new VertexBuffer(e, id, "mover", false, false, 1), n);
      }
      const index = (i: number, count: number) => (n > 65535 ? new Uint32Array(data, at + i, count) : new Uint16Array(data, at + i, count));
      const box = () => { const r = 0.35; return new BoundingInfo(new Vector3(-0.6 - r, -r, -0.6 - r), new Vector3(0.6 + r, head.height + r, 0.6 + r)); };
      const ready = (mesh: Mesh, triangles: number) => {
        mesh.subMeshes = [];
        new SubMesh(0, 0, n, 0, triangles * 3, mesh, undefined, false);
        mesh.setBoundingInfo(box());
        mesh.doNotSyncBoundingInfo = false;
        mesh.skeleton = this.rig.skeleton;
        mesh.numBoneInfluencers = 4;
        mesh.isPickable = false;
        mesh.receiveShadows = true;
        this.meshes.push(mesh);
      };
      g.setIndices(index(m.i, m.triangles * 3), n);
      g.applyToMesh(mesh);
      ready(mesh, m.triangles);
      const material = (mesh.material = this.material(part, Object.fromEntries(Object.entries(of[part]).map(([k, v]) => [k, maps[v]])), !!movers));
      this.forms[0].push(mesh);
      // the coarser forms: the same corners, other triangles
      m.coarse?.forEach((c, l) => {
        if (!c.triangles) return;
        const o = new Mesh(`figure.${part}.${l + 1}`, scene), h = new Geometry(`figure.${part}.${l + 1}`, scene);
        for (const b of Object.values(g.getVertexBuffers()!)) h.setVerticesBuffer(b, n);
        h.setIndices(index(c.i, c.triangles * 3), n);
        h.applyToMesh(o);
        ready(o, c.triangles);
        o.material = material;
        this.forms[l + 1].push(o);
      });
      if (part !== "cloth") continue;
      const d = head.shade, o = (this.shade = new Mesh("figure.shade", scene)), h = new Geometry("figure.shade", scene);
      const give = (kind: string, from: number, type: number, size: number, bytes: number, normalized: boolean) => h.setVerticesBuffer(new VertexBuffer(e, new Buffer(e, new Uint8Array(data, at + from, d.corners * bytes), false, bytes, false, false, true), kind, { updatable: false, stride: bytes, offset: 0, size, type, normalized, useBytes: true, takeBufferOwnership: true }), d.corners);
      give(VertexBuffer.PositionKind, d.p, F, 3, 12, false);
      give(VertexBuffer.MatricesIndicesKind, d.b, UB, 4, 4, false);
      give(VertexBuffer.MatricesWeightsKind, d.w, UB, 4, 4, true);
      h.setIndices(new Uint16Array(data, at + d.i, d.triangles * 3), d.corners);
      h.applyToMesh(o);
      o.subMeshes = [];
      new SubMesh(0, 0, d.corners, 0, d.triangles * 3, o, undefined, false);
      o.setBoundingInfo(box()); o.doNotSyncBoundingInfo = false; o.skeleton = this.rig.skeleton; o.numBoneInfluencers = 4; o.isPickable = false;
      o.material = new Bare("figure.shade", scene); o.material.backFaceCulling = false;
      o.layerMask = 0;
      this.meshes.push(o);
    }
    this.level(0);
    this.put(0, 0, 0, 0);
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

  /** Files of `name` in `base`; `size`: side of the largest picture. */
  static async load(scene: Scene, base: string, name: string, movers?: Movers): Promise<Figure> {
    const r = await fetch(`${base}${name}.bin`);
    if (!r.ok) throw new Error(`${r.url}: ${r.status}`);
    const pic = (f: string, o = {}) => {
      const t = texture(`${base}${f}.webp`, scene, { samplingMode: Texture.TRILINEAR_SAMPLINGMODE, ...o });
      t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
      t.anisotropicFilteringLevel = 8;
      return t;
    };
    const maps: Record<string, BaseTexture> = {};
    for (const k of ["skin_c", "skin_n", "skin_m", "eye", "eye_h", "cloth_c", "cloth_n"]) maps[k] = pic(`${name}_${k}`);
    maps.hair = pic("hair");
    const [data, weave] = await Promise.all([r.arrayBuffer(), loadArray(scene, "weave", 512, [`${base}weave0.webp`, `${base}weave1.webp`])]);
    maps.weave = weave;
    const size = new DataView(data).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, size))) as Head;
    return new Figure(scene, head, data, 4 + size, maps, movers);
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
    const now = this.form, l = d < NEAR + (now === 0 ? 0.15 : 0) ? 0 : d < MIDDLE + (now === 1 ? 0.6 : 0) ? 1 : 2;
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
