import { VertexBuffer, Buffer } from "@babylonjs/core/Buffers/buffer";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Constants } from "@babylonjs/core/Engines/constants";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { Color3 } from "@babylonjs/core/Maths/math.color";
import { Matrix, Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Geometry } from "@babylonjs/core/Meshes/geometry";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { SubMesh } from "@babylonjs/core/Meshes/subMesh";
import type { Scene } from "@babylonjs/core/scene";
import { MoverPlugin, type Movers } from "../core/movers";
import { texture } from "../core/net";
import { loadArray } from "../core/textures";
import { Rig, type BoneInfo } from "./rig";
import { FigurePlugin, type Looks, type Part } from "./shade";

interface Piece { corners: number; triangles: number; p: number; n: number; t: number; uv: number; k: number; b: number; w: number; i: number; low: number[]; high: number[]; blink?: number; smile?: number }
interface Head { bones: BoneInfo[]; meshes: Record<string, Piece>; height: number; hair: number[]; iris: number[] }

const F = VertexBuffer.FLOAT, S = VertexBuffer.SHORT, US = VertexBuffer.UNSIGNED_SHORT, UB = VertexBuffer.UNSIGNED_BYTE;

/** A person: meshes, bones and materials from the files of blender/player/export.py. */
export class Figure {
  readonly meshes: Mesh[] = [];
  readonly rig: Rig;
  readonly looks: Looks;
  readonly height: number;
  /** her place in the world: turn about the vertical and the point between her soles */
  readonly world = new Float32Array(16);
  private readonly place = new Matrix();

  private constructor(private readonly scene: Scene, head: Head, data: ArrayBuffer, at: number, maps: Record<string, BaseTexture>, movers?: Movers) {
    this.rig = new Rig(scene, head.bones, movers);
    this.looks = { hair: head.hair, iris: head.iris, blink: 0, smile: 0, wet: 0 };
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
      g.setIndices(n > 65535 ? new Uint32Array(data, at + m.i, m.triangles * 3) : new Uint16Array(data, at + m.i, m.triangles * 3), n);
      g.applyToMesh(mesh);
      mesh.subMeshes = [];
      new SubMesh(0, 0, n, 0, m.triangles * 3, mesh, undefined, false);
      const r = 0.6, box = new BoundingInfo(new Vector3(-1 - r, -r, -1 - r), new Vector3(1 + r, head.height + r, 1 + r));
      mesh.setBoundingInfo(box);
      mesh.doNotSyncBoundingInfo = false;
      mesh.skeleton = this.rig.skeleton;
      mesh.numBoneInfluencers = 4;
      mesh.isPickable = false;
      mesh.receiveShadows = true;
      mesh.material = this.material(part, Object.fromEntries(Object.entries(of[part]).map(([k, v]) => [k, maps[v]])), !!movers);
      this.meshes.push(mesh);
    }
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

  /** after the pose has been set */
  finish(): void {
    this.rig.skin();
    this.rig.tell(this.world);
  }
}
