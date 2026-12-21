// Many meshes, one for Babylon.
//
// Every mesh it draws costs Babylon a list of questions: is the shader the right one, is it in the picture, which lights, how far away, which buffers and
// textures. Without a compiler in the browser (the player's Mac) that is a tenth of a millisecond for each of some 150 forms of cars, lamps, signs and
// trees in the picture and in each of the sun's maps, and nearly all of them have the same few materials. Here one mesh, the leader, stands in the scene
// for all of a material: Babylon binds the material for it once, and then each form is two calls to the graphics card: its buffers, and how often.
//
// The forms are meshes with thin instances; they keep their buffers, but aren't in the scene. Shaders, textures and vertices are the same as without this.
//
// Materials that differ in nothing but their pictures and a few numbers (the leaves of all trees) go one step further: they share a leader too, whose own
// pictures are one pixel each, and every form puts on what is its own (Look): two or three textures, where a whole material takes a hundred calls.
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { DataBuffer } from "@babylonjs/core/Buffers/dataBuffer";
import { Buffer, VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Effect } from "@babylonjs/core/Materials/effect";
import type { Material } from "@babylonjs/core/Materials/material";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { SubMesh } from "@babylonjs/core/Meshes/subMesh";
import type { Scene } from "@babylonjs/core/scene";
import { type Choosy, pieces, view } from "../core/view";
import { StreetMirror } from "./streetMirror";

/** What is a material's own among those that share a leader. */
export abstract class Look {
  private static made = 0;
  readonly id = Look.made++;
  /** the nearest level among its forms in the picture */
  first = 0;
  private there = false;
  /**
   * `lead`: the material that Babylon binds for all of them; `name`: what the leader is called; `maps`: its own pictures by sampler;
   * `cut`: the one that cuts its outline out of the shadow; `far`: in the mirror from any distance; `fore`: the material that draws nothing but their depth, earlier on,
   * so that only what shows gets its light worked out (`lead` then has to draw where the depth is the same).
   */
  constructor(readonly lead: Material, readonly name: string, private readonly maps: readonly [string, BaseTexture][], private readonly cut: BaseTexture | null, readonly far = false, readonly fore: Material | null = null) {}
  /** Are its pictures there? Its forms aren't drawn before. */
  ready(): boolean { return (this.there ||= this.maps.every(([, t]) => t.isReady())); }
  /** Puts them on, for the picture, for its depth alone or for a shadow map. */
  wear(effect: Effect, shadow: boolean, fore = false): void {
    if (fore) {
      effect.setTexture("albedoSampler", this.cut);
      this.numbers(effect);
    } else if (!shadow) {
      for (const [sampler, t] of this.maps) effect.setTexture(sampler, t);
      this.numbers(effect);
    } else if (this.cut) effect.setTexture("diffuseSampler", this.cut);
  }
  /** Its own numbers, uniforms outside of the material's block. */
  protected abstract numbers(effect: Effect): void;
}
/** The looks of those materials that have one. */
export const looks = new WeakMap<Material, Look>();

/** What all meshes of one form have in common: how many of its instances each pass wants. They are sorted so that every pass takes the first n. */
export interface Troop {
  /** level of detail, 0 to 3: what is near is drawn first; see-through things last */
  l: number;
  /** instances in the picture, in each of the sun's four maps, and in the mirror for the cars (if one of them stands near it) */
  picture: number;
  maps: ArrayLike<number>;
  mirror: number;
  /** their places, 16 numbers each */
  matrix: Float32Array;
  /** the box round all of them */
  x0: number; y0: number; z0: number; x1: number; y1: number; z1: number;
}
/** A mesh in a gang. */
export interface Hand {
  readonly mesh: Mesh;
  readonly troop: Troop;
  readonly gang: Gang;
  readonly look: Look | null;
  /** throws a shadow (into those maps where its troop has a number) */
  readonly casts: boolean;
  /** value of the uniform `treeBand` (trees.ts), if its material has one */
  band: Float32Array | null;
  /** its buffers as the graphics card knows them, one set per shader; empty this after giving the mesh a new buffer */
  readonly bound: Map<Effect, WebGLVertexArrayObject>;
}

interface Inner { _gl: WebGL2RenderingContext | undefined; _uintIndicesCurrentlySet: boolean; _reportDrawCall(n?: number): void; bindVertexArrayObject(v: WebGLVertexArrayObject, i: DataBuffer | null): void }
interface Shape { _bind(e: Effect, i?: DataBuffer | null): void; _vertexArrayObjects: Record<string, WebGLVertexArrayObject> | null; getIndexBuffer(): DataBuffer | null }
type Leader = Mesh & { _renderWithThinInstances(sub: SubMesh, fill: number, effect: Effect, engine: AbstractEngine): void; _thinInstanceDataStorage: { instancesCount: number } };

const PICTURE = 0, MAP = 1, MIRROR = 5, NEAR = 42 * 42, NEAR_LAMP = 80 * 80;

/** All meshes of one material with the same kinds of vertex data. */
export class Gang implements Choosy {
  readonly leader: Mesh;
  /** draws the same things' depth before */
  private readonly fore: Mesh | null = null;
  /** who has something to draw: in the picture, in the sun's four maps, in the mirror */
  private readonly lists: Hand[][] = [[], [], [], [], [], []];
  /** those of the list that the pass being drawn sees; the picture takes all */
  private readonly now: Hand[] = [];
  private casts = false;
  private on = false;
  private known = false;
  /** some of its meshes throw a shadow */
  private dark = false;
  private readonly lamp: boolean;
  private turn = -1;
  private readonly close = new Map<Troop, boolean>();
  private readonly box = new BoundingInfo(new Vector3(), new Vector3());
  private readonly lo = new Vector3();
  private readonly hi = new Vector3();
  drawn = 0;

  constructor(private readonly scene: Scene, like: Mesh, extra: readonly string[], private readonly shadows: CascadedShadowGenerator | null, private readonly look: Look | null) {
    const mat = look?.lead ?? like.material!, L = (this.leader = this.lead(look?.name ?? `${/^(tree|palm)_/.test(like.name) ? like.name.replace(/\..*/, "") : "props"} ${mat.name} all`, mat, like, extra));
    this.lamp = /^props lamp_glow/.test(L.name);
    if (look?.fore) pieces.set((this.fore = this.lead(`${look.name} fore`, look.fore, like, extra, true)), this);
    pieces.set(L, this);
  }
  /** The mesh that Babylon knows. */
  private lead(name: string, mat: Material, like: Mesh, extra: readonly string[], fore = false): Mesh {
    const { scene, look } = this, L = new Mesh(name, scene) as Leader;
    // vertices nobody draws; which kinds there are decides about the shader
    const engine = scene.getEngine(), none = new Buffer(engine, new Uint8Array(192), false, 0, false, false, true);
    for (const [kind, b] of Object.entries(like.geometry!.getVertexBuffers()!)) if (!/^world\d$/.test(kind)) L.setVerticesBuffer(new VertexBuffer(engine, none, kind, false, false, 64, b.getIsInstanced(), 0, b.getSize(), b.type, b.normalized, true, 1), false, 3);
    for (const kind of extra) if (!L.isVerticesDataPresent(kind)) L.setVerticesBuffer(new VertexBuffer(engine, none, kind, false, false, 64, true, 0, 4, undefined, false, true, 1), false);
    L.setIndices(new Uint16Array([0, 1, 2]), 3);
    L.material = mat;
    L.useVertexColors = like.useVertexColors;
    L.hasVertexAlpha = like.hasVertexAlpha;
    L.sideOrientation = like.sideOrientation;
    L.receiveShadows = like.receiveShadows;
    L.isPickable = false;
    L.doNotSyncBoundingInfo = true;
    L.alwaysSelectAsActiveMesh = true;                         // Babylon asks nothing: `pick` says
    L.freezeWorldMatrix();
    L._thinInstanceDataStorage.instancesCount = 1;             // or it would take this for a plain mesh
    L._renderWithThinInstances = (_sub, _fill, effect, e) => this.draw(e, effect, fore);
    if (look) { const ready = L.isReady.bind(L); L.isReady = (all, force) => ready(all, force) && this.lists.every((l) => l.every((h) => h.look!.ready())); } // the loading screen waits for the pictures of all
    L.setBoundingInfo(this.box);
    L.setEnabled(false);
    return L;
  }

  /** Before a round. */
  clear(): void {
    for (const l of this.lists) l.length = 0;
  }
  /** This mesh has something to draw until the next round. */
  add(h: Hand): void {
    const t = h.troop, L = this.lists;
    if (t.picture) L[PICTURE].push(h);
    if (t.mirror) L[MIRROR].push(h);
    if (!h.casts) return;
    for (let i = 0; i < 4; i++) if (t.maps[i]) L[MAP + i].push(h);
    if (this.casts) return;
    this.casts = true;
    this.shadows?.addShadowCaster(this.leader, false);
  }
  /** After a round. */
  sort(): void {
    const L = this.lists, on = L.some((l) => l.length > 0), P = L[PICTURE], back = this.leader.material!.needAlphaBlending() ? -1 : 1;
    if (this.look) for (const l of L) l.sort(alike);
    if (P.length) {
      if (this.look && back > 0) {                             // each look once, that with the nearest forms first
        for (const h of P) h.look!.first = 9;
        for (const h of P) h.look!.first = Math.min(h.look!.first, h.troop.l);
        P.sort((a, b) => a.look!.first - b.look!.first || a.look!.id - b.look!.id || a.troop.l - b.troop.l);
      } else P.sort((a, b) => (a.troop.l - b.troop.l) * back);
      let x0 = 1e9, y0 = 1e9, z0 = 1e9, x1 = -1e9, y1 = -1e9, z1 = -1e9;
      for (const { troop: t } of P) { x0 = Math.min(x0, t.x0); y0 = Math.min(y0, t.y0); z0 = Math.min(z0, t.z0); x1 = Math.max(x1, t.x1); y1 = Math.max(y1, t.y1); z1 = Math.max(z1, t.z1); }
      this.box.reConstruct(this.lo.set(x0, y0, z0), this.hi.set(x1, y1, z1));
    }
    if (on !== this.on) { this.leader.setEnabled((this.on = on)); this.fore?.setEnabled(on); }
  }
  /** One of its meshes throws a shadow: that takes a program more. */
  shades(): void { if (!this.dark) { this.dark = true; this.known = false; } }
  /** Has the graphics card make its programs before anything of it is to be seen; true once they are there. */
  warm(): boolean {
    if (this.known) return true;
    const { leader, fore } = this, m = leader.material!, sub = leader.subMeshes[0], first = !fore || fore.material!.isReadyForSubMesh(fore, fore.subMeshes[0], true), own = m.isReadyForSubMesh(leader, sub, true) && first;
    return (this.known = (!this.dark || !this.shadows || this.shadows.isReady(sub, true, m.needAlphaBlendingForMesh(leader))) && own);
  }

  /** The troops that the pass being drawn sees. */
  pick(): boolean {
    if (view.pass === "picture") return this.lists[PICTURE].length > 0;
    const { now } = this, mirror = view.pass === "mirror", from = this.lists[mirror ? MIRROR : MAP + view.map];
    now.length = 0;
    for (let i = 0; i < from.length; i++) {
      const h = from[i], t = h.troop;
      if (mirror ? this.near(t) : view.sees(t.x0, t.y0, t.z0, t.x1, t.y1, t.z1)) now.push(h);
    }
    return now.length > 0;
  }

  /** Is one of them so near the mirror that its leaves can be told apart? Behind that the flat trees are enough. A lamp shines further. */
  private near(t: Troop): boolean {
    if (this.look?.far) return true;
    if (this.turn !== view.turn) { this.turn = view.turn; this.close.clear(); }
    let yes = this.close.get(t);
    const near = this.lamp ? NEAR_LAMP : NEAR;
    if (yes === undefined) {
      const { x, z } = StreetMirror.for(this.scene).probe.position, M = t.matrix;
      yes = false;
      for (let i = 0, o = 12; i < t.mirror && !yes; i++, o += 16) yes = (M[o] - x) * (M[o] - x) + (M[o + 2] - z) * (M[o + 2] - z) < near;
      this.close.set(t, yes);
    }
    return yes;
  }

  draw(engine: AbstractEngine, effect?: Effect, fore = false): void {
    const e = engine as unknown as Inner & AbstractEngine, gl = e._gl, pass = view.pass, picture = pass === "picture", map = view.map, list = picture ? this.lists[PICTURE] : this.now;
    if (!gl || !effect) return;
    let sum = 0, draws = 0, worn: Look | null = null;
    for (let i = 0; i < list.length; i++) {
      const h = list[i], t = h.troop, n = picture ? t.picture : map >= 0 ? t.maps[map] : t.mirror, sub = h.mesh.subMeshes[0], count = sub.indexCount, look = h.look;
      if (look && look !== worn) {
        if (!look.ready()) continue;
        look.wear(effect, map >= 0, fore);
        worn = look;
      }
      if (h.band && map < 0) effect.setFloat4("treeBand", h.band[0], h.band[1], h.band[2], h.band[3]);
      const shape = h.mesh.geometry as unknown as Shape;
      let vao = h.bound.get(effect);
      if (!vao) {
        shape._bind(effect);
        h.bound.set(effect, (vao = shape._vertexArrayObjects![effect.key]));
      }
      e.bindVertexArrayObject(vao, shape.getIndexBuffer());    // through Babylon, so that it knows what is bound
      if (draws++ === 0) e.drawElementsType(0, 0, count, n);   // sets the states that wait for a draw
      else gl.drawElementsInstanced(gl.TRIANGLES, count, e._uintIndicesCurrentlySet ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, 0, n);
      sum += count * n;
    }
    if (draws > 1) e._reportDrawCall(draws - 1);
    this.scene._activeIndices.addCount(sum, false);
    if (picture && !fore) this.drawn = sum / 3;
  }
}

const alike = (a: Hand, b: Hand): number => a.look!.id - b.look!.id;

/** One buffer on the graphics card with the places of all meshes of a troop. Whoever calls it again for the same meshes empties `bound` of their hands. */
export function placesOf(engine: AbstractEngine, matrix: Float32Array, meshes: readonly Mesh[]): Buffer {
  const b = new Buffer(engine, matrix, true, 16, false, true), rows: VertexBuffer[] = [];
  for (let i = 0; i < 4; i++) rows.push(b.createVertexBuffer(`world${i}`, i * 4, 4));
  for (const mesh of meshes) {
    const store = storeOf(mesh);
    store.matrixBuffer = b;
    store.matrixData = matrix;
    store.matrixBufferSize = matrix.length;
    for (const r of rows) mesh.setVerticesBuffer(r, false);
  }
  return b;
}
export interface Store { instancesCount: number; matrixBuffer: Buffer | null; matrixData: Float32Array | null; matrixBufferSize: number }
/** What Babylon knows about the thin instances of a mesh. */
export const storeOf = (m: Mesh): Store => (m as unknown as { _thinInstanceDataStorage: Store })._thinInstanceDataStorage;

/** The gangs of a scene. */
export class Gangs {
  private readonly all = new Map<string, Gang>();
  private readonly list: Gang[] = [];

  constructor(private readonly scene: Scene, private readonly shadows: CascadedShadowGenerator | null) {}

  /** Takes a mesh out of the scene and into the gang of its material. `extra`: the kinds of instance data it will get. */
  join(mesh: Mesh, troop: Troop, casts: boolean, extra: readonly string[], band: Float32Array | null = null, look: Look | null = looks.get(mesh.material!) ?? null): Hand {
    const kinds = new Set([...Object.keys(mesh.geometry!.getVertexBuffers()!), "world0", "world1", "world2", "world3", ...extra]);
    const key = [(look?.lead ?? mesh.material!).uniqueId, [...kinds].sort().join(), mesh.useVertexColors, mesh.hasVertexAlpha, mesh.sideOrientation, mesh.receiveShadows].join(" ");
    let gang = this.all.get(key);
    if (!gang) {
      this.all.set(key, (gang = new Gang(this.scene, mesh, [...kinds], this.shadows, look)));
      this.list.push(gang);
    }
    if (casts) gang.shades();
    this.scene.removeMesh(mesh);
    return { mesh, troop, gang, look, casts, band, bound: new Map() };
  }
  clear(): void { for (const g of this.list) g.clear(); }
  sort(): void { for (const g of this.list) g.sort(); }
  /** The next gang gets its programs, so that they aren't made when somebody drives up to the first of its things. */
  warm(): void { if (this.list.length) this.list[this.next++ % this.list.length].warm(); }
  private next = 0;
  /** Asks for the programs of all of them; true once they are there. */
  ready(): boolean { let all = true; for (const g of this.list) all = g.warm() && all; return all; }
}
