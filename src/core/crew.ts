// Many meshes that stand still, one for Babylon.
//
// Each mesh in the scene costs Babylon the same questions in every frame and every pass (is it on, is the shader right, which lights, which textures), some
// 40 millionths of a second where the browser compiles nothing. The streets, the small things on them and the wires are 350 such meshes with seven
// materials. Here one mesh, the leader, stands in the scene for all of a material: Babylon binds the material for it once, and each member is then its
// place, its buffers and its runs of triangles. (Things that stand about in many copies have their own: props-dev/gang.ts.)
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { DataBuffer } from "@babylonjs/core/Buffers/dataBuffer";
import { Buffer, VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Effect } from "@babylonjs/core/Materials/effect";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { casterLayers } from "./shadowCull";
import { byChoice, type Choosy, drawPieces, type News, phase, pieces, view } from "./view";

interface Inner { _currentEffect: Effect | null; bindVertexArrayObject(v: WebGLVertexArrayObject, i: DataBuffer | null): void }
interface Shape { _bind(e: Effect): void; _vertexArrayObjects: Record<string, WebGLVertexArrayObject> | null; getIndexBuffer(): DataBuffer | null }
interface Member {
  mesh: Mesh;
  casts: boolean;
  /** the ball around it, in the world */
  x: number; y: number; z: number; r: number;
  /** squared metres from the eye when they were sorted last */
  d: number;
}

/** What one pass sees of a crew, and for how long that holds: until the view leaves the room it was chosen in, a member comes, goes or is switched, or there is news. */
interface Seen { list: Member[]; room: number; news: number }

class Crew implements Choosy {
  readonly leader: Mesh;
  private readonly members: Member[] = [];
  /** the picture, the sun's four maps, the mirror */
  private readonly seen: Seen[] = [0, 1, 2, 3, 4, 5].map(() => ({ list: [], room: 0, news: -1 }));
  private readonly phase = phase();
  private readonly raw: boolean;
  private casts = false;
  /** where the eye was when they were sorted last; null: they have to be */
  private sorted: { x: number; z: number } | null = null;
  drawn = 0;

  /** `mirror`: how large, as a share of its distance, something must be to show in the mirror for the cars; 0: nothing of this does */
  constructor(private readonly scene: Scene, name: string, like: Mesh, private readonly mirror: number, private readonly news: News | null) {
    const L = (this.leader = new Mesh(`${name} all`, scene)), engine = scene.getEngine(), none = new Buffer(engine, new Uint8Array(192), false, 0, false, false, true);
    // vertices nobody draws; which kinds there are decides about the shader
    for (const [kind, b] of Object.entries(like.geometry!.getVertexBuffers()!)) L.setVerticesBuffer(new VertexBuffer(engine, none, kind, false, false, 64, false, 0, b.getSize(), b.type, b.normalized, true, 1), false, 3);
    L.setIndices(new Uint16Array([0, 1, 2]), 3);
    L.material = like.material;
    L.useVertexColors = like.useVertexColors;
    L.hasVertexAlpha = like.hasVertexAlpha;
    L.sideOrientation = like.sideOrientation;
    L.receiveShadows = like.receiveShadows;
    L.isPickable = false;
    L.doNotSyncBoundingInfo = true;
    L.alwaysSelectAsActiveMesh = true;                         // Babylon asks nothing: `pick` says
    L.freezeWorldMatrix();
    this.raw = like.material!.getClassName() === "ShaderMaterial";
    byChoice(L, this);
  }

  add(mesh: Mesh, casts: boolean, shadows: CascadedShadowGenerator | null): void {
    const s = mesh.getBoundingInfo().boundingSphere, c = s.centerWorld, m: Member = { mesh, casts, x: c.x, y: c.y, z: c.z, r: s.radiusWorld, d: 0 };
    this.members.push(m);
    this.sorted = null;
    this.again();
    mesh.onEnabledStateChangedObservable.add(() => this.again());
    mesh.onDisposeObservable.addOnce(() => {
      const i = this.members.indexOf(m);
      if (i >= 0) this.members.splice(i, 1);
      for (const { list } of this.seen) { const k = list.indexOf(m); if (k >= 0) list.splice(k, 1); }
    });
    this.scene.removeMesh(mesh);
    if (!casts || this.casts || !shadows) return;
    this.casts = true;
    shadows.addShadowCaster(this.leader, false);
  }

  /** What was chosen doesn't hold any more. */
  private again(): void { for (const s of this.seen) s.room = 0; }

  /** The nearest first, what is see-through last; now and then is enough. */
  private sort(): void {
    const e = this.scene.activeCamera?.globalPosition, back = this.leader.material!.needAlphaBlending() ? -1 : 1;
    if (!e || (this.sorted && Math.abs(e.x - this.sorted.x) + Math.abs(e.z - this.sorted.z) < 15)) return;
    this.sorted = { x: e.x, z: e.z };
    for (const m of this.members) m.d = back * ((m.x - e.x) ** 2 + (m.y - e.y) ** 2 + (m.z - e.z) ** 2);
    this.members.sort((a, b) => a.d - b.d);
    // Babylon sorts what is see-through by its distance: these lines are thin and write no depth, so they come last
    if (back < 0) this.leader.setBoundingInfo(new BoundingInfo(new Vector3(e.x - 1, e.y - 1, e.z - 1), new Vector3(e.x + 1, e.y + 1, e.z + 1)));
  }

  pick(): boolean {
    const s = this.seen[view.slot], mirror = view.slot === 5, { news } = this;
    if (mirror && !this.mirror) return false;
    const room = view.enter(this.phase);
    if (!room || s.room !== room || (news && s.news !== news.n)) {
      s.room = room;
      if (news) s.news = news.n;
      this.choose(s.list, mirror);
    }
    view.leave();
    return s.list.length > 0;
  }

  private choose(list: Member[], mirror: boolean): void {
    const picture = view.slot === 0, shadow = !picture && !mirror, all = this.members;
    list.length = 0;
    if (picture) this.sort();
    let sum = 0;
    for (let i = 0; i < all.length; i++) {
      const m = all[i], { mesh } = m;
      if (!mesh.isEnabled()) continue;
      if (shadow && (!m.casts || casterLayers.get(mesh)?.[view.map] === false)) continue;
      if (mirror && !view.faces(m.x, m.y, m.z, m.r, this.mirror)) continue;
      const p = pieces.get(mesh);
      if (p) {
        if (!p.pick()) continue;
        if (picture) sum += p.drawn;
      } else {
        const b = mesh.getBoundingInfo().boundingBox, lo = b.minimumWorld, hi = b.maximumWorld;
        if (!view.sees(lo.x, lo.y, lo.z, hi.x, hi.y, hi.z)) continue;
        if (picture) sum += mesh.subMeshes[0].indexCount / 3;
      }
      list.push(m);
    }
    if (picture) this.drawn = sum;
  }

  draw(engine: AbstractEngine): void {
    const e = engine as unknown as Inner, effect = e._currentEffect, { list } = this.seen[view.slot], L = this.leader;
    if (!effect) return;
    for (let i = 0; i < list.length; i++) {
      const { mesh } = list[i], shape = mesh.geometry as unknown as Shape, world = mesh.getWorldMatrix();
      if (this.raw) effect.setMatrix("world", world);
      else L.transferToEffect(world);
      let vao = shape._vertexArrayObjects?.[effect.key];
      if (!vao) { shape._bind(effect); vao = shape._vertexArrayObjects![effect.key]; }
      e.bindVertexArrayObject(vao, shape.getIndexBuffer());    // through Babylon, so that it knows what is bound
      const p = pieces.get(mesh);
      if (p) p.draw(engine);
      else { one[0] = mesh.subMeshes[0].indexCount; drawPieces(engine, none, one, 1); }
    }
  }
}
const one = new Int32Array(1), none = new Int32Array(1);

const crews = new WeakMap<Scene, Map<string, Crew>>();

/**
 * From now on this mesh is drawn by the leader of its material. It has its buffers, material, place and pieces (view.ts) already and mustn't move any more; it
 * can still be switched on and off, and be disposed of. `name` of the leader decides whether the mirror for the cars asks for it. `news`: see `Pieces`; the same for
 * all of one name.
 */
export function enlist(name: string, mesh: Mesh, o: { shadows?: CascadedShadowGenerator | null; mirror?: number; news?: News } = {}): void {
  const scene = mesh.getScene(), all = crews.get(scene) ?? crews.set(scene, new Map()).get(scene)!;
  const key = [name, mesh.material!.uniqueId, Object.keys(mesh.geometry!.getVertexBuffers()!).sort().join(), mesh.useVertexColors, mesh.hasVertexAlpha, mesh.receiveShadows, mesh.sideOrientation].join(" ");
  let c = all.get(key);
  if (!c) all.set(key, (c = new Crew(scene, name, mesh, o.mirror ?? 0, o.news ?? null)));
  c.add(mesh, !!o.shadows, o.shadows ?? null);
}
