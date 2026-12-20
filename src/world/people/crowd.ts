import { VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import { Constants } from "@babylonjs/core/Engines/constants";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Effect } from "@babylonjs/core/Materials/effect";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { RawTexture2DArray } from "@babylonjs/core/Materials/Textures/rawTexture2DArray";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { track } from "../../core/progress";
import { casterLayers } from "../../core/shadowCull";
import { fillArray, layers, LayerTexture } from "../../core/textures";
import { byChoice, view } from "../../core/view";
import { CLOTHS, CROWD_SHADE, CrowdPlugin, LOOK_WIDE, PALETTES, WIDE, type CrowdMaps } from "./crowdShade";
import type { Answer, Ask, Begin } from "./people.worker";
import { SIZE, STEP, TREAD, type Look, type World } from "./sim";

/** Rows of the table on the card: people at most. */
const ROOM = 384, MOST = 260, TREADS = 3;
/** Everybody within the first three rings casts a shadow, all in this form, into the three nearer maps of the sun. */
const SHADE_FORM = 2, SHADE_MAPS = 3;
const PARTS = ["skin", "hair", "top", "jacket", "legs", "shoes"] as const, WOVEN = ["top", "jacket", "legs", "shoes", "bag"] as const;

interface Range { corner: number; corners: number; tri: number; tris: number }
type Pictures = Record<"colour" | "tint" | "bump" | "hollow", string>;
/** the finest form lies in a file of its own and has pictures of its own */
interface Fine extends Range { file: string; pictures?: Pictures }
interface LookFile { name: string; body: number; /** kind of shoe, blender/people/shoes.py */ shoes?: string; /** kind of cloth of what is worn, a name of files.cloth */ cloth?: Partial<Record<(typeof WOVEN)[number], string>>; pictures: Pictures; tall: [number, number]; kind: string[]; share: number; pace: number; tint: Partial<Record<(typeof PARTS)[number], number[][]>>; clips: { walk: string; stand: string[]; /** talking, and listening */ talk?: [string, string] }; forms: [Fine | null, Range, Range, Range] }
interface PeopleFile { files: { crowd: string; moves: string; /** tiles of threads */ cloth?: Record<string, { slope: string; rough: string }> }; bodies: number; moments: number; clips: Record<string, { first: number; moments: number; seconds: number; stride: number }>; looks: LookFile[] }
type Engine = AbstractEngine & { _gl: WebGL2RenderingContext; _currentEffect: Effect; applyStates(): void; _reportDrawCall(): void };

const get = async (url: string) => { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); return r; };

/** How things stand for the people at a step: what `Crowd.update` asks for. */
export interface Scenery {
  hour: number; lights: number; eye: Vector3; yaw: number; /** half the angle the picture is wide */ half: number;
  cars(add: (x: number, z: number, heading: number, v: number, half: number) => void): void;
  other: { x: number; z: number; vx: number; vz: number } | null;
}

/**
 * The people on the streets (docs/PEOPLE.md). A worker decides ten times a second where everybody goes; its numbers go to the card as they come. The card
 * works out every corner of everybody from textures: bodies, clips of motion, and those numbers. One draw for each form, one for each map of the sun,
 * however many people there are.
 */
export class Crowd {
  private worker: Worker | null = null;
  private maps: CrowdMaps | null = null;
  private who: RawTexture | null = null;
  private shade: Effect | null = null;
  private shape: { cwColour: Texture; cwBump: Texture; cwWeave: Texture } | null = null;
  /** the same four for the finest form, once they have come */
  private fine: Record<"cwCorners" | "cwTris" | "cwColour" | "cwBump", Texture> | null = null;
  /** triangles of the largest of each form */
  private most = [0, 0, 0, 0];
  private count = [0, 0, 0, 0];
  private next: Answer | null = null;
  private spare: { data: Float32Array<ArrayBuffer>; road: Float32Array<ArrayBuffer>; treads: Float32Array<ArrayBuffer> } | null = null;
  private asked = false;
  private first = true;
  /** seconds since the last step was taken over */
  private t = 0;
  private x = NaN;
  private z = NaN;
  private failed = false;
  private readonly engine: Engine;
  /** seconds everybody has walked in this frame */
  moved = 0;
  /** milliseconds the worker needed for the last step */
  cost = 0;
  /** those on the road or about to step on it: the cars look out for them */
  readonly road: { x: number; z: number; vx: number; vz: number }[] = [];
  /** for the ear: the feet nearest to the eye that come down within the step under way (Sim.treads), how many, the number of the step, and each look's kind of shoe */
  readonly treads = new Float32Array(TREADS * TREAD);
  treading = 0;
  trod = 0;
  shoes: (string | undefined)[] = [];

  constructor(private readonly scene: Scene, private readonly shadows: CascadedShadowGenerator) {
    this.engine = scene.getEngine() as unknown as Engine;
  }

  /** seconds since the step under way began */
  get since(): number { return this.t; }
  get people(): number { return this.count.reduce((a, b) => a + b, 0); }
  get settled(): boolean { return this.failed || !this.maps || (this.people > 0 || !this.first) && !!this.shape?.cwColour.isReady() && !!this.shape.cwBump.isReady() && !!this.shape.cwWeave.isReady(); }

  /** `turn`: when the next large picture may go to the card */
  async load(turn: () => Promise<void>, dir = "assets/people/", walks = "data/walks.bin"): Promise<void> {
    try { await this.fetch(dir, walks, turn); } catch (e) { this.failed = true; this.worker?.terminate(); this.worker = null; throw e; }
  }

  private async fetch(dir: string, walks: string, turn: () => Promise<void>): Promise<void> {
    const file = await track("props", get(dir + "people.json").then((r) => r.json() as Promise<PeopleFile>)), { looks, clips, moments } = file;
    this.shoes = looks.map((l) => l.shoes);
    const worker = (this.worker = new Worker(new URL("./people.worker.ts", import.meta.url), { type: "module" }));
    const known: Look[] = looks.map((l) => {
      const clip = (n: string) => { const c = clips[n]; return { first: l.body * moments + c.first, moments: c.moments, seconds: c.seconds }; };
      return { share: l.share, tall: l.tall, kind: l.kind, stride: clips[l.clips.walk].stride, walk: clip(l.clips.walk), stands: [...l.clips.stand, ...(l.clips.talk ?? [])].map(clip), talk: l.clips.talk ? l.clips.stand.length : 0, pace: l.pace, choices: PARTS.map((p) => Math.min(PALETTES, l.tint[p]?.length || 1)) };
    });
    const begun = new Promise<void>((done, fail) => {
      worker.onerror = (e) => fail(new Error(e.message));
      worker.onmessage = (e: MessageEvent<Answer>) => {
        if (e.data.ready) { worker.onmessage = (e: MessageEvent<Answer>) => { this.asked = false; this.next = e.data; this.cost = e.data.ms ?? 0; }; done(); } else fail(new Error(e.data.why));
      };
    });
    worker.postMessage({ walks: new URL(walks, location.href).href, looks: known, most: MOST } satisfies Begin);
    const [crowd, moves] = await Promise.all([track("props", get(dir + file.files.crowd).then((r) => r.arrayBuffer())), track("props", get(dir + file.files.moves).then((r) => r.arrayBuffer()))]);
    await track("props", begun);

    const raw = this.raw;
    const [nc, nt] = new Uint32Array(crowd, 0, 2), C = Constants, hc = Math.ceil(nc / WIDE), ht = Math.ceil((nt * 3) / WIDE);
    const corners = new Uint32Array(hc * WIDE * 4), tris = new Uint16Array(ht * WIDE);
    corners.set(new Uint32Array(crowd, 8, nc * 4)); tris.set(new Uint16Array(crowd, 8 + nc * 16, nt * 3));
    const weaves = Object.keys(file.files.cloth ?? {}), table = new Float32Array(LOOK_WIDE * looks.length * 4);
    looks.forEach((l, i) => {
      const o = i * LOOK_WIDE * 4;
      // no fine form yet: the next one does
      l.forms.forEach((f, k) => { const g: Range | null = k === 0 ? l.forms[1] : f; if (g) { table.set([g.corner, g.tri * 3, g.tris * 3], o + k * 4); this.most[k] = Math.max(this.most[k], g.tris); } });
      WOVEN.forEach((p, k) => { table[o + CLOTHS * 4 + k] = 1 + weaves.indexOf(l.cloth?.[p] ?? ""); });
      PARTS.forEach((p, k) => (l.tint[p]?.length ? l.tint[p] : [[0.5, 0.5, 0.5]]).slice(0, 8).forEach((c, j) => table.set(c, o + (PALETTES + k * 8 + j) * 4)));
    });
    this.who = raw("crowd people", new Float32Array(5 * ROOM * 4), 5, ROOM, C.TEXTUREFORMAT_RGBA, C.TEXTURETYPE_FLOAT);
    this.maps = {
      cwCorners: raw("crowd corners", corners, WIDE, hc, C.TEXTUREFORMAT_RGBA_INTEGER, C.TEXTURETYPE_UNSIGNED_INTEGER),
      cwTris: raw("crowd triangles", tris, WIDE, ht, C.TEXTUREFORMAT_RED_INTEGER, C.TEXTURETYPE_UNSIGNED_SHORT),
      cwMoves: raw("crowd moves", new Uint16Array(moves), 72, file.bodies * moments, C.TEXTUREFORMAT_RGBA, C.TEXTURETYPE_HALF_FLOAT),
      cwWho: this.who, cwLooks: raw("crowd looks", table, LOOK_WIDE, looks.length, C.TEXTUREFORMAT_RGBA, C.TEXTURETYPE_FLOAT),
    };
    const lost = (e: Error) => { this.failed = true; console.error("no pictures of people:", e); };
    const set = (name: string, size: number, a: "colour" | "bump", b: "tint" | "hollow") => {
      const t = layers(this.scene, name, size, looks.map((l) => dir + l.pictures[a]), looks.map((l) => dir + l.pictures[b]), false, lost);
      t.anisotropicFilteringLevel = 4;
      return t as unknown as Texture;
    };
    const threads = Object.values(file.files.cloth ?? {}), woven = threads.length ? layers(this.scene, "crowd cloth", 512, threads.map((t) => dir + t.slope), threads.map((t) => dir + t.rough), false, lost) : new RawTexture2DArray(new Uint8Array(4).fill(128), 1, 1, 1, C.TEXTUREFORMAT_RGBA, this.scene, false, false);
    this.shape = { cwColour: set("crowd colour", 512, "colour", "tint"), cwBump: set("crowd bump", 256, "bump", "hollow"), cwWeave: woven as unknown as Texture };
    this.spare = { data: new Float32Array(ROOM * SIZE), road: new Float32Array(24 * 4), treads: new Float32Array(TREADS * TREAD) };
    this.shade = this.engine.createEffect({ vertexSource: CROWD_SHADE.vertexSource, fragmentSource: CROWD_SHADE.fragmentSource }, [], ["see", "reach", "cwDraw"], Object.keys(this.maps), "") as Effect;
    this.mesh(Math.max(...this.most, ...looks.map((l) => l.forms[0]?.tris ?? 0)));
    this.finer(dir, looks, crowd, table, turn).catch((e) => console.error("people stay coarse:", e));
  }

  private readonly raw = (name: string, data: ArrayBufferView, w: number, h: number, format: number, type: number): RawTexture => {
    const t = new RawTexture(data, w, h, format, this.scene, false, false, Texture.NEAREST_SAMPLINGMODE, type);
    t.name = name; t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
    return t;
  };

  /** The finest form of everybody, with pictures of its own, for whoever is a few metres away: it comes when the streets can be seen, a picture at a time. Until then the next one stands in. */
  private async finer(dir: string, looks: LookFile[], crowd: ArrayBuffer, table: Float32Array, turn: () => Promise<void>): Promise<void> {
    if (!looks.some((l) => l.forms[0])) return;
    const from: [ArrayBuffer, Range][] = [], C = Constants;
    for (const { forms: [f, g] } of looks) { await turn(); from.push(f ? [await (await get(dir + f.file)).arrayBuffer(), f] : [crowd, g]); }
    const nc = from.reduce((n, [, r]) => n + r.corners, 0), nt = from.reduce((n, [, r]) => n + r.tris * 3, 0), hc = Math.ceil(nc / WIDE), ht = Math.ceil(nt / WIDE);
    const corners = new Uint32Array(hc * WIDE * 4), tris = new Uint16Array(ht * WIDE);
    let c = 0, t = 0;
    from.forEach(([d, r], i) => {
      const all = new Uint32Array(d, 0, 1)[0];
      corners.set(new Uint32Array(d, 8 + r.corner * 16, r.corners * 4), c * 4); tris.set(new Uint16Array(d, 8 + all * 16 + r.tri * 6, r.tris * 3), t);
      table.set([c, t, r.tris * 3], i * LOOK_WIDE * 4);
      c += r.corners; t += r.tris * 3;
    });
    const set = async (name: string, a: "colour" | "bump", b: "tint" | "hollow") => {
      const p = new LayerTexture(this.scene, name), of = (l: LookFile) => l.forms[0]?.pictures ?? l.pictures;
      p.wrapU = p.wrapV = Texture.CLAMP_ADDRESSMODE; p.anisotropicFilteringLevel = 8;
      await fillArray(p, 1024, looks.map((l) => dir + of(l)[a]), { alpha: looks.map((l) => dir + of(l)[b]) }, turn);
      return p as unknown as Texture;
    };
    const cwColour = await set("crowd colour near", "colour", "tint"), cwBump = await set("crowd bump near", "bump", "hollow");
    await turn();
    this.fine = { cwCorners: this.raw("crowd corners near", corners, WIDE, hc, C.TEXTUREFORMAT_RGBA_INTEGER, C.TEXTURETYPE_UNSIGNED_INTEGER), cwTris: this.raw("crowd triangles near", tris, WIDE, ht, C.TEXTUREFORMAT_RED_INTEGER, C.TEXTURETYPE_UNSIGNED_SHORT), cwColour, cwBump };
    (this.maps!.cwLooks as RawTexture).update(table);
    this.most[0] = Math.max(...from.map(([, r]) => r.tris));
  }

  /** `tris`: triangles of the largest form there will ever be */
  private mesh(tris: number): void {
    const { scene, engine } = this, m = new PBRMaterial("crowd", scene);
    m.metallic = 0; m.roughness = 0.8;
    new CrowdPlugin(m, this.maps!, this.shape!);
    // the shader takes its corners from textures, but Babylon wants a place and a direction for each: zeros
    const mesh = new Mesh("crowd", scene), n = tris * 3, zeros = new VertexBuffer(engine, new Int8Array(n * 4), VertexBuffer.PositionKind, { updatable: false, stride: 4, size: 3, type: VertexBuffer.BYTE, useBytes: true });
    mesh.setVerticesBuffer(zeros, false, n);
    mesh.setVerticesBuffer(new VertexBuffer(engine, zeros.getWrapperBuffer(), VertexBuffer.NormalKind, { updatable: false, stride: 4, size: 3, type: VertexBuffer.BYTE, useBytes: true }), false);
    mesh.isUnIndexed = true; mesh.material = m; mesh.alwaysSelectAsActiveMesh = true; mesh.doNotSyncBoundingInfo = true; mesh.isPickable = false; mesh.receiveShadows = true;
    casterLayers.set(mesh, [0, 1, 2, 3].map((i) => i < SHADE_MAPS));
    const self = this;
    byChoice(mesh, {
      pick: () => (view.pass === "picture" ? this.people > 0 : view.pass === "shadow" && this.count[0] + this.count[1] + this.count[2] > 0 && !!this.shade?.isReady()),
      draw: () => (view.pass === "picture" ? this.draw() : this.cast()),
      get drawn() { return self.count.reduce((s, c, i) => s + c * self.most[i], 0); },
    });
    this.shadows.addShadowCaster(mesh, false);
  }

  private draw(): void {
    const e = this.engine, gl = e._gl, fx = e._currentEffect, t = this.t / STEP;
    e.applyStates();
    e._reportDrawCall();
    const near = this.count[0] ? this.fine : null;
    if (near) for (const [k, x] of Object.entries(near)) fx.setTexture(k, x);
    for (let i = 0, from = 0; i < 4; from += this.count[i++]) if (this.count[i]) {
      fx.setFloat4("cwDraw", from, i, t, this.moved / STEP);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, this.most[i] * 3, this.count[i]);
      if (near && i === 0) for (const [k, x] of Object.entries({ ...this.shape!, cwCorners: this.maps!.cwCorners, cwTris: this.maps!.cwTris })) fx.setTexture(k, x);
    }
  }

  /** Into the map of the sun that is being drawn, with a program of their own. */
  private cast(): void {
    const e = this.engine, gl = e._gl, fx = this.shade!, see = this.shadows.getCascadeTransformMatrix(view.map);
    if (!see) return;
    const m = see.m;
    e.enableEffect(fx);
    for (const [k, t] of Object.entries(this.maps!)) fx.setTexture(k, t);
    fx.setMatrix("see", see);
    fx.setFloat4("reach", Math.hypot(m[0], m[4], m[8]), Math.hypot(m[1], m[5], m[9]), 0, 0);
    fx.setFloat4("cwDraw", 0, SHADE_FORM, this.t / STEP, 0);
    e.applyStates();
    e._reportDrawCall();
    gl.drawArraysInstanced(gl.TRIANGLES, 0, this.most[SHADE_FORM] * 3, this.count[0] + this.count[1] + this.count[2]);
  }

  /** Once per frame. `look` is only asked when a step begins. */
  update(dt: number, look: () => Scenery): void {
    if (!this.worker || !this.spare && !this.next && !this.asked) return;
    const before = this.t;
    this.t += dt;
    let whole = 0;
    if (this.next && (this.t >= STEP || this.first)) {
      const { data, count, road, onRoad, treads, treading } = this.next;
      this.who!.update(data!);
      this.count = count!;
      for (let i = 0; i < onRoad!; i++) { const r = (this.road[i] ??= { x: 0, z: 0, vx: 0, vz: 0 }); r.x = road![i * 4]; r.z = road![i * 4 + 1]; r.vx = road![i * 4 + 2]; r.vz = road![i * 4 + 3]; }
      this.road.length = onRoad!;
      this.treads.set(treads!); this.treading = treading!; this.trod++;
      this.spare = { data: data!, road: road!, treads: treads! }; this.next = null;
      whole = this.first ? 0 : STEP;
      this.t = this.first ? 0 : Math.min(this.t - STEP, STEP);
      this.first = false;
    }
    this.t = Math.min(this.t, STEP);
    this.moved = whole + this.t - Math.min(before, STEP);
    if (this.spare && !this.asked) this.ask(look());
  }

  private ask(s: Scenery): void {
    const cars: number[] = [], { data, road, treads } = this.spare!, p = s.eye;
    // the eye has jumped: everybody is somewhere else
    const first = !(Math.hypot(p.x - this.x, p.z - this.z) < 60);
    this.x = p.x; this.z = p.z;
    s.cars((x, z, h, v, half) => { if (Math.abs(x - p.x) < 150 && Math.abs(z - p.z) < 150) cars.push(x, z, Math.sin(h) * v, Math.cos(h) * v, half); });
    const world: World = { hour: s.hour, lights: s.lights, x: p.x, y: p.y, z: p.z, dx: Math.sin(s.yaw), dz: Math.cos(s.yaw), wide: Math.cos(Math.min(1.5, s.half + 0.12)), cars: { n: cars.length / 5, data: new Float32Array(cars) }, other: s.other };
    this.spare = null; this.asked = true;
    this.worker!.postMessage({ world, first, data, road, treads } satisfies Ask, [data.buffer, road.buffer, treads.buffer]);
  }
}
