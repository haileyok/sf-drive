import { VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import { Constants } from "@babylonjs/core/Engines/constants";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Effect } from "@babylonjs/core/Materials/effect";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { RawTexture2DArray } from "@babylonjs/core/Materials/Textures/rawTexture2DArray";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { Scene } from "@babylonjs/core/scene";
import { track } from "../../core/progress";
import { casterLayers } from "../../core/shadowCull";
import { refill } from "../../core/finer";
import { layers, type LayerTexture, room } from "../../core/textures";
import { byChoice, view } from "../../core/view";
import { CLOTHS, CROWD_SHADE, CrowdPlugin, LOOK_WIDE, PALETTES, WIDE, type CrowdMaps } from "./crowdShade";
import type { Answer, Ask, Begin } from "./people.worker";
import { SIZE, STEP, TREAD, type Look, type World } from "./sim";

/** Rows of the table on the card: people at most. */
const ROOM = 384, MOST = 260, TREADS = 3;
/** triangles of the largest form there may be: 16,000 by the contract */
const TRIS = 16384;
/** So many looks have their finest form on the card at a time, those that are nearest; rows each has in the tables of corners and of triangles; metres from which one is wanted. */
const SEATS = 12, SEAT_C = 8, SEAT_T = 24, WANTED = 24;
/** Everybody within the first three rings casts a shadow, all in this form, into the three nearer maps of the sun. */
const SHADE_FORM = 2, SHADE_MAPS = 3;
const PARTS = ["skin", "hair", "top", "jacket", "legs", "shoes"] as const, WOVEN = ["top", "jacket", "legs", "shoes", "bag", "skin"] as const;

interface Range { corner: number; corners: number; tri: number; tris: number }
type Pictures = Record<"colour" | "tint" | "bump" | "hollow", string>;
/** the finest form lies in a file of its own and has pictures of its own */
interface Fine extends Range { file: string; pictures?: Pictures }
interface LookFile { name: string; body: number; /** kind of shoe, blender/people/shoes.py */ shoes?: string; /** kind of cloth of what is worn, a name of files.cloth */ cloth?: Partial<Record<(typeof WOVEN)[number], string>>; pictures: Pictures; tall: [number, number]; kind: string[]; share: number; pace: number; tint: Partial<Record<(typeof PARTS)[number], number[][]>>; clips: { walk: string; stand: string[]; /** talking, and listening */ talk?: [string, string] }; forms: [Fine | null, Range, Range, Range] }
interface PeopleFile { files: { crowd: string; moves: string; /** tiles of threads */ cloth?: Record<string, { slope: string; rough: string }> }; /** 2: hair and lashes of the closest forms have no triangles back to back and are drawn from both sides */ sides?: number; bodies: number; moments: number; clips: Record<string, { first: number; moments: number; seconds: number; stride: number }>; looks: LookFile[] }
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
  /** what the programs read. Single texels at first: the programs are asked for with the city's own, long before anything of the people is there */
  private readonly maps: CrowdMaps;
  private readonly shape: { cwColour: Texture; cwBump: Texture; cwWeave: Texture };
  private readonly who: RawTexture;
  private readonly shade: Effect;
  /** the people themselves are on the card; before that a triangle nobody sees is drawn, or the card would finish the programs when the first of them walks in */
  private here = false;
  /** the same four for the finest form: a seat for each of the nearest looks */
  private fine: Record<"cwCorners" | "cwTris" | "cwColour" | "cwBump", Texture> | null = null;
  private looks: LookFile[] = [];
  private table = new Float32Array(0);
  /** for the worker: whose finest form is there */
  private seated = new Uint8Array(0);
  /** the look on each seat, -1: nobody */
  private readonly seat = new Int32Array(SEATS).fill(-1);
  private near: number[] = [];
  private moving = false;
  /** steps asked for, steps taken over, and who waits for one */
  private asks = 0;
  private took = 0;
  private wait: { step: number; go: () => void } | null = null;
  private place: { dir: string; turn: () => Promise<void> } | null = null;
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
  private both = false;

  constructor(private readonly scene: Scene, private readonly shadows: CascadedShadowGenerator) {
    this.engine = scene.getEngine() as unknown as Engine;
    const C = Constants, raw = this.raw, one = () => new RawTexture2DArray(new Uint8Array(4).fill(128), 1, 1, 1, C.TEXTUREFORMAT_RGBA, scene, false, false) as unknown as Texture;
    this.who = raw("crowd people", new Float32Array(5 * ROOM * 4), 5, ROOM, C.TEXTUREFORMAT_RGBA, C.TEXTURETYPE_FLOAT);
    this.maps = {
      cwCorners: raw("crowd none", new Uint32Array(4), 1, 1, C.TEXTUREFORMAT_RGBA_INTEGER, C.TEXTURETYPE_UNSIGNED_INTEGER), cwTris: raw("crowd none", new Uint16Array(2), 1, 1, C.TEXTUREFORMAT_RED_INTEGER, C.TEXTURETYPE_UNSIGNED_SHORT),
      cwMoves: raw("crowd none", new Uint16Array(4), 1, 1, C.TEXTUREFORMAT_RGBA, C.TEXTURETYPE_HALF_FLOAT), cwWho: this.who, cwLooks: raw("crowd none", new Float32Array(LOOK_WIDE * 4), LOOK_WIDE, 1, C.TEXTUREFORMAT_RGBA, C.TEXTURETYPE_FLOAT),
    };
    this.shape = { cwColour: one(), cwBump: one(), cwWeave: one() };
    this.shade = this.engine.createEffect({ vertexSource: CROWD_SHADE.vertexSource, fragmentSource: CROWD_SHADE.fragmentSource }, [], ["see", "reach", "cwDraw"], Object.keys(this.maps), "") as Effect;
    this.mesh();
  }

  /** seconds since the step under way began */
  get since(): number { return this.t; }
  get people(): number { return this.count.reduce((a, b) => a + b, 0); }
  get settled(): boolean { return this.failed || !this.here || this.people > 0 || !this.first; }

  /** `turn`: when the next large picture may go to the card */
  async load(turn: () => Promise<void>, dir = "assets/people/", walks = "data/walks.bin"): Promise<void> {
    try { await this.fetch(dir, walks, turn); } catch (e) { this.failed = true; this.worker?.terminate(); this.worker = null; throw e; }
  }

  private async fetch(dir: string, walks: string, turn: () => Promise<void>): Promise<void> {
    const file = await track("props", get(dir + "people.json").then((r) => r.json() as Promise<PeopleFile>)), { looks, clips, moments } = file;
    this.both = file.sides === 2; this.shoes = looks.map((l) => l.shoes); this.looks = looks; this.seated = new Uint8Array(looks.length);
    const worker = (this.worker = new Worker(new URL("./people.worker.ts", import.meta.url), { type: "module" }));
    const known: Look[] = looks.map((l) => {
      const clip = (n: string) => { const c = clips[n]; return { first: l.body * moments + c.first, moments: c.moments, seconds: c.seconds, still: /phone|talk|listen/.test(n) }; };
      return { share: l.share, tall: l.tall, kind: l.kind, stride: clips[l.clips.walk].stride, walk: clip(l.clips.walk), stands: [...l.clips.stand, ...(l.clips.talk ?? [])].map(clip), talk: l.clips.talk ? l.clips.stand.length : 0, pace: l.pace, choices: PARTS.map((p) => Math.min(PALETTES, l.tint[p]?.length || 1)), slow: l.pace >= 2 && clips.walk_m?.moments === clips[l.clips.walk].moments ? { walk: clip("walk_m"), stride: clips.walk_m.stride } : undefined };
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
    const weaves = Object.keys(file.files.cloth ?? {}), table = (this.table = new Float32Array(LOOK_WIDE * looks.length * 4));
    looks.forEach((l, i) => {
      const o = i * LOOK_WIDE * 4;
      // no fine form yet: the next one does
      l.forms.forEach((f, k) => { const g: Range | null = k === 0 ? l.forms[1] : f; if (g) { table.set([g.corner, g.tri * 3, g.tris * 3, i], o + k * 4); this.most[k] = Math.max(this.most[k], g.tris); } });
      WOVEN.forEach((p, k) => { table[o + CLOTHS * 4 + k] = 1 + weaves.indexOf(l.cloth?.[p] ?? ""); });
      PARTS.forEach((p, k) => (l.tint[p]?.length ? l.tint[p] : [[0.5, 0.5, 0.5]]).slice(0, 8).forEach((c, j) => table.set(c, o + (PALETTES + k * 8 + j) * 4)));
    });
    const maps: Omit<CrowdMaps, "cwWho"> = {
      cwCorners: raw("crowd corners", corners, WIDE, hc, C.TEXTUREFORMAT_RGBA_INTEGER, C.TEXTURETYPE_UNSIGNED_INTEGER),
      cwTris: raw("crowd triangles", tris, WIDE, ht, C.TEXTUREFORMAT_RED_INTEGER, C.TEXTURETYPE_UNSIGNED_SHORT),
      cwMoves: raw("crowd moves", new Uint16Array(moves), 72, file.bodies * moments, C.TEXTUREFORMAT_RGBA, C.TEXTURETYPE_HALF_FLOAT),
      cwLooks: raw("crowd looks", table, LOOK_WIDE, looks.length, C.TEXTUREFORMAT_RGBA, C.TEXTURETYPE_FLOAT),
    };
    const lost = (e: Error) => { this.failed = true; console.error("no pictures of people:", e); };
    const set = (name: string, size: number, a: "colour" | "bump", b: "tint" | "hollow") => {
      const t = layers(this.scene, name, size, looks.map((l) => dir + l.pictures[a]), looks.map((l) => dir + l.pictures[b]), false, lost);
      t.anisotropicFilteringLevel = 4;
      return t as unknown as Texture;
    };
    const threads = Object.values(file.files.cloth ?? {}), woven = threads.length ? layers(this.scene, "crowd cloth", 512, threads.map((t) => dir + t.slope), threads.map((t) => dir + t.rough), false, lost) : this.shape.cwWeave;
    const shape = { cwColour: set("crowd colour", 512, "colour", "tint"), cwBump: set("crowd bump", 256, "bump", "hollow"), cwWeave: woven as unknown as Texture };
    if (looks.some((l) => (l.forms[0]?.tris ?? 0) > TRIS) || Math.max(...this.most) > TRIS) throw new Error(`more than ${TRIS} triangles`);
    this.seats(dir, turn);
    while (!this.failed && !Object.values(shape).every((t) => t.isReady())) await new Promise((r) => setTimeout(r, 50));
    if (this.failed) return;
    // from one picture to the next: the material never learns of it, so nothing is asked for again
    for (const [to, by] of [[this.maps, maps], [this.shape, shape]] as [Record<string, BaseTexture>, Record<string, BaseTexture>][]) for (const [k, t] of Object.entries(by)) if (to[k] !== t) { to[k].dispose(); to[k] = t; }
    this.spare = { data: new Float32Array(ROOM * SIZE), road: new Float32Array(24 * 4), treads: new Float32Array(TREADS * TREAD) };
    this.here = true;
  }

  private readonly raw = (name: string, data: ArrayBufferView, w: number, h: number, format: number, type: number): RawTexture => {
    const t = new RawTexture(data, w, h, format, this.scene, false, false, Texture.NEAREST_SAMPLINGMODE, type);
    t.name = name; t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
    return t;
  };

  /** The finest form with pictures of its own is only there for the looks that are nearest: they come as one walks, a picture at a time. Until then the next form stands in. */
  private seats(dir: string, turn: () => Promise<void>): void {
    const { looks, scene } = this, C = Constants, n = Math.min(SEATS, looks.filter((l) => l.forms[0]).length);
    if (!n) return;
    const set = (name: string) => { const p = room(scene, name, 1024, SEATS); p.wrapU = p.wrapV = Texture.CLAMP_ADDRESSMODE; p.anisotropicFilteringLevel = 8; return p as unknown as Texture; };
    this.fine = {
      cwCorners: this.raw("crowd corners near", new Uint32Array(WIDE * SEAT_C * SEATS * 4), WIDE, SEAT_C * SEATS, C.TEXTUREFORMAT_RGBA_INTEGER, C.TEXTURETYPE_UNSIGNED_INTEGER),
      cwTris: this.raw("crowd triangles near", new Uint16Array(WIDE * SEAT_T * SEATS), WIDE, SEAT_T * SEATS, C.TEXTUREFORMAT_RED_INTEGER, C.TEXTURETYPE_UNSIGNED_SHORT), cwColour: set("crowd colour near"), cwBump: set("crowd bump near"),
    };
    this.most[0] = Math.max(...looks.map((l) => l.forms[0]?.tris ?? 0));
    this.place = { dir, turn };
  }

  /** After each step: does somebody come near whose finest form isn't there? One look at a time. */
  private sit(): void {
    if (this.moving || !this.place) return;
    const { near, seat, looks } = this, of = near.map((_, i) => i).filter((i) => near[i] < WANTED && looks[i].forms[0]).sort((a, b) => near[a] - near[b]).slice(0, SEATS), next = of.find((i) => !seat.includes(i));
    if (next === undefined) return;
    let at = seat.indexOf(-1), far = near[next] + 3;
    if (at < 0) seat.forEach((l, k) => { if (near[l] > far) { far = near[l]; at = k; } });
    if (at < 0) return;
    this.moving = true;
    this.bring(next, at).catch((e) => { this.place = null; console.error("people stay coarse:", e); }).finally(() => { this.moving = false; });
  }

  /** Look `i` takes a seat: whoever had it is drawn in the next form first. `now`: nobody is being drawn. */
  private async bring(i: number, at: number, now = false): Promise<void> {
    const { looks, table, seat, seated, engine } = this, { dir, turn } = this.place!, f = looks[i].forms[0]!, g = f.pictures ?? looks[i].pictures, had = seat[at], gl = engine._gl;
    seat[at] = i;
    if (had >= 0) { seated[had] = 0; if (!now) await new Promise<void>((go) => { this.wait = { step: this.asks + 1, go }; }); }
    const d = await (await get(dir + f.file)).arrayBuffer(), all = new Uint32Array(d, 0, 1)[0];
    if (f.corners > WIDE * SEAT_C || f.tris * 3 > WIDE * SEAT_T) throw new Error(`${f.file} is too large`);
    const { cwCorners, cwTris, cwColour, cwBump } = this.fine!, corners = new Uint32Array(WIDE * SEAT_C * 4), tris = new Uint16Array(WIDE * SEAT_T);
    corners.set(new Uint32Array(d, 8 + f.corner * 16, f.corners * 4)); tris.set(new Uint16Array(d, 8 + all * 16 + f.tri * 6, f.tris * 3));
    await refill(cwColour as unknown as LayerTexture, 1024, at, dir + g.colour, dir + g.tint, turn);
    await refill(cwBump as unknown as LayerTexture, 1024, at, dir + g.bump, dir + g.hollow, turn);
    await turn();
    for (const [t, rows, format, type, data] of [[cwCorners, SEAT_C, gl.RGBA_INTEGER, gl.UNSIGNED_INT, corners], [cwTris, SEAT_T, gl.RED_INTEGER, gl.UNSIGNED_SHORT, tris]] as const) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, (t.getInternalTexture()!._hardwareTexture as unknown as { underlyingResource: WebGLTexture }).underlyingResource);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, at * rows, WIDE, rows, format, type, data);
    }
    engine.wipeCaches(true);
    table.set([at * WIDE * SEAT_C, at * WIDE * SEAT_T, f.tris * 3, at], i * LOOK_WIDE * 4);
    (this.maps.cwLooks as RawTexture).update(table);
    seated[i] = 1;
  }

  /** For pictures: the finest form of these looks and of no others, whoever walks by. The worker's steps must not be drawn meanwhile. */
  async show(looks: number[]): Promise<void> {
    while (this.moving) await new Promise((r) => setTimeout(r, 20));
    this.moving = true;                                                      // and stays so: nobody else is brought
    for (const i of looks.slice(0, SEATS)) if (!this.seat.includes(i) && this.looks[i].forms[0]) await this.bring(i, this.seat.findIndex((l) => l < 0 || !looks.includes(l)), true);
    this.moving = false; this.place && (this.near = this.near.map(() => 999));
  }

  private mesh(): void {
    const { scene, engine } = this, m = new PBRMaterial("crowd", scene);
    m.metallic = 0; m.roughness = 0.8;
    new CrowdPlugin(m, this.maps, this.shape);
    // the shader takes its corners from textures, but Babylon wants a place and a direction for each: zeros
    const mesh = new Mesh("crowd", scene), n = TRIS * 3, zeros = new VertexBuffer(engine, new Int8Array(n * 4), VertexBuffer.PositionKind, { updatable: false, stride: 4, size: 3, type: VertexBuffer.BYTE, useBytes: true });
    mesh.setVerticesBuffer(zeros, false, n);
    mesh.setVerticesBuffer(new VertexBuffer(engine, zeros.getWrapperBuffer(), VertexBuffer.NormalKind, { updatable: false, stride: 4, size: 3, type: VertexBuffer.BYTE, useBytes: true }), false);
    mesh.isUnIndexed = true; mesh.material = m; mesh.alwaysSelectAsActiveMesh = true; mesh.doNotSyncBoundingInfo = true; mesh.isPickable = false; mesh.receiveShadows = true;
    casterLayers.set(mesh, [0, 1, 2, 3].map((i) => i < SHADE_MAPS));
    const self = this;
    byChoice(mesh, {
      pick: () => !this.failed && (view.pass === "picture" ? !this.here || this.people > 0 : view.pass === "shadow" && (!this.here || this.count[0] + this.count[1] + this.count[2] > 0) && this.shade.isReady()),
      draw: () => (view.pass === "picture" ? this.draw() : this.cast()),
      get drawn() { return self.count.reduce((s, c, i) => s + c * self.most[i], 0); },
    });
    this.shadows.addShadowCaster(mesh, false);
  }

  private draw(): void {
    const e = this.engine, gl = e._gl, fx = e._currentEffect, t = this.t / STEP;
    e.applyStates();
    e._reportDrawCall();
    if (!this.here) { fx.setFloat4("cwDraw", 0, 1, 0, 0); gl.drawArraysInstanced(gl.TRIANGLES, 0, 3, 1); return; }
    const near = this.count[0] ? this.fine : null;
    if (near) for (const [k, x] of Object.entries(near)) fx.setTexture(k, x);
    for (let i = 0, from = 0; i < 4; from += this.count[i++]) if (this.count[i]) {
      fx.setFloat4("cwDraw", from, i + (e.frameId % 64) / 256, t, this.moved / STEP);
      if (i === 0 && this.both) gl.disable(gl.CULL_FACE);                     // hair is a shell with ragged edges: who looks in there sees its inside, not the street behind the head
      gl.drawArraysInstanced(gl.TRIANGLES, 0, this.most[i] * 3, this.count[i]);
      if (i === 0 && this.both) gl.enable(gl.CULL_FACE);
      if (near && i === 0) for (const [k, x] of Object.entries({ ...this.shape, cwCorners: this.maps.cwCorners, cwTris: this.maps.cwTris })) fx.setTexture(k, x);
    }
  }

  /** Into the map of the sun that is being drawn, with a program of their own. */
  private cast(): void {
    const e = this.engine, gl = e._gl, fx = this.shade, see = this.shadows.getCascadeTransformMatrix(view.map);
    if (!see) return;
    const m = see.m;
    e.enableEffect(fx);
    for (const [k, t] of Object.entries(this.maps)) fx.setTexture(k, t);
    fx.setMatrix("see", see);
    fx.setFloat4("reach", Math.hypot(m[0], m[4], m[8]), Math.hypot(m[1], m[5], m[9]), 0, 0);
    fx.setFloat4("cwDraw", 0, SHADE_FORM, this.t / STEP, 0);
    e.applyStates();
    e._reportDrawCall();
    gl.drawArraysInstanced(gl.TRIANGLES, 0, this.here ? this.most[SHADE_FORM] * 3 : 3, this.here ? this.count[0] + this.count[1] + this.count[2] : 1);
  }

  /** Once per frame. `look` is only asked when a step begins. */
  update(dt: number, look: () => Scenery): void {
    if (!this.worker || !this.spare && !this.next && !this.asked) return;
    const before = this.t;
    this.t += dt;
    let whole = 0;
    if (this.next && (this.t >= STEP || this.first)) {
      const { data, count, road, onRoad, treads, treading, near } = this.next;
      this.who.update(data!);
      this.count = count!; this.near = near!;
      if (++this.took >= (this.wait?.step ?? Infinity)) { this.wait!.go(); this.wait = null; }
      for (let i = 0; i < onRoad!; i++) { const r = (this.road[i] ??= { x: 0, z: 0, vx: 0, vz: 0 }); r.x = road![i * 4]; r.z = road![i * 4 + 1]; r.vx = road![i * 4 + 2]; r.vz = road![i * 4 + 3]; }
      this.road.length = onRoad!;
      this.treads.set(treads!); this.treading = treading!; this.trod++;
      this.spare = { data: data!, road: road!, treads: treads! }; this.next = null;
      whole = this.first ? 0 : STEP;
      this.t = this.first ? 0 : Math.min(this.t - STEP, STEP);
      this.first = false;
      this.sit();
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
    this.spare = null; this.asked = true; this.asks++;
    this.worker!.postMessage({ world, seated: this.seated, first, data, road, treads } satisfies Ask, [data.buffer, road.buffer, treads.buffer]);
  }
}
