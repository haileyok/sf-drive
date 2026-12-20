import { Buffer, VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Constants } from "@babylonjs/core/Engines/constants";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Material } from "@babylonjs/core/Materials/material";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { Geometry } from "@babylonjs/core/Meshes/geometry";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { WebGLDataBuffer } from "@babylonjs/core/Meshes/WebGL/webGLDataBuffer";
import type { Scene } from "@babylonjs/core/scene";
import { I0, I1, J0, J1, TILE, X0, X1, Z0, Z1 } from "../core/extent";
import type { MeshData } from "../core/sfm";
import type { HouseMesh } from "./sink";
import { byChoice, drawPieces, view } from "../core/view";
import type { TilePool } from "../world/tilePool";
import { type FacadeMaterial, nearFade, roomSeen } from "./material";
import { ROW } from "./types";

/*
 * All houses lie in a few large buffers, whatever their level of detail, and one call per buffer draws those that a pass sees: some twenty
 * calls for the city. What is drawn is a matter of lists, so every house near the camera can have its own level.
 *
 * Tiles far away are drawn as a whole, at level 3 or 2. A tile at level 1 knows where in its triangles each house lies; a house next to the
 * camera is left out there and drawn from triangles of its own instead: level 0, or with all its joinery (relief.ts).
 *
 * Shops with joinery can be looked into. Their panes are drawn twice: first the room, a picture that writes the depth of its walls and floor, then,
 * over everything that stands in it, the glass with what it mirrors. Neither throws a shadow. From afar room and glass are one picture.
 *
 * The maps of the sun get plainer forms (sink.ts), and only of houses whose shadow falls on something that can be seen from here.
 */

/** Walls and glass: two shaders of one material. Panes to look through: two more. */
const NAMES = ["facade", "facade_glass", "facade_panes"] as const;
const PANES = 2;
type Attribute = [name: string, type: number, bytes: number, size: number, normalized: boolean];
const BASE: Attribute[] = [["position", Constants.FLOAT, 12, 3, false], ["normal", Constants.BYTE, 4, 3, true], ["fuv", Constants.FLOAT, 8, 2, false], ["ftint", Constants.UNSIGNED_BYTE, 4, 4, true], ["fdat", Constants.UNSIGNED_BYTE, 4, 4, true]];
const GLASS: Attribute[] = [["ftrim", Constants.UNSIGNED_BYTE, 4, 4, true], ["fwin", Constants.UNSIGNED_BYTE, 4, 4, true], ["fwin2", Constants.UNSIGNED_BYTE, 4, 4, true]];
/** Vertices in one buffer: next to the camera, then levels 1 to 3; walls, glass and panes. Enough for all but the centre, which gets more buffers. */
const ROOM = [[1100e3, 140e3, 12e3], [1900e3, 340e3], [1300e3, 320e3], [1200e3, 640e3]];

/** What of a buffer is free. */
class Gaps {
  private readonly list: [from: number, to: number][];
  constructor(size: number) { this.list = [[0, size]]; }
  take(n: number): number {
    for (let i = 0; i < this.list.length; i++) {
      const g = this.list[i];
      if (g[1] - g[0] < n) continue;
      const at = g[0];
      if ((g[0] += n) === g[1]) this.list.splice(i, 1);
      return at;
    }
    return -1;
  }
  give(at: number, n: number): void {
    if (!n) return;
    const L = this.list;
    let i = 0;
    while (i < L.length && L[i][0] < at) i++;
    const joins = i > 0 && L[i - 1][1] === at, meets = i < L.length && L[i][0] === at + n;
    if (joins && meets) { L[i - 1][1] = L[i][1]; L.splice(i, 1); } else if (joins) L[i - 1][1] += n; else if (meets) L[i][0] = at; else L.splice(i, 0, [at, at + n]);
  }
}

/** Parts of an index list to be drawn together. */
class Runs {
  start = new Int32Array(128);
  count = new Int32Array(128);
  n = 0;
  all = 0;
  private end = -1;
  clear(): void { this.n = this.all = 0; this.end = -1; }
  add(start: number, count: number): void {
    if (!count) return;
    this.all += count;
    if (start === this.end) this.count[this.n - 1] += count;
    else {
      if (this.n === this.start.length) { const a = new Int32Array(this.n * 2), b = new Int32Array(this.n * 2); a.set(this.start); b.set(this.count); this.start = a; this.count = b; }
      this.start[this.n] = start;
      this.count[this.n++] = count;
    }
    this.end = start + count;
  }
}

/** The three ways the picture draws a house: as it is, appearing, disappearing. The fourth list is for shadows and mirrors. */
const STEADY = 0, COMING = 1, GOING = 2, OTHER = 3;

/** Laid over the picture without touching the share of ambient light in its alpha (haze.ts), other than what the glass keeps back. */
function overlay(engine: AbstractEngine, draw: () => void): void {
  const e = engine as unknown as { _gl: WebGL2RenderingContext; applyStates(): void }, gl = e._gl;
  e.applyStates();
  gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE_MINUS_SRC_ALPHA);
  draw();
  gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
}

/** One pair of buffers. */
class Page {
  readonly verts: Gaps;
  readonly index: Gaps;
  /** steady, coming, going; for panes then the same three with the glass over them */
  readonly meshes: Mesh[] = [];
  readonly runs = [new Runs(), new Runs(), new Runs(), new Runs()];
  private readonly at: number[] = [];
  private readonly gl: WebGL2RenderingContext;
  private readonly vb: WebGLBuffer;
  private readonly ib: WebGLBuffer;
  readonly bytes: number;

  constructor(name: string, scene: Scene, material: Material, over: Material | null, readonly layout: Attribute[], nv: number, ni: number, rank: number, lists: () => void) {
    const engine = scene.getEngine(), gl = (this.gl = (engine as unknown as { _gl: WebGL2RenderingContext })._gl), T = gl.COPY_WRITE_BUFFER;
    this.verts = new Gaps(nv);
    this.index = new Gaps(ni);
    let bytes = 0;
    for (const a of layout) { this.at.push(bytes); bytes += a[2] * nv; }
    this.bytes = bytes + ni * 4;
    this.vb = gl.createBuffer()!;
    gl.bindBuffer(T, this.vb); gl.bufferData(T, bytes, gl.STATIC_DRAW);
    gl.bindBuffer(T, null);
    // WebGL wants to know from the start that a buffer is for indices; Babylon leaves no vertex array bound after this
    const list = engine.createIndexBuffer(new Uint32Array(1)), own = new WebGLDataBuffer(this.vb), buf = new Buffer(engine, own, false, 0, false, false, true);
    this.ib = list.underlyingResource as WebGLBuffer;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ni * 4, gl.STATIC_DRAW); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
    own.references = 1;
    const city = new BoundingInfo(new Vector3(X0 - 200, -60, Z0 - 200), new Vector3(X1 + 200, 420, Z1 + 200));
    for (let n = 0; n < (over ? 6 : 3); n++) {
      const k = n % 3, glass = n > 2, m = new Mesh(`houses ${name}${glass ? " over" : ""}${["", " coming", " going"][k]}`, scene);
      if (!n) {
        layout.forEach(([key, type, stride, size, normalized], i) => m.setVerticesBuffer(new VertexBuffer(engine, buf, key, false, false, stride, false, this.at[i], size, type, normalized, true, 1, i === 0), true, nv));
        m.setIndexBuffer(list, nv, ni, true);
        const g = m.geometry as Geometry & { _boundingInfo: BoundingInfo };
        g._boundingInfo = city;
        g.useBoundingInfoFromGeometry = true;
      } else this.meshes[0].geometry!.applyToMesh(m);
      // one program for all rooms, whether they are changing or not
      if (k || over) nearFade.set(m, [1, 0, -1][k]);
      if (over && !glass) roomSeen.add(m);
      m.setBoundingInfo(city);
      m.material = glass ? over : material;
      m.receiveShadows = true;
      m.isPickable = false;
      m.alwaysSelectAsActiveMesh = true;
      m.doNotSyncBoundingInfo = true;
      m.freezeWorldMatrix();
      m.setEnabled(k === STEADY);
      // the nearest first
      for (const s of m.subMeshes) Object.defineProperty(s, "_distanceToCamera", { get: () => (glass ? 1e4 : rank), set: () => {} });
      const mine = () => this.runs[view.pass === "picture" ? k : OTHER];
      byChoice(m, { pick: () => { lists(); return mine().n > 0; }, draw: (e) => { const r = mine(); if (glass) overlay(e, () => drawPieces(e, r.start, r.count, r.n)); else drawPieces(e, r.start, r.count, r.n); }, get drawn() { return mine().all / 3; } });
      this.meshes.push(m);
    }
  }

  /** Writes one attribute of `d`, or its index list, to its place; returns how many bytes that were. */
  write(d: MeshData, part: number, v: number, start: number): number {
    const { gl } = this, T = gl.COPY_WRITE_BUFFER;
    if (part < this.layout.length) {
      const [key, , stride] = this.layout[part], a = d.attributes[key].data;
      gl.bindBuffer(T, this.vb);
      gl.bufferSubData(T, this.at[part] + v * stride, a);
      gl.bindBuffer(T, null);
      return a.byteLength;
    }
    const I = d.index;
    for (let i = 0; i < I.length; i++) I[i] += v;
    gl.bindBuffer(T, this.ib);
    gl.bufferSubData(T, start * 4, I);
    gl.bindBuffer(T, null);
    return I.byteLength;
  }
}

/** Where a tile or a house lies in the buffers. `uses`: which part of its indices is for the picture, the finest map and the other maps (sink.ts). */
interface Span { page: Page; v: number; nv: number; start: number; count: number; uses: number[] }
const PICTURE = 0, FINEST = 2, MAPS = 4;
type Body = [walls: Span | null, glass: Span | null, panes: Span | null];

/** Forms of a house: part of its tile, level 0, level 0 with joinery. */
const TILED = 0, OWN = 1, FINE = 2;
interface House {
  i: number;
  /** around the walls towards the street; around everything */
  front: ArrayLike<number>;
  box: ArrayLike<number>;
  /** first index and count within the tile's level 1: walls, glass, and the walls for the sun */
  part: ArrayLike<number>;
  body: [null, Body | null, Body | null];
  asked: [boolean, boolean, boolean];
  now: number;
  next: number;
  /** its shadow falls on nothing that can be seen */
  dark: boolean;
}
interface Tile {
  id: string;
  i: number; j: number;
  dist: number;
  /** by level; level 0 stays empty */
  body: (Body | null)[];
  state: ("none" | "asked" | "there")[];
  fails: number;
  box: number[];
  houses: House[];
  /** the level on show (4: nothing yet) and the one that is about to replace it (-1: none) */
  now: number;
  next: number;
  /** nothing of it can be seen; its shadow falls on nothing that can be seen; from where and when that was asked */
  hidden: boolean;
  dark: boolean;
  asked: [x: number, z: number, sun: number];
}

interface Job { meshes: MeshData[]; group: number; body: Body; dist: () => number; mesh: number; part: number; done: (b: Body) => void }

const NOTHING = 4;
const away = (b: ArrayLike<number>, x: number, y: number, z: number): number => Math.hypot(Math.max(b[0] - x, 0, x - b[3]), Math.max(b[1] - y, 0, y - b[4]), Math.max(b[2] - z, 0, z - b[5]));

export class Houses {
  /** How far each form reaches, in metres: joinery, level 0, level 1, level 2. Whatever shows already stays a little longer. */
  readonly reach: { fine: number; own: number; one: number; two: number };
  /** Bytes for the graphics card per frame while one drives. */
  calmBytes = 1.5e6;
  /** ?thick: the maps of the sun get all that the picture gets, for comparing pictures. */
  private readonly thick = new URLSearchParams(location.search).has("thick");
  /** Tiles farther away than this aren't loaded at all: for tests. */
  limit = Infinity;
  private readonly tiles: Tile[] = [];
  private readonly order: Tile[];
  private readonly pages: Page[][][] = [0, 1, 2, 3].map(() => [[], [], []]);
  private readonly jobs: Job[] = [];
  /** tiles and houses that are changing right now, all together */
  private swap: (Tile | House)[] = [];
  private t = 0;
  private waiting = 0;
  private busy = 0;
  private calm = false;
  private rush = true;
  private turn = -1;
  private ticks = 0;
  private last = performance.now();
  /** where the shadow of something one metre high ends, and how often the sun has moved on */
  private readonly fall = new Vector3();
  private suns = 0;
  /** `view.horizon` has looked around from here: a picture has been drawn since the last jump */
  private looked = false;
  private readonly at = new Vector3(1e9, 0, 0);
  /** share of ROOM that this machine's reach needs */
  private readonly space: number;
  /** meshes for the changes whose programs are known to be there */
  private readonly sure = new Set<Mesh>();

  constructor(private readonly scene: Scene, private readonly pool: TilePool, private readonly material: FacadeMaterial, private readonly shadows: CascadedShadowGenerator | null, detail = 1) {
    this.reach = { fine: 27 * Math.min(1, detail + 0.1), own: 120 * detail, one: 500 * detail, two: 1400 * detail };
    for (let j = J0; j < J1; j++)
      for (let i = I0; i < I1; i++)
        this.tiles.push({ id: `${i}_${j}`, i, j, dist: 0, body: [null, null, null, null], state: ["none", "none", "none", "none"], fails: 0, box: [i * TILE, -60, j * TILE, (i + 1) * TILE, 420, (j + 1) * TILE], houses: [], now: NOTHING, next: -1, hidden: false, dark: false, asked: [NaN, 0, 0] });
    this.order = [...this.tiles];
    // made now, they don't hold up anything later
    this.space = Math.min(1, 0.25 + 0.75 * detail);
    ROOM.forEach((kinds, group) => kinds.forEach((_, kind) => this.page(group, kind, 0, 0)));
  }

  /** Houses drawn with their joinery now, and at level 0. */
  get count(): [number, number] {
    const n: [number, number] = [0, 0];
    for (const t of this.tiles) for (const h of t.houses) if (h.now) n[h.now === FINE ? 0 : 1]++;
    return n;
  }
  /** Buffers in use and their size in megabytes. */
  get stats(): { pages: number; mb: number; jobs: number } {
    const p = this.pages.flat(2);
    return { pages: p.length, mb: Math.round(p.reduce((a, q) => a + q.bytes, 0) / 1e6), jobs: this.jobs.length };
  }
  /** The houses along the street are there. */
  get around(): boolean {
    return this.tiles.every((t) => t.dist > 110 || t.now === 1 || t.fails > 2);
  }
  get settled(): boolean {
    return this.calm;
  }

  update(x: number, y: number, z: number): void {
    const now = performance.now(), dt = Math.min(0.1, (now - this.last) / 1000), R = this.reach;
    this.last = now;
    // after a jump across town everything is new: no limit to what a frame may bring, and nothing to dissolve
    const leap = Math.hypot(x - this.at.x, z - this.at.z) > 60, jump = (this.rush ||= leap);
    this.at.set(x, y, z);
    for (const t of this.tiles) t.dist = away(t.box, x, y, z);
    if (leap) this.finish();
    if (leap || this.ticks++ % 32 === 0) this.order.sort((a, b) => a.dist - b.dist);
    if (leap) this.looked = false;
    this.shade();
    this.upload();
    this.prepare();
    if (this.swap.length) this.fade(dt);
    const change: (Tile | House)[] = [], still = !this.swap.length;
    let calm = still && !this.jobs.length;
    for (const t of this.tiles) {
      const n = t.now, d = t.dist, want = d < R.one * (n === 1 ? 1.12 : 1) ? 1 : d < R.two * (n < 3 ? 1.1 : 1) ? 2 : 3;
      if (d > this.limit) continue;
      if (t.fails < 3) {
        // the coarse one always stays
        if (t.state[3] === "none") this.ask(t, 3);
        if (want < 3 && t.state[want] === "none") this.ask(t, want);
        if (t.state[want] !== "there") calm = false;
      }
      if (t.next < 0) {
        const best = [want, want + 1, want + 2, want - 1, want - 2].find((l) => l > 0 && l < 4 && t.state[l] === "there") ?? NOTHING;
        if (best !== n) {
          calm = false;
          const own = n === 1 ? t.houses.filter((h) => h.now !== TILED || h.next >= 0) : [];
          if (n === NOTHING || jump) { for (const h of own) h.now = TILED; t.now = best; }
          else if (still && own.length) for (const h of own) { h.next = TILED; change.push(h); }
          else if (still) { t.next = best; change.push(t); }
        }
      }
      for (const l of [1, 2]) if (l !== t.now && l !== t.next && l !== want && t.state[l] === "there" && d > (l === 1 ? R.one : R.two) * 1.25) this.drop(t, l);
      if (t.now === 1 && t.next < 0 && d < R.own * 1.4) calm = this.near(t, x, y, z, change, jump, still) && calm;
    }
    if (change.length) {
      this.swap = change;
      this.t = 0;
      this.setFade();
    }
    this.calm = calm && !change.length && !this.waiting;
    if (this.calm) this.rush = false;
  }

  /** The houses of a tile that shows level 1: which form each should have. True when all have it. */
  private near(t: Tile, x: number, y: number, z: number, change: (Tile | House)[], jump: boolean, still: boolean): boolean {
    const R = this.reach, own: [number, House][] = [], fine: [number, House][] = [], fast = view.speed > 16;
    let calm = true;
    for (const h of t.houses) {
      const d = away(h.box, x, y, z), f = d < R.fine * 2 ? away(h.front, x, y, z) : Infinity;
      // whoever races past doesn't see any joinery
      const want = f < R.fine * (h.now === FINE ? 1.4 : 1) && (!fast || h.now === FINE) ? FINE : d < R.own * (h.now === TILED ? 1 : 1.12) ? OWN : TILED;
      if (want >= OWN && !h.body[OWN] && !h.asked[OWN]) own.push([d, h]);
      if (want === FINE && !h.body[FINE] && !h.asked[FINE]) fine.push([f, h]);
      if (h.next < 0) {
        const best = h.body[want] ? want : want && h.body[OWN] ? OWN : TILED;
        if (best !== h.now && (jump || still)) { if (jump) h.now = best; else { h.next = best; change.push(h); } }
        if (h.next < 0) for (const [k, far] of [[OWN, d > R.own * 1.3], [FINE, f > R.fine * 1.7]] as const) if (far && h.body[k] && h.now !== k) { this.free(h.body[k]); h.body[k] = null; }
      }
      if (h.now !== want) calm = false;
    }
    if (own.length && this.busy < 4) this.askHouses(t, own, OWN, 10);
    if (fine.length && this.busy < 5) this.askHouses(t, fine, FINE, 3);
    return calm;
  }

  // ------------------------------------------------------------------------------------------------ fetching

  private ask(t: Tile, level: number): void {
    t.state[level] = "asked";
    this.waiting++;
    const wanted = level === 3 ? () => t.dist + 300 : () => (t.dist < (level === 1 ? this.reach.one : this.reach.two) * 1.2 ? t.dist + 40 * (level - 1) : Infinity);
    void this.pool.request({ type: "buildings", url: `data/buildings/${t.id}.json`, lod: level as 1 | 2 | 3, ask: { rows: level === 1, at: [t.i * TILE, t.j * TILE] } }, wanted).then((d) => {
      this.waiting--;
      if (!d) { t.state[level] = "none"; if (wanted() < Infinity) t.fails++; return; }
      const table = d.find((m) => m.name === "table")?.attributes.table.data;
      this.put(d.filter((m) => m.name !== "table"), level, () => t.dist, (b) => {
        t.body[level] = b.some((e) => e) ? b : null;
        t.state[level] = "there";
        if (level === 1 && table) this.rows(t, table);
        else if (level === 3) this.fit(t, d);
        t.asked[0] = NaN;
      });
    });
  }

  private askHouses(t: Tile, list: [number, House][], form: number, most: number): void {
    list.sort((a, b) => a[0] - b[0]);
    const some = list.slice(0, most).map((e) => e[1]), first = list[0][0];
    for (const h of some) h.asked[form] = true;
    this.busy++;
    this.waiting++;
    const there = () => t.state[1] === "there" && t.houses.includes(some[0]);
    void this.pool.request({ type: "buildings", url: `data/buildings/${t.id}.json`, lod: 0, ask: { ids: some.map((h) => h.i), fine: form === FINE, at: [t.i * TILE, t.j * TILE] } }, () => (there() && t.dist < this.reach.own * 1.4 ? first : Infinity)).then((d) => {
      this.busy--;
      this.waiting--;
      for (const h of some) {
        const mine = d?.filter((m) => m.name.endsWith(` ${h.i}`));
        // nothing came for a house that is there: don't ask again
        if (!mine?.length || !there()) { h.asked[form] = !!d && !mine?.length; continue; }
        this.put(mine, 0, () => away(h.box, this.at.x, this.at.y, this.at.z), (b) => { h.asked[form] = false; if (there()) h.body[form] = b; else this.free(b); });
      }
    });
  }

  private rows(t: Tile, a: ArrayLike<number>): void {
    const T = Array.from(a);
    t.houses = [];
    for (let k = 0; k < T.length; k += ROW) {
      const box = T.slice(k + 7, k + 13), front = T.slice(k + 1, k + 7);
      if (!(box[3] > box[0])) continue;
      for (const b of [box, front]) for (const c of [0, 3]) { b[c] += t.i * TILE; b[c + 2] += t.j * TILE; }
      t.houses.push({ i: T[k], front, box, part: T.slice(k + 13, k + 19), body: [null, null, null], asked: [false, false, false], now: TILED, next: -1, dark: false });
      for (let c = 0; c < 3; c++) { t.box[c] = Math.min(t.box[c], box[c]); t.box[c + 3] = Math.max(t.box[c + 3], box[c + 3]); }
    }
  }

  /** The box around a tile, with room for what the finer levels add. */
  private fit(t: Tile, d: MeshData[]): void {
    const b = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    for (const m of d) { const p = m.attributes.position?.data; if (p) for (let i = 0; i < p.length; i++) { const c = i % 3; if (p[i] < b[c]) b[c] = p[i]; if (p[i] > b[c + 3]) b[c + 3] = p[i]; } }
    if (b[3] > b[0]) t.box = [b[0] - 2, b[1] - 1, b[2] - 2, b[3] + 2, b[4] + 4, b[5] + 2];
  }

  private drop(t: Tile, level: number): void {
    t.asked[0] = NaN;
    if (level === 1) { for (const h of t.houses) { this.free(h.body[OWN]); this.free(h.body[FINE]); } t.houses = []; }
    this.free(t.body[level]);
    t.body[level] = null;
    t.state[level] = "none";
  }

  // ------------------------------------------------------------------------------------------------ buffers

  private free(b: Body | null): void {
    for (const s of b ?? []) if (s) { s.page.verts.give(s.v, s.nv); s.page.index.give(s.start, s.count); }
  }

  private place(d: MeshData, group: number, kind: number): Span {
    const nv = d.vertexCount, count = d.index.length, list = this.pages[group][kind], uses = (d as HouseMesh).uses;
    for (const page of list) {
      const v = page.verts.take(nv);
      if (v < 0) continue;
      const start = page.index.take(count);
      if (start >= 0) return { page, v, nv, start, count, uses };
      page.verts.give(v, nv);
    }
    const page = this.page(group, kind, nv, count);
    return { page, v: page.verts.take(nv), nv, start: page.index.take(count), count, uses };
  }

  private page(group: number, kind: number, nv: number, count: number): Page {
    const list = this.pages[group][kind], size = Math.max(ROOM[group][kind] * (group < 3 ? this.space : 1), nv);
    const page = new Page(`${["near", "1", "2", "3"][group]} ${NAMES[kind]} ${list.length}`, this.scene, this.material, kind === PANES ? this.material.panes : null, kind ? [...BASE, ...GLASS] : BASE, size, Math.max(Math.ceil(size * 1.55), count), group * 10 + kind * 5 + list.length, () => this.lists());
    // near by, the walls' plain forms close the windows as well
    if (kind === 0 || group > 1 || (this.thick && kind !== PANES)) this.shadows?.addShadowCaster(page.meshes[STEADY]);
    list.push(page);
    return page;
  }

  private put(meshes: MeshData[], group: number, dist: () => number, done: (b: Body) => void): void {
    this.jobs.push({ meshes, group, dist, body: [null, null, null], mesh: 0, part: -1, done });
  }

  /** Hands what has arrived to the graphics card, a little in every frame, the nearest first. */
  private upload(): void {
    if (!this.jobs.length) return;
    let left = this.rush ? 64e6 : this.calmBytes;
    if (this.jobs.length > 1) {
      // the one that has been begun goes on
      const first = this.jobs[0].mesh || this.jobs[0].part >= 0 ? this.jobs.shift() : null;
      this.jobs.sort((a, b) => a.dist() - b.dist());
      if (first) this.jobs.unshift(first);
    }
    while (left > 0 && this.jobs.length) {
      const j = this.jobs[0], d = j.meshes[j.mesh];
      if (!d) { this.jobs.shift(); j.done(j.body); continue; }
      const kind = d.name.startsWith(NAMES[PANES]) ? PANES : d.attributes.fwin ? 1 : 0;
      if (j.part < 0) { j.body[kind] = this.place(d, j.group, kind); j.part = 0; }
      const s = j.body[kind]!;
      left -= s.page.write(d, j.part, s.v, s.start);
      if (++j.part > s.page.layout.length) { j.mesh++; j.part = -1; }
    }
    if (this.jobs.length && !this.jobs[0].meshes[this.jobs[0].mesh]) { const j = this.jobs.shift()!; j.done(j.body); }
  }

  // ------------------------------------------------------------------------------------------------ from one form to the next

  private changing(k: number, f: (m: Mesh) => void): void {
    for (const p of this.pages.flat(2)) for (let i = k; i < p.meshes.length; i += 3) f(p.meshes[i]);
  }

  private setFade(): void {
    // the shader compares the same noise with both: what the one leaves out, the other draws
    for (const [k, v] of [[COMING, this.t], [GOING, this.t - 1]] as const) this.changing(k, (m) => { nearFade.set(m, v); if (!m.isEnabled()) m.setEnabled(true); m.resetDrawCache(); });
  }

  /** Asking Babylon whether a mesh can be drawn takes a while: one per frame, once. */
  private prepare(): void {
    for (const p of this.pages.flat(2)) for (const m of p.meshes) {
      if (m === p.meshes[STEADY] || this.sure.has(m)) continue;
      if (m.isReady(true)) this.sure.add(m);
      return;
    }
  }

  /** What changes dissolves: each pixel shows the one or the other, more and more of them the new one. */
  private fade(dt: number): void {
    if (this.t === 0 && this.sure.size < this.pages.flat(2).reduce((a, p) => a + p.meshes.length - 1, 0)) return;
    this.t += dt / 0.35;
    if (this.t >= 1) this.finish(); else this.setFade();
  }

  private finish(): void {
    for (const c of this.swap) { if (c.next >= 0) c.now = c.next; c.next = -1; }
    this.swap = [];
    for (const k of [COMING, GOING]) this.changing(k, (m) => m.setEnabled(false));
  }

  // ------------------------------------------------------------------------------------------------ what a pass draws

  /**
   * Which tiles can't be seen, and whose shadow falls only where nobody looks: behind other houses or hills. Asked a few at a time, from ever new places,
   * with enough room that the answers hold until the next time.
   */
  private shade(): void {
    const { x, z } = this.at, sun = this.shadows?.getLight().getShadowDirection(), H = view.horizon;
    if (sun) {
      const down = Math.max(0.04, -sun.y), fx = sun.x / down, fz = sun.z / down;
      if (Math.hypot(fx - this.fall.x, fz - this.fall.z) > 0.03 * Math.hypot(fx, fz) + 0.01) { this.fall.set(fx, 0, fz); this.suns++; }
    }
    if (!this.looked) { for (const t of this.tiles) { t.hidden = t.dark = false; t.asked[0] = NaN; for (const h of t.houses) h.dark = false; } return; }
    if (!H || view.off || this.thick) return;
    let most = this.rush ? Infinity : 20;
    for (const t of this.order) {
      const A = t.asked, step = t.dist < 300 ? 5 : 14, moved = Math.hypot(x - A[0], z - A[1]);
      if (moved < step && A[2] === this.suns) continue;
      if (most-- <= 0) break;
      const B = t.box, slack = step * 1.6;
      t.asked = [x, z, this.suns];
      t.hidden = H.hides(B[0], B[1], B[2], B[3], B[4] + slack * 0.15, B[5], slack);
      t.dark = this.unseen(B, slack, 30);
      for (const h of t.houses) h.dark = t.dark || this.unseen(h.box, slack, 10);
    }
  }

  /** Does the shadow of this box fall on nothing that can be seen? `drop`: how far below its foot there may still be ground in its way. */
  private unseen(b: ArrayLike<number>, slack: number, drop: number): boolean {
    const h = Math.min(b[4] - b[1] + drop, 260), dx = (this.fall.x * h) / 2, dz = (this.fall.z * h) / 2, H = view.horizon!;
    // in two halves, the second one lower
    for (let i = 0; i < 2; i++) {
      const x0 = b[0] + dx * i, x1 = b[3] + dx * i, z0 = b[2] + dz * i, z1 = b[5] + dz * i;
      if (!H.hides(Math.min(x0, x0 + dx), b[1] - drop, Math.min(z0, z0 + dz), Math.max(x1, x1 + dx), b[4] + slack * 0.15 - (i * h) / 2, Math.max(z1, z1 + dz), slack)) return false;
    }
    return true;
  }

  private lists(): void {
    if (view.turn === this.turn) return;
    this.turn = view.turn;
    if (view.pass === "picture") this.looked = true;
    const picture = view.pass === "picture", map = view.map, k = picture ? STEADY : OTHER, whole = map < 0 || this.thick;
    for (const g of this.pages) for (const l of g) for (const p of l) { if (picture) for (let i = 0; i < 3; i++) p.runs[i].clear(); else p.runs[OTHER].clear(); }
    const all = (b: Body | null, to: number, use: number) => { if (b) for (const s of b) if (s) s.page.runs[to].add(s.start + s.uses[use], s.uses[use + 1]); };
    for (const t of this.order) {
      const b = t.box;
      if (t.now === NOTHING || (map >= 0 ? t.dark : !picture && t.hidden) || !view.sees(b[0], b[1], b[2], b[3], b[4], b[5])) continue;
      // the mirror of the cars, and the widest map
      if (!picture && (map === 3 || map < 0) && t.state[3] === "there") { all(t.body[3], k, PICTURE); continue; }
      if (picture && t.next >= 0) { all(t.body[t.now], GOING, PICTURE); all(t.body[t.next], COMING, PICTURE); continue; }
      const one = t.body[1];
      if (t.now !== 1 || !one) { all(t.body[t.now], k, whole ? PICTURE : MAPS); continue; }
      const [walls, glass] = one, form = (h: House, f: number, to: number) => {
        // level 0 stands farther off than the finest map reaches: only what is large throws a shadow into it
        if (f) { all(h.body[f], to, whole ? PICTURE : map === 0 && f === FINE ? FINEST : MAPS); return; }
        const p = h.part;
        if (!whole) { if (walls) walls.page.runs[to].add(walls.start + p[4], p[5]); return; }
        if (walls) walls.page.runs[to].add(walls.start + p[0], p[1]);
        if (glass) glass.page.runs[to].add(glass.start + p[2], p[3]);
      };
      for (const h of t.houses) {
        const c = h.box;
        if ((map >= 0 && h.dark) || !view.sees(c[0], c[1], c[2], c[3], c[4], c[5])) continue;
        if (picture && h.next >= 0) { form(h, h.now, GOING); form(h, h.next, COMING); } else form(h, map === 2 ? TILED : h.now, k);
      }
    }
  }
}
