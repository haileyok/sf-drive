import { Buffer, VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import type { DataBuffer } from "@babylonjs/core/Buffers/dataBuffer";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Constants } from "@babylonjs/core/Engines/constants";
import { ShaderStore } from "@babylonjs/core/Engines/shaderStore";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { ThinEngine } from "@babylonjs/core/Engines/thinEngine";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import type { Effect } from "@babylonjs/core/Materials/effect";
import type { Material } from "@babylonjs/core/Materials/material";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { Geometry } from "@babylonjs/core/Meshes/geometry";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { WebGLDataBuffer } from "@babylonjs/core/Meshes/WebGL/webGLDataBuffer";
import type { Scene } from "@babylonjs/core/scene";
import "@babylonjs/core/Shaders/shadowMap.vertex";
import { I0, I1, J0, J1, TILE, X0, X1, Z0, Z1 } from "../core/extent";
import type { MeshData } from "../core/sfm";
import { facing, GROUPS, lit, NOON, PAIRS, UNIT } from "./facing";
import type { HouseMesh } from "./sink";
import { trouble } from "../core/report";
import { byChoice, runs, view } from "../core/view";
import type { TilePool } from "../world/tilePool";
import { type FacadeMaterial, nearFade, roomSeen } from "./material";
import { PLACE_GLSL } from "./pack";
import { LIST, PER, ROOM } from "./space";
import { BLOCK, HOUSES, ROW } from "./types";

/*
 * The vertices of all houses lie in a few large buffers, whatever their level of detail, their indices in a few lists for each, and one call per list draws those that a pass sees: some twenty
 * calls for the city. What is drawn is a matter of lists, so every house near the camera can have its own level.
 *
 * Tiles far away are drawn as a whole, at level 3 or 2. A tile at level 1 knows where in its triangles each house lies; a house next to the
 * camera is left out there and drawn from triangles of its own instead: level 0, or with all its joinery (relief.ts).
 *
 * Shops with joinery can be looked into. Their panes are drawn twice: first the room, a picture that writes the depth of its walls and floor, then,
 * over everything that stands in it, the glass with what it mirrors. Neither throws a shadow. From afar room and glass are one picture.
 *
 * The maps of the sun get plainer forms (sink.ts), and only of houses whose shadow falls on something that can be seen from here.
 *
 * What looks away from the eye, or from the sun, isn't drawn at all: the triangles are sorted by where they look (facing.ts), house by house, block by block or tile by tile.
 */

/** Walls and glass: two shaders of one material. Panes to look through: two more. */
const NAMES = ["facade", "facade_glass", "facade_panes"] as const;
const PANES = 2;
type Attribute = [name: string, type: number, bytes: number, size: number, normalized: boolean];
/** See pack.ts; `far`: from level 1 on. */
const base = (far: boolean): Attribute[] => [["position", Constants.UNSIGNED_SHORT, 8, 4, false], ["normal", Constants.BYTE, 4, 4, true], far ? ["fuv", Constants.SHORT, 4, 2, false] : ["fuv", Constants.FLOAT, 8, 2, false], ["ftint", Constants.UNSIGNED_BYTE, 4, 4, true], ["fdat", Constants.UNSIGNED_BYTE, 4, 4, true]];
const GLASS: Attribute[] = [["ftrim", Constants.UNSIGNED_BYTE, 4, 4, true], ["fwin", Constants.UNSIGNED_BYTE, 4, 4, true], ["fwin2", Constants.UNSIGNED_BYTE, 4, 4, true]];
// The sun's maps have to know where the packed vertices are. Everybody else's have three numbers, and the card adds a one.
{
  const S = ShaderStore.ShadersStore, name = "shadowMapVertexShader", from = ["attribute vec3 position;", "vec3 positionUpdated=position;"];
  if (from.some((t) => !S[name].includes(t))) throw new Error("Babylon's shadowMap.vertex has changed, see houses.ts");
  S[name] = S[name].replace(from[0], () => `attribute vec4 position;${PLACE_GLSL}`).replace(from[1], () => "vec3 positionUpdated=housePlace(position,0.0);");
}

/** What of a buffer is free. */
class Gaps {
  private readonly list: [from: number, to: number][];
  constructor(private readonly size: number) { this.list = [[0, size]]; }
  /** share that is taken */
  get used(): number { return 1 - this.list.reduce((a, g) => a + g[1] - g[0], 0) / this.size; }
  /** The large ones lie at the other end, or the small ones would leave no room between them that is large enough. */
  take(n: number): number {
    if (n > this.size * 0.04) {
      for (let i = this.list.length - 1; i >= 0; i--) {
        const g = this.list[i];
        if (g[1] - g[0] < n) continue;
        if ((g[1] -= n) === g[0]) this.list.splice(i, 1);
        return g[1];
      }
      return -1;
    }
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

/** Parts of an index list to be drawn together: how many indices, and at which byte they begin, as the graphics card wants it. */
class Runs {
  at = new Int32Array(128);
  count = new Int32Array(128);
  n = 0;
  all = 0;
  private end = -1;
  /** nothing between the last piece and the next may be drawn */
  private apart = true;
  clear(): void { this.n = this.all = 0; this.end = -1; this.apart = true; }
  /** What comes next belongs to something else. */
  part(): void { this.apart = true; }
  add(start: number, count: number): void {
    if (!count) return;
    this.all += count;
    if (start === this.end) this.count[this.n - 1] += count;
    else {
      if (this.n === this.at.length) { const a = new Int32Array(this.n * 2), b = new Int32Array(this.n * 2); a.set(this.at); b.set(this.count); this.at = a; this.count = b; }
      this.at[this.n] = start * 4;
      this.count[this.n++] = count;
    }
    this.end = start + count;
    this.apart = false;
  }
  /**
   * Of the triangles that begin at `start` those of the groups `see` has from place `at` on (how many numbers, then pairs). C: where in them each group begins, from place `o` on, `step`
   * numbers for each. What looks away and lies between two pieces of one tile or house is drawn as well where that is cheaper than one piece more.
   */
  faces(start: number, C: Uint32Array, o: number, step: number, see: Uint8Array, at: number, bridge: number): void {
    for (let i = at + 1, n = see[at] + at; i <= n; i += 2) {
      const a = C[o + see[i] * step], b = C[o + see[i + 1] * step], gap = start + a - this.end;
      if (a === b) continue;
      if (gap > 0 && gap <= bridge && !this.apart) { this.count[this.n - 1] += gap; this.all += gap; this.end += gap; }
      this.add(start + a, b - a);
    }
  }
  /** The same for the houses h0 to h1 - 1 of a block. */
  some(start: number, C: Uint32Array, o: number, h0: number, h1: number, see: Uint8Array, at: number): void {
    const n = see[at] + at;
    for (let i = at + 1; i <= n; i += 2)
      for (let q = o + see[i] * HOUSES, e = o + see[i + 1] * HOUSES; q < e; q += HOUSES) this.add(start + C[q + h0], C[q + h1] - C[q + h0]);
  }
  draw(gl: WebGL2RenderingContext): void {
    if (multi === undefined) multi = gl.getExtension("WEBGL_multi_draw") as MultiDraw | null;
    runs.n += this.n;
    if (multi) multi.multiDrawElementsWEBGL(gl.TRIANGLES, this.count, 0, gl.UNSIGNED_INT, this.at, 0, this.n);
    else for (let i = 0; i < this.n; i++) gl.drawElements(gl.TRIANGLES, this.count[i], gl.UNSIGNED_INT, this.at[i]);
  }
}
interface MultiDraw { multiDrawElementsWEBGL(mode: number, counts: Int32Array, co: number, type: number, offsets: Int32Array, oo: number, n: number): void }
let multi: MultiDraw | null | undefined;

/** The three ways the picture draws a house: as it is, appearing, disappearing. Then the lists of the sun's four maps, and that of the cars' mirror. */
const STEADY = 0, COMING = 1, GOING = 2, MAP = 3, MIRROR = 7;

/** Laid over the picture without touching the share of ambient light in its alpha (haze.ts), other than what the glass keeps back. */
function overlay(engine: AbstractEngine, draw: () => void): void {
  const e = engine as unknown as { _gl: WebGL2RenderingContext; applyStates(): void }, gl = e._gl;
  e.applyStates();
  gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE_MINUS_SRC_ALPHA);
  draw();
  gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
}

/** Bytes of a buffer in `Ferry`, and after how many frames the card is done with one. */
const BOAT = 1 << 20, LINE = 8;
/**
 * What is written into a large buffer goes through a small one: collected here, written there while the graphics card has nothing to do with it, then copied over by the card itself, just those bytes. Writing
 * into a buffer that pictures on their way still draw from makes a browser on a Mac (ANGLE's BufferMtl::setSubDataImpl) set up another one of its full size and have all the rest copied, for every single write.
 */
class Ferry {
  private readonly boats: { b: WebGLBuffer; used: number }[] = [];
  private readonly hold = new Uint8Array(BOAT);
  private full = 0;
  /** to which buffer, to which byte, from which, how many */
  private readonly load: [WebGLBuffer, number, number, number][] = [];
  constructor(private readonly gl: WebGL2RenderingContext) {}

  /** Takes on up to `most` bytes of `a` from byte `from` on, for byte `at` of a buffer; returns how many that were. */
  take(to: WebGLBuffer, at: number, a: ArrayBufferView, from: number, most: number, frame: number): number {
    if (this.full === BOAT) this.leave(frame);
    const n = Math.min(a.byteLength - from, most & ~3, BOAT - this.full);
    this.hold.set(new Uint8Array(a.buffer, a.byteOffset + from, n), this.full);
    this.load.push([to, at, this.full, n]);
    this.full += n;
    return n;
  }

  /** All of it goes to the card. */
  leave(frame: number): void {
    if (!this.full) return;
    const { gl, boats } = this, R = gl.COPY_READ_BUFFER, W = gl.COPY_WRITE_BUFFER;
    // in one that the card is done with
    let boat = boats[0];
    if (boat && boat.used <= frame - LINE) { boats.shift(); gl.bindBuffer(R, boat.b); }
    else { boat = { b: gl.createBuffer()!, used: 0 }; gl.bindBuffer(R, boat.b); gl.bufferData(R, BOAT, gl.STREAM_DRAW); }
    gl.bufferSubData(R, 0, this.hold, 0, this.full);
    for (const [to, at, from, n] of this.load) { gl.bindBuffer(W, to); gl.copyBufferSubData(R, W, from, at, n); }
    gl.bindBuffer(R, null); gl.bindBuffer(W, null);
    this.load.length = this.full = 0;
    boat.used = frame;
    boats.push(boat);
  }

  /** While a place was loading there were many. */
  rest(): void { if (this.boats.length > LINE * 2) this.gl.deleteBuffer(this.boats.shift()!.b); }
}

/** By program: where it has its attributes. */
const places = new WeakMap<Effect, string>();
/**
 * An index buffer for a few tiles or for many houses. We keep the list as well, and when something has been added to it, all of it is sent once more, into fresh memory. For after every change a browser on a
 * Mac goes through a whole index buffer, number by number, before it draws from it; and if it was the card that wrote it, it first waits until the card has nothing left to do: four or five pictures.
 */
class Bundle {
  readonly gaps: Gaps;
  readonly list: Uint32Array;
  /** by what a pass draws, see STEADY to MIRROR */
  readonly runs = Array.from({ length: 8 }, () => new Runs());
  /** how often something was added, and how often that had been when it was sent last */
  added = 0;
  sent = 0;
  private readonly buffer: DataBuffer;
  /** by where a program has its attributes */
  private readonly arrays = new Map<string, WebGLVertexArrayObject>();

  constructor(private readonly engine: ThinEngine, size: number) {
    this.gaps = new Gaps(size);
    this.list = new Uint32Array(size);
    this.buffer = engine.createIndexBuffer(this.list);
  }

  send(gl: WebGL2RenderingContext): void {
    const T = gl.COPY_WRITE_BUFFER;
    gl.bindBuffer(T, this.buffer.underlyingResource as WebGLBuffer);
    gl.bufferData(T, this.list, gl.STATIC_DRAW);
    gl.bindBuffer(T, null);
    this.sent = this.added;
  }

  /** From now on the engine draws from this list, with the vertices of `m`. */
  bind(effect: Effect, where: string, m: Mesh): void {
    const e = this.engine;
    let a = this.arrays.get(where);
    if (!a) {
      this.arrays.set(where, (a = e.recordVertexArrayObject(m.geometry!.getVertexBuffers()!, this.buffer, effect)));
      // that leaves none bound, without saying so
      (e as unknown as { _cachedVertexArrayObject: null })._cachedVertexArrayObject = null;
    }
    e.bindVertexArrayObject(a, this.buffer);
  }
}

/** One buffer of vertices, and the index lists for it. */
class Page {
  readonly verts: Gaps;
  readonly bundles: Bundle[] = [];
  /** steady, coming, going; for panes then the same three with the glass over them */
  readonly meshes: Mesh[] = [];
  /** by what is drawn: how many pieces, and how many indices */
  private readonly n = new Int32Array(8);
  private readonly all = new Int32Array(8);
  private readonly at: number[] = [];
  private readonly gl: WebGL2RenderingContext;
  private readonly vb: WebGLBuffer;
  private readonly size: number;
  /** whether it is in the maps of the sun */
  casts = false;

  /** `ni`: indices there is room for in all, `one`: in one list. */
  constructor(readonly name: string, scene: Scene, material: Material, over: Material | null, readonly layout: Attribute[], nv: number, private readonly ni: number, private readonly one: number, rank: number, lists: () => void) {
    const engine = scene.getEngine(), gl = (this.gl = (engine as unknown as { _gl: WebGL2RenderingContext })._gl), T = gl.COPY_WRITE_BUFFER;
    this.verts = new Gaps(nv);
    let bytes = 0;
    for (const a of layout) { this.at.push(bytes); bytes += a[2] * nv; }
    this.size = bytes;
    this.vb = gl.createBuffer()!;
    gl.bindBuffer(T, this.vb); gl.bufferData(T, bytes, gl.STATIC_DRAW);
    gl.bindBuffer(T, null);
    // Babylon wants an index list, but what is drawn is in the bundles
    const list = engine.createIndexBuffer(new Uint32Array(3)), own = new WebGLDataBuffer(this.vb), buf = new Buffer(engine, own, false, 0, false, false, true);
    own.references = 1;
    const city = new BoundingInfo(new Vector3(X0 - 200, -60, Z0 - 200), new Vector3(X1 + 200, 420, Z1 + 200)), { all } = this;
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
      const now = () => (view.pass === "picture" ? k : view.map < 0 ? MIRROR : MAP + view.map);
      // the maps and the mirror have one list for all: only what stays draws it
      byChoice(m, { pick: () => { lists(); return (!k || view.pass === "picture") && this.n[now()] > 0; }, draw: (e) => { const to = now(); if (glass) overlay(e, () => this.draw(e, to)); else this.draw(e, to); }, get drawn() { return all[now()] / 3; } });
      this.meshes.push(m);
    }
  }

  /** One call for each list that this pass sees anything of. */
  private draw(engine: AbstractEngine, to: number): void {
    const e = engine as unknown as { applyStates(): void; _reportDrawCall(): void; _currentEffect: Effect | null }, effect = e._currentEffect;
    if (!effect || !this.n[to]) return;
    let where = places.get(effect);
    if (where === undefined) places.set(effect, (where = this.layout.map((a) => effect.getAttributeLocationByName(a[0])).join()));
    e.applyStates();
    for (const b of this.bundles) {
      if (!b.runs[to].n) continue;
      b.bind(effect, where, this.meshes[0]);
      e._reportDrawCall();
      b.runs[to].draw(this.gl);
    }
  }

  clear(to: number): void { for (const b of this.bundles) b.runs[to].clear(); }
  /** Whoever has made the lists says so; returns how many pieces they are. */
  count(to: number): number {
    let n = 0, all = 0;
    for (const b of this.bundles) { n += b.runs[to].n; all += b.runs[to].all; }
    this.all[to] = all;
    return (this.n[to] = n);
  }

  /** Room for so many indices in one of the lists, the first ones first. */
  room(n: number): [Bundle, number] | null {
    let size = 0;
    for (const b of this.bundles) { const at = b.gaps.take(n); if (at >= 0) return [b, at]; size += b.list.length; }
    // what is lost at the end of each is made up for
    if (size >= this.ni * 1.5 + this.one) return null;
    const b = new Bundle(this.meshes[0].getEngine() as unknown as ThinEngine, Math.max(this.one, Math.ceil(n / 65536) * 65536));
    this.bundles.push(b);
    return [b, b.gaps.take(n)];
  }

  get bytes(): number { return this.size + this.bundles.reduce((a, b) => a + b.list.byteLength, 0); }
  /** In percent of what the page was made for: vertices, indices. Then how many lists, and how full those are. */
  get used(): string {
    const n = this.bundles.reduce((a, b) => a + b.gaps.used * b.list.length, 0);
    return `${Math.round(this.verts.used * 100)}% ${Math.round((n / this.ni) * 100)}% ${this.bundles.length}x${Math.round((400 * n) / Math.max(1, this.bytes - this.size))}%`;
  }

  /** Has one attribute of `d` written to its place, from byte `from` on and at most `most` bytes; returns how many bytes that were. */
  write(ferry: Ferry, d: MeshData, part: number, v: number, from: number, most: number, frame: number): number {
    return ferry.take(this.vb, this.at[part] + v * this.layout[part][2] + from, this.part(d, part), from, most, frame);
  }
  part(d: MeshData, part: number) { return d.attributes[this.layout[part][0]].data; }
}

/**
 * Index lists count from the first vertex of their buffer, and which one that is turns out only when there is room for them. Adding it to a hundred thousand numbers takes a
 * browser without a compiler longer than everything else here, so somebody else does it. If he can't, it is done here.
 */
class Shifter {
  private worker: Worker | null = null;
  private up = false;
  private next = 0;
  private readonly back = new Map<number, (lists: Uint32Array[]) => void>();

  constructor() {
    const work = "onmessage=(e)=>{const{id,lists,by}=e.data;lists.forEach((a,k)=>{const v=by[k];for(let i=0;i<a.length;i++)a[i]+=v});postMessage({id,lists},lists.map((a)=>a.buffer))}";
    try {
      const w = (this.worker = new Worker(URL.createObjectURL(new Blob([work], { type: "text/javascript" }))));
      w.onmessage = (e: MessageEvent<{ id: number; lists: Uint32Array[] }>) => { this.up = true; this.back.get(e.data.id)?.(e.data.lists); this.back.delete(e.data.id); };
      // nothing is entrusted to him before he has answered once
      w.postMessage({ id: -1, lists: [], by: [] });
    } catch (e) { console.warn("houses: no helper,", e); }
  }

  run(lists: Uint32Array[], by: number[], done: (lists: Uint32Array[]) => void): void {
    if (this.up) { this.back.set(++this.next, done); this.worker!.postMessage({ id: this.next, lists, by }, lists.map((a) => a.buffer as ArrayBuffer)); return; }
    lists.forEach((a, k) => { const v = by[k]; for (let i = 0; i < a.length; i++) a[i] += v; });
    done(lists);
  }
}


/** Where a tile or a house lies in the buffers. The card has its indices once `bundle.sent` has reached `added`. `faces`, `shade`: where in its indices each group of triangles begins, for the picture and for the maps of the sun (sink.ts). */
interface Span { page: Page; v: number; nv: number; bundle: Bundle; start: number; count: number; added: number; faces: Uint32Array; shade: Uint32Array | null }
/** Numbers for each unit in `seen`, and for each block in the tables of a tile. */
const SEEN = 1 + PAIRS * 2, SIZE = GROUPS * HOUSES;
/** All groups. */
const ALL = new Uint8Array([2, 0, GROUPS]);
/**
 * The meshes of a tile or a house: walls, glass, panes. For each of its units (a block of a tile, a part of a house, or all of it) what is known of it (facing.ts), which groups the eye may see, how
 * many numbers first, and up to which `path` that holds; then the same for the sun, and for which `day`. `step`: numbers per group in the tables.
 */
interface Body { spans: (Span | null)[]; units: Float32Array; n: number; step: number; seen: Uint8Array; good: Float64Array; lit: Uint8Array; day: number }

/** Forms of a house: part of its tile, level 0, level 0 with joinery. */
const TILED = 0, OWN = 1, FINE = 2;

/** Where the middle of that part lies, how far it reaches, and which try it took to make the house (index.ts). */
interface Cut { x: number; z: number; reach: number; try: number }

/** The houses of a tile that shows level 1, as numbers: whoever has no compiler loses most of his time with objects. */
interface Street {
  /** ROW numbers per house, BLOCK numbers per block of neighbours (index.ts) */
  T: Float32Array;
  B: Float32Array;
  n: number;
  /** by house: the form it has, the one that is about to replace it (255: none), which ones are on their way (1 << form), nothing of it can be seen */
  now: Uint8Array;
  next: Uint8Array;
  asked: Uint8Array;
  hidden: Uint8Array;
  /** by form and house */
  body: (Body | null)[][];
  /** by house, for those whose shops are geometry only around where they were looked at from */
  cut: Map<number, Cut>;
  /** some of its houses have triangles of their own */
  held: boolean;
  /** by block: nothing of it can be seen, its shadow falls on nothing that can be seen, one of its houses isn't TILED or is changing */
  hid: Uint8Array;
  dark: Uint8Array;
  own: Uint8Array;
}
const NONE = 255;

interface Tile {
  id: string;
  i: number; j: number;
  /** by level; level 0 stays empty */
  body: (Body | null)[];
  state: ("none" | "asked" | "there")[];
  fails: number;
  street: Street | null;
  /** the level it should have, the one on show (4: nothing yet) and the one that is about to replace it (-1: none) */
  want: number;
  now: number;
  next: number;
  /** all is as it should be */
  ok: boolean;
}

/** What is on its way to the graphics card: which mesh, which of its attributes, how many bytes of that; then whether its indices are in their lists. `dist` is Infinity once nobody needs it any more. */
interface Job { meshes: MeshData[]; group: number; body: Body | null; dist: () => number; shifted: boolean; mesh: number; part: number; from: number; listed: boolean; done: (b: Body | null) => void }

const NOTHING = 4;
/** Whoever is faster than this, in metres per second, gets no new joinery, and level 0 only for what is as near as RACE. */
const CALM = 12, RACE = 70;
/**
 * Houses of which only a part has its joinery are made again when the middle of the part is that far from where it should be now, as a share of its reach. It should be a little ahead of
 * where whoever looks will be when it comes, but no farther ahead than LEAD times its reach: it may come sooner, and what is passed meanwhile would have none.
 */
const AGAIN = 0.4, LEAD = 0.6;
/** A tile that lies wholly behind others needs level 1 only this near, where its houses still throw shadows. */
const BEHIND = 180;
/** Before the first picture nobody asks for tiles farther than this until it is known what they are hidden by. */
const FIRST = 450;
/** half of what a wide screen shows from left to right, in radians, with some room */
const AHEAD = 0.8;
/** How far beyond its reach each group is kept, as a share of it. */
const KEEP = [1.3, 1.25, 1.25, 1];
/** How far, in metres, the sun's maps and the mirror may move before they get new lists; and how long a mere change of what is hidden waits for new lists, in frames. */
const DRIFT = [2, 4, 12, 60, 5], PATIENCE = 8;
/** The sun has gone two degrees (cosine). */
const MORNING = 0.9994;
/** From this part of its room on a list is made anew if nothing else is in this frame, or little: pieces of all lists together, and so many more for looking at the tiles, whatever comes of it. */
const SOON = 0.6, ENOUGH = 1250, LOOK = 400;
/** The list of the picture for what lies far away. */
const FAR = 6;
/** Questions to the horizon in one frame. */
const QUESTIONS = 24;

/**
 * Two meshes with one program that follow each other share what the first was given, but these differ in how far they have changed. (Not `resetDrawCache`: when nobody holds a
 * program any more it's thrown away, and made again for the next change.)
 */
function rebind(m: Mesh): void {
  for (const s of m.subMeshes as unknown as { _drawWrappers: ({ _forceRebindOnNextCall: boolean } | undefined)[] }[]) for (const w of s._drawWrappers) if (w) w._forceRebindOnNextCall = true;
}

const kindOf = (d: MeshData): number => (d.name.startsWith(NAMES[PANES]) ? PANES : d.attributes.fwin ? 1 : 0);
/** Squared distance to the box that begins at place o. */
function away2(b: ArrayLike<number>, o: number, x: number, y: number, z: number): number {
  const dx = b[o] > x ? b[o] - x : x > b[o + 3] ? x - b[o + 3] : 0, dy = b[o + 1] > y ? b[o + 1] - y : y > b[o + 4] ? y - b[o + 4] : 0, dz = b[o + 2] > z ? b[o + 2] - z : z > b[o + 5] ? z - b[o + 5] : 0;
  return dx * dx + dy * dy + dz * dz;
}

export class Houses {
  /** How far each form reaches, in metres: joinery, level 0, level 1, level 2. Whatever shows already stays a little longer. */
  readonly reach: { fine: number; own: number; one: number; two: number };
  /** Bytes for the graphics card per frame while one drives. */
  calmBytes = 0.9e6;
  /** ?thick: the maps of the sun get all that the picture gets, for comparing pictures. */
  private readonly thick = new URLSearchParams(location.search).has("thick");
  /** ?allfaces: what looks away gets drawn as well, for the same purpose. */
  private every = new URLSearchParams(location.search).has("allfaces");
  /** So many indices are drawn for nothing rather than begin another piece, in the picture and in the maps of the sun: on a Mac each is a call of its own, and that costs as much as some hundred triangles. ?bridge=150,600 */
  private bridged = 3 * 150;
  private shaded = 3 * 600;
  /** Tiles farther away than this aren't loaded at all: for tests. */
  limit = Infinity;

  private readonly tiles: Tile[] = [];
  /** By tile: its box, how far away it was when that was last measured, whether nothing of it can be seen, whether its shadow falls on nothing that can be seen. */
  private readonly box: Float64Array;
  private readonly far: Float64Array;
  private readonly hid: Uint8Array;
  private readonly dark: Uint8Array;
  /** the heights these answers are from (Horizon.map) */
  private map = 0;
  /** The nearest first. */
  private readonly order: number[];
  /**
   * Nothing is looked at again before the eye has gone far enough to change the answer. `way`: metres it has gone; by tile the `way` at which its form is due, and the
   * question what hides it; and the lowest of each.
   */
  private way = 0;
  private readonly due: Float64Array;
  private readonly ask_: Float64Array;
  private firstDue = 0;
  private firstAsk = 0;
  private measured = -1e9;
  private sorted = -1e9;
  /** somebody has looked around from about here; until when that is waited for after a jump */
  private known = false;
  private patience = 0;
  /** there are questions left that are due */
  private asking = false;
  /** tiles whose houses are still to be asked about one by one */
  private readonly rest: number[] = [];
  /** until the first picture is there (`release`) tiles that nobody can see from where it is taken aren't asked for */
  private early = !view.off && !/[?&](early|thick)\b/.test(location.search);
  private facing = -Infinity;
  /** the pages of far tiles in the first picture, all in one file (`begin`) */
  private book: Promise<((id: string) => Uint8Array | undefined) | null> | null = null;
  private roofs = false;
  /** something has come or gone: whoever isn't as he should be looks again */
  private stir = true;
  private wrong: number;

  /** by group and kind */
  private readonly pages: Page[][];
  private readonly flat: Page[];
  /** those with levels 0 and 1, and those with 2 and 3 */
  private readonly inner: Page[];
  private readonly outer: Page[];
  /** share of its reach that each group has room for, and when that was last cut down */
  private readonly fits = [1, 1, 1, 1];
  private cut = 0;
  private readonly shifter = new Shifter();
  private readonly gl: WebGL2RenderingContext;
  private readonly ferry: Ferry;
  private readonly jobs: Job[] = [];
  private unsorted = 0;
  /** what is changing right now, all together: tile, and house in it or -1 */
  private swap: [Tile, number][] = [];
  private t = 0;
  private waiting = 0;
  private busy = 0;
  private calm = false;
  /** Since the last jump all questions have had an answer once. (While the sun moves they are asked again and again, and where frames are few there is always one left.) */
  private answered = false;
  private rush = true;
  private fast = false;
  private turn = -1;
  private frame = 0;
  private last = performance.now();
  /** where the shadow of something one metre high ends */
  private readonly fall = new Vector3();
  private readonly at = new Vector3(1e9, 0, 0);
  /** metres per second to the east and to the north, and how many seconds it took lately from asking for a house of which only a part has its joinery until it was there */
  private readonly going = { x: 0, z: 0 };
  private takes = 1.5;
  /** meshes for the changes whose programs are known to be there */
  private readonly sure = new Set<Mesh>();
  private readonly changers: Mesh[];

  /** Counts what a list depends on: forms in the picture, those of whole tiles, forms alone, what is hidden. */
  private pictured = 0;
  private afar = 0;
  private formed = 0;
  private veiled = 0;
  /** By list (the picture up to level 1, four maps, the mirror, the picture from level 2 on): for which of these it was made, in which frame, how much work it was, how wide, and the view it was made for. */
  private readonly made = Array.from({ length: 7 }, () => ({ forms: -1, veil: -1, frame: -1, work: 0, wide: 0.035, for: new Float64Array(12) }));
  /** From which count of `pictured`, `formed` and `afar` on a list has to be, or it draws what is no longer there; how much has been made anew in which frame. */
  private readonly must = [0, 0, 0];
  /** something has been given back since, or everything is to be drawn otherwise */
  private loose = false;
  /** `pictured` when the change began that is going on */
  private readonly begun = [0, 0];
  /** for how many updates the change has been waiting for them */
  private idle = 0;
  private work = 0;
  private worked = -1;
  /** the four sides of the picture, a little wider than they are */
  private readonly sides = new Float64Array(16);
  private readonly open = new Int32Array(16);
  private opens = 0;
  /** metres that the eye has gone from one list of the picture to the next, where it was then, and how far it may go until the one that is being made now is made anew */
  private path = 0;
  private readonly eye = new Vector3();
  private room = 0;
  /** where the sun stood when everybody was asked last what it lights: direction, then the way to it and the tangent of its height; and how often they have been asked */
  private readonly sun = [0, 0, 0, 0, 0];
  private day = 0;

  constructor(private readonly scene: Scene, private readonly pool: TilePool, private readonly material: FacadeMaterial, private readonly shadows: CascadedShadowGenerator | null, detail = 1) {
    this.reach = { fine: 27 * Math.min(1, detail + 0.1), own: 120 * detail, one: 500 * detail, two: 1400 * detail };
    for (let j = J0; j < J1; j++) for (let i = I0; i < I1; i++) this.tiles.push({ id: `${i}_${j}`, i, j, body: [null, null, null, null], state: ["none", "none", "none", "none"], fails: 0, street: null, want: 3, now: NOTHING, next: -1, ok: false });
    const n = (this.wrong = this.tiles.length);
    this.box = new Float64Array(n * 6);
    this.tiles.forEach((t, k) => this.box.set([t.i * TILE, -60, t.j * TILE, (t.i + 1) * TILE, 420, (t.j + 1) * TILE], k * 6));
    this.far = new Float64Array(n).fill(1e9);
    this.hid = new Uint8Array(n);
    this.dark = new Uint8Array(n);
    this.due = new Float64Array(n);
    this.ask_ = new Float64Array(n);
    this.order = this.tiles.map((_, k) => k);
    this.gl = (scene.getEngine() as unknown as { _gl: WebGL2RenderingContext })._gl;
    this.ferry = new Ferry(this.gl);
    const asked = new URLSearchParams(location.search);
    const gap = asked.get("bridge")?.split(",").map(Number);
    if (gap) this.bridge = [gap[0], gap[1] ?? gap[0]];
    // ?room=0.4, ?roomfar=0.4: smaller buffers, to see what happens when they are full
    const space = Math.min(1, 0.25 + 0.75 * detail) * Number(asked.get("room") ?? 1), afar = Number(asked.get("roomfar") ?? 1);
    this.pages = ROOM.map((kinds, group) => kinds.map((n, kind) => this.page(group, kind, n * (group < 3 ? space : afar))));
    this.flat = this.pages.flat();
    this.inner = this.pages.slice(0, 2).flat();
    this.outer = this.pages.slice(2).flat();
    this.changers = this.flat.flatMap((p) => p.meshes.slice(1));
  }

  /** Houses drawn with their joinery now, and at level 0. */
  get count(): [number, number] {
    const n: [number, number] = [0, 0];
    for (const t of this.tiles) if (t.now === 1) for (const f of t.street?.now ?? []) if (f) n[f === FINE ? 0 : 1]++;
    return n;
  }
  /** Buffers in use, their size in megabytes, and how full each is. */
  get stats(): { pages: number; mb: number; jobs: number; full: string[]; fits: number[] } {
    const p = this.flat;
    return { pages: p.length, mb: Math.round(p.reduce((a, q) => a + q.bytes, 0) / 1e6), jobs: this.jobs.length, full: p.map((q) => `${q.name} ${q.used}`), fits: this.fits.map((f) => +f.toFixed(2)) };
  }
  /** The houses along the street are there, and before the first picture whatever else can be seen from it, in its plainest form at least: no town without its towers. */
  get around(): boolean {
    return this.tiles.every((t, k) => t.fails > 2 || (this.far[k] > 110 ? !this.early || t.now !== NOTHING || (this.known && (this.hid[k] === 1 || !this.first(k))) : t.now === 1));
  }
  /** Does the first picture show this tile, or its shadow? Those near by come whatever way one looks. */
  private first(k: number): boolean {
    const d = this.far[k];
    if (d <= BEHIND) return true;
    if (!this.known || this.hid[k] === 1) return d <= FIRST && !(this.known && this.dark[k]);
    if (d <= FIRST || !(this.facing > -Infinity)) return true;
    const o = k * 6, B = this.box, x = (B[o] + B[o + 3]) / 2 - this.at.x, z = (B[o + 2] + B[o + 5]) / 2 - this.at.z, off = Math.abs(((Math.atan2(x, z) - this.facing) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI);
    return off < AHEAD + Math.asin(Math.min(1, (0.71 * TILE) / Math.hypot(x, z)));
  }
  get settled(): boolean {
    return this.calm;
  }
  get allFaces(): boolean { return this.every; }
  set allFaces(v: boolean) { this.every = v; this.pictured++; this.afar++; this.formed++; this.loose = true; }
  /** Triangles in the largest gap that is drawn across: one number, or one for the picture and one for the maps of the sun. */
  get bridge(): number | [number, number] { return [this.bridged / 3, this.shaded / 3]; }
  set bridge(v: number | [number, number]) { [this.bridged, this.shaded] = (typeof v === "number" ? [v, v] : v).map((n) => n * 3); this.pictured++; this.afar++; this.formed++; this.loose = true; }

  /** `yaw`: where the first picture looks, in radians from north to the east. */
  update(x: number, y: number, z: number, yaw = -Infinity): void {
    if (this.early && Math.abs(yaw - this.facing) > 0.1) { this.facing = yaw; this.again(); }
    const now = performance.now(), gone = (now - this.last) / 1000, dt = Math.min(0.1, gone), F = this.fits, step = Math.hypot(x - this.at.x, y - this.at.y, z - this.at.z);
    this.last = now;
    this.frame++;
    // after a jump across town everything is new: no limit to what a frame may bring, and nothing to dissolve
    const leap = Math.hypot(x - this.at.x, z - this.at.z) > 60, jump = (this.rush ||= leap);
    const long = Math.max(0.001, gone), soft = leap ? 1 : 1 - Math.exp(-long / 0.3), G = this.going;
    G.x += ((leap ? 0 : (x - this.at.x) / long) - G.x) * soft;
    G.z += ((leap ? 0 : (z - this.at.z) / long) - G.z) * soft;
    this.at.set(x, y, z);
    this.way += step;
    // elsewhere there may be room again
    if (step) for (let g = 0; g < 3; g++) if (F[g] < 1) F[g] = leap ? 1 : Math.min(1, F[g] + step / 700);
    if (leap || this.way - this.measured > 3) this.measure(leap);
    if (this.early) {
      // no picture is drawn yet, so nobody else looks around
      // from inside a house nobody can say what is hidden, and the first picture would wait for all of it for ever
      if (view.horizon?.blind || view.horizon?.inside) this.release(true);
      else if (!this.known) view.horizon?.update(x, y, z);
    }
    const fast = view.speed > (this.fast ? CALM - 1 : CALM);
    if (leap || fast !== this.fast) { this.fast = fast; this.again(); }
    if (leap) {
      this.finish();
      this.ask_.fill(this.firstAsk = 0);
      this.answered = false;
      // before anything is asked for: what lies behind something can do with less. Whoever looks around answers a few frames later
      view.horizon?.update(x, y, z);
      this.patience = view.horizon && !view.off && !this.thick ? now + 400 : 0;
    }
    this.shade();
    if (this.jobs.length) this.upload(); else this.ferry.rest();
    this.prepare();
    if (this.swap.length) this.fade(dt);

    if (!this.asking) this.answered = true;
    if (!this.known && now < this.patience) this.calm = false;
    else if (this.stir || this.way >= this.firstDue) {
      const change: [Tile, number][] = [], still = !this.swap.length, stir = this.stir;
      let first = Infinity;
      this.stir = false;
      for (let k = 0; k < this.tiles.length; k++) {
        if (this.way >= this.due[k] || (stir && !this.tiles[k].ok)) this.look(k, jump, still, change);
        if (this.due[k] < first) first = this.due[k];
      }
      this.firstDue = first;
      if (change.length) {
        for (const t of new Set(change.map((c) => c[0]))) this.special(t);
        this.pictured++;
        if (change.some((c) => c[1] < 0)) this.afar++;
        this.swap = change;
        this.begun[0] = this.pictured; this.begun[1] = this.afar;
        this.t = this.idle = 0;
        this.setFade();
      }
    }
    if (this.known || now >= this.patience) this.calm = !this.wrong && !this.swap.length && !this.jobs.length && !this.waiting && this.answered && this.sure.size === this.changers.length;
    // what comes last lies far away: whoever drives off already gets it in small pieces
    if (this.rush && (this.calm || (view.speed > 1 && this.around))) this.rush = false;
  }

  /** How far away the tiles are, and from time to time which is nearer than which. */
  private measure(leap: boolean): void {
    const { x, y, z } = this.at, { box, far } = this;
    for (let k = 0, o = 0; k < far.length; k++, o += 6) far[k] = Math.sqrt(away2(box, o, x, y, z));
    this.measured = this.way;
    if (!leap && this.way - this.sorted < 40) return;
    this.sorted = this.way;
    this.order.sort((a, b) => far[a] - far[b]);
  }

  /** The first picture is there: now all the others may come. `hidden`: nothing is drawn before everything has come, so nothing may dissolve either: that waits for pictures. */
  release(hidden = false): void { this.early = false; this.rush = hidden; this.book = null; this.again(); }

  /** Whoever begins where the file was made for (pipeline/buildings_first.py) has it come before asking for tiles one by one; without it they all come by themselves. */
  begin(url: string): void {
    if (!this.early) return;
    this.book = (async () => {
      const r = await fetch(url);
      if (!r.ok || /html/.test(r.headers.get("content-type") ?? "")) return null;
      const b = await r.arrayBuffer(), n = new DataView(b).getUint32(0, true), of = JSON.parse(new TextDecoder().decode(new Uint8Array(b, 4, n))) as Record<string, [number, number] | undefined>;
      return (id: string) => { const at = of[id]; return at && new Uint8Array(b, 4 + n + at[0], at[1]).slice(); };
    })().catch((e) => { console.warn(`the far houses come one by one: ${url}`, e); return null; });
  }

  /** All tiles look again. */
  private again(): void { this.due.fill(this.firstDue = 0); }

  /** Something has come, or not come, for this tile. */
  private news(k: number): void { this.due[k] = this.firstDue = 0; }

  /** What a tile should show, and whether it does. Asks for what is missing, and lets go of what is too far away. */
  private look(k: number, jump: boolean, still: boolean, change: [Tile, number][]): void {
    const t = this.tiles[k], d = this.far[k], n = t.now, hid = this.hid[k] === 1, one = this.reach.one * this.fits[1], two = this.reach.two * this.fits[2], own = this.reach.own * 1.4;
    let ok = true, twice = false;
    if (d <= this.limit && !(this.early && t.state[3] === "none" && !this.first(k))) {
      const want = (t.want = d < (n === 1 ? one * 1.12 : hid ? Math.min(BEHIND, one) : one) ? 1 : d < two * (n < 3 ? 1.1 : 1) && !(hid && n > 2) ? 2 : 3);
      if (t.fails < 3) {
        // the coarse one always stays
        if (t.state[3] === "none") this.ask(k, 3);
        if (want < 3 && t.state[want] === "none") this.ask(k, want);
        if (t.state[want] !== "there") ok = false;
      }
      if (t.next < 0) {
        const best = [want, want + 1, want + 2, want - 1, want - 2].find((l) => l > 0 && l < 4 && t.state[l] === "there") ?? NOTHING;
        if (best !== n) {
          ok = false;
          const S = n === 1 ? t.street : null, plain = !S || S.now.every((f) => f === TILED);
          if (n === NOTHING || jump) { twice = true; S?.now.fill(TILED); t.now = best; this.special(t); this.pictured++; this.afar++; this.formed++; }
          // its houses first go back to the form that they have in the tile
          else if (still && !plain) S!.now.forEach((f, h) => { if (f !== TILED) { S!.next[h] = TILED; change.push([t, h]); } });
          else if (still) { t.next = best; change.push([t, -1]); }
        }
      }
      for (const l of [1, 2]) if (l !== t.now && l !== t.next && l !== want && t.state[l] === "there" && d > (l === 1 ? one : two) * KEEP[l]) this.drop(k, l);
      if (t.now === 1 && t.next < 0 && t.street && (d < own || t.street.held)) ok = this.near(k, t.street, change, jump, still) && ok;
      else if (t.now !== 1 && t.next !== 1 && t.street?.held) this.empty(t.street);
    }
    if (ok !== t.ok) { this.wrong += ok ? -1 : 1; t.ok = ok; }
    let room = Infinity;
    for (const e of [one, one * 1.12, one * KEEP[1], two, two * 1.1, two * KEEP[2], BEHIND, own]) room = Math.min(room, Math.abs(d - e));
    // this far away it can't be otherwise; `far` may be 3 m old
    this.due[k] = twice ? 0 : this.way + (d < own ? 1.5 : Math.max(1.5, room - 3));
  }

  /** The houses of a tile that shows level 1: which form each should have. True when all have it. */
  private near(k: number, S: Street, change: [Tile, number][], jump: boolean, still: boolean): boolean {
    const { x, y, z } = this.at, { T, now, next, asked, hidden, body } = S, t = this.tiles[k], R = this.reach, far = R.own * this.fits[0], sq = (v: number) => v * v;
    // whoever races past doesn't see any joinery
    const own2 = sq(this.fast ? Math.min(far, RACE) : far), held2 = sq(far * 1.12), gone2 = sq(far * KEEP[0]), fine2 = this.fast || this.fits[0] < 0.3 ? 0 : sq(R.fine), fineHeld2 = sq(R.fine * 1.4), fineGone2 = sq(R.fine * 1.7), close2 = Math.max(0, R.fine) * 4 * R.fine;
    const own: [number, number][] = [], fine: [number, number][] = [];
    let calm = true, held = false;
    for (let h = 0, o = 0; h < S.n; h++, o += ROW) {
      const f = now[h];
      // nobody sees the houses behind those along the street
      if (f === TILED && hidden[h] && !body[OWN][h] && !body[FINE][h]) continue;
      const d = away2(T, o + 7, x, y, z), e = d < close2 ? away2(T, o + 1, x, y, z) : Infinity;
      const want = f === TILED && hidden[h] ? TILED : e < (f === FINE ? fineHeld2 : fine2) ? FINE : d < (f === TILED ? own2 : held2) ? OWN : TILED;
      if (want >= OWN && !body[OWN][h] && !(asked[h] & 2)) own.push([d, h]);
      if (want === FINE && !(asked[h] & 4) && (!body[FINE][h] || S.cut.size && !this.fast && this.past(S.cut.get(h)))) fine.push([e, h]);
      if (next[h] === NONE) {
        const best = body[want]?.[h] ? want : want && body[OWN][h] ? OWN : TILED;
        if (best !== f && jump) { now[h] = best; this.pictured++; this.formed++; }
        else if (best !== f && still) { next[h] = best; change.push([t, h]); }
        if (next[h] === NONE) {
          if (d > gone2 && body[OWN][h] && now[h] !== OWN) { this.free(body[OWN][h]); body[OWN][h] = null; }
          if (e > fineGone2 && body[FINE][h] && now[h] !== FINE) { this.free(body[FINE][h]); body[FINE][h] = null; }
        }
      }
      held ||= !!(body[OWN][h] || body[FINE][h]);
      // whoever has nothing better to wait for is as he should be
      if (now[h] !== want && !(asked[h] & (1 << want) && asked[h] & 8)) calm = false;
    }
    S.held = held;
    if (jump) this.special(t);
    if (own.length && this.busy < 4) this.askHouses(k, S, own, OWN, 10);
    if (fine.length && this.busy < 5) this.askHouses(k, S, fine, FINE, 3);
    return calm;
  }

  /** Where whoever looks will be a little after what is asked for now has come (`takes`), on the way they are going. `reach`: how far its shops have joinery. */
  private ahead(reach: number): [number, number] {
    const { x, z } = this.going, v = Math.hypot(x, z), t = Math.min(this.takes + Math.min(3, (reach * AGAIN) / 2 / Math.max(v, 0.1)), (LEAD * reach) / Math.max(v, 0.1));
    return [this.at.x + x * t, this.at.z + z * t];
  }

  /** Whoever looks has gone so far from there that the shops around him have to be made again. */
  private past(c: Cut | undefined): boolean {
    if (!c) return false;
    const [x, z] = this.ahead(c.reach);
    return Math.hypot(x - c.x, z - c.z) > c.reach * AGAIN;
  }

  /** Nobody shows these houses one by one any more. */
  private empty(S: Street): void {
    for (const f of S.body) for (let h = 0; h < f.length; h++) { this.free(f[h]); f[h] = null; }
    S.cut.clear();
    S.held = false;
  }

  /** Which blocks have houses that aren't drawn as part of the tile. */
  private special(t: Tile): void {
    const S = t.street;
    if (!S) return;
    for (let b = 0, o = 0; b < S.own.length; b++, o += BLOCK) {
      let any = 0;
      for (let h = S.B[o + 6], e = h + S.B[o + 7]; h < e; h++) if (S.now[h] !== TILED || S.next[h] !== NONE) any = 1;
      S.own[b] = any;
    }
  }

  // ------------------------------------------------------------------------------------------------ fetching

  private ask(k: number, level: number): void {
    const t = this.tiles[k];
    t.state[level] = "asked";
    this.waiting++;
    // how high its houses are is known with level 3, and with that whether anything of it can be seen
    const later = () => (this.far[k] > BEHIND && t.state[3] !== "there" ? 500 : 40 * (level - 1));
    const wanted = level === 3 ? () => this.far[k] + 300 : () => (t.want <= level && this.far[k] < (level === 1 ? this.reach.one : this.reach.two) * 1.2 ? this.far[k] + later() : Infinity);
    const go = (page?: Uint8Array) => this.pool.request({ type: "buildings", url: `data/buildings/${t.id}.json`, page, lod: level as 1 | 2 | 3, ask: { rows: level === 1, at: [t.i * TILE, t.j * TILE] } }, wanted);
    void (this.book && level === 3 && this.far[k] > this.reach.two ? this.book.then((of) => go(of?.(t.id))) : go()).then((d) => {
      this.waiting--;
      this.news(k);
      if (!d) { t.state[level] = "none"; if (wanted() < Infinity) t.fails++; return; }
      const of = (name: string) => d.find((m) => m.name === name)?.attributes[name].data as Float32Array | undefined;
      this.put(d.filter((m) => m.index.length), level, wanted, (b) => {
        this.news(k);
        if (!b) {
          // no room for how it looks from afar: then nothing is to be seen of it from there, but near by it stands
          if (level === 3) { t.state[3] = "there"; this.fit(k, d); } else t.state[level] = "none";
          return;
        }
        t.body[level] = b.spans.some((e) => e) ? b : null;
        t.state[level] = "there";
        if (level === 1) t.street = this.street(of("table"), of("blocks"));
        else if (level === 3) this.fit(k, d);
        this.ask_[k] = this.firstAsk = 0;
      });
    });
  }

  private askHouses(k: number, S: Street, list: [number, number][], form: number, most: number): void {
    const t = this.tiles[k], some = list.sort((a, b) => a[0] - b[0]).slice(0, most).map((e) => e[1]), first = Math.sqrt(list[0][0]), bit = 1 << form, eye = this.ahead(Math.min(36, ...some.map((h) => S.cut.get(h)?.reach ?? 36))), then = this.last, from = some.map((h) => S.cut.get(h)?.try ?? 0);
    for (const h of some) S.asked[h] |= bit;
    this.busy++;
    this.waiting++;
    const there = () => t.street === S;
    void this.pool.request({ type: "buildings", url: `data/buildings/${t.id}.json`, lod: 0, ask: { ids: some.map((h) => S.T[h * ROW]), fine: form === FINE, at: [t.i * TILE, t.j * TILE], eye: [eye[0] - t.i * TILE, eye[1] - t.j * TILE], from } }, () => (there() && this.far[k] < this.reach.own * 1.4 ? first : Infinity)).then((d) => {
      this.busy--;
      this.waiting--;
      // now somebody can ask for more
      for (const i of this.order) { if (this.far[i] > this.reach.own * 1.4 + 40) break; this.news(i); }
      for (const h of some) {
        const mine = d?.filter((m) => m.name.endsWith(` ${S.T[h * ROW]}`));
        // nothing came for a house that is there: don't ask again, and don't wait for it either
        if (!mine?.length || !there()) { if (d && !mine?.length) S.asked[h] |= 8; else S.asked[h] &= ~bit; continue; }
        const own = `cut:${S.T[h * ROW]}`, cut = d!.find((m) => m.name === own)?.attributes[own].data, dist = () => { const { x, y, z } = this.at, a = Math.sqrt(away2(S.T, h * ROW + 7, x, y, z)); return there() && a < this.reach.own * this.fits[0] * KEEP[0] && (form === OWN || !this.fast) ? a : Infinity; };
        this.put(mine, 0, dist, (b) => { S.asked[h] &= ~bit; this.news(k); if (!there()) { this.free(b); return; }
          // it takes the place of the one that was made for another place, if it has found room
          if (b || !S.body[form][h]) { this.free(S.body[form][h]); S.body[form][h] = b; }
          if (form === FINE && cut) { S.cut.set(h, { x: eye[0], z: eye[1], try: cut[0], reach: cut[1] }); this.takes += (Math.min(8, (this.last - then) / 1000 + 0.3) - this.takes) / 2; }
          S.held = true; });
      }
    });
  }

  private street(T: Float32Array | undefined, B: Float32Array | undefined): Street | null {
    if (!T?.length || !B) return null;
    const n = T.length / ROW, m = B.length / BLOCK, veil = view.horizon && !view.off && !this.thick ? 1 : 0;
    // until somebody has looked, nothing can be seen of them one by one, but all together
    return { T, B, n, now: new Uint8Array(n), next: new Uint8Array(n).fill(NONE), asked: new Uint8Array(n), hidden: new Uint8Array(n).fill(veil), body: [[], Array<Body | null>(n).fill(null), Array<Body | null>(n).fill(null)], cut: new Map(), held: false, hid: new Uint8Array(m), dark: new Uint8Array(m), own: new Uint8Array(m) };
  }

  /** The box around a tile, with room for what the finer levels add. */
  private fit(k: number, d: MeshData[]): void {
    const b = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    for (const { box } of d as (MeshData & { box?: number[] })[]) if (box) for (let c = 0; c < 3; c++) { b[c] = Math.min(b[c], box[c]); b[c + 3] = Math.max(b[c + 3], box[c + 3]); }
    if (!(b[3] > b[0])) return;
    this.box.set([b[0] - 2, b[1] - 1, b[2] - 2, b[3] + 2, b[4] + 4, b[5] + 2], k * 6);
    this.far[k] = Math.sqrt(away2(this.box, k * 6, this.at.x, this.at.y, this.at.z));
    this.pictured++;
    this.afar++;
    this.formed++;
  }

  private drop(k: number, level: number): void {
    const t = this.tiles[k];
    if (level === 1) { for (const f of t.street?.body ?? []) f.forEach((b) => this.free(b)); t.street = null; }
    this.free(t.body[level]);
    t.body[level] = null;
    t.state[level] = "none";
  }

  // ------------------------------------------------------------------------------------------------ buffers

  private free(b: Body | null): void {
    if (!b) return;
    for (const s of b.spans) if (s) { s.page.verts.give(s.v, s.nv); s.bundle.gaps.give(s.start, s.count); }
    this.loose = true;
  }

  /** Room for all meshes of a job, or for none. */
  private place(j: Job): boolean {
    const units = (j.meshes[0] as HouseMesh | undefined)?.units ?? new Float32Array(0), n = units.length / UNIT, b: Body = { spans: [null, null, null], units, n, step: j.group === 1 ? HOUSES : 1, seen: new Uint8Array(n * SEEN), good: new Float64Array(n).fill(-1), lit: new Uint8Array(n * SEEN), day: 0 }, by: number[] = [];
    for (const d of j.meshes) {
      const kind = kindOf(d), page = this.pages[j.group][kind], nv = d.vertexCount, count = d.index.length, v = page.verts.take(nv), room = v < 0 ? null : page.room(count);
      if (!room) { if (v >= 0) page.verts.give(v, nv); this.free(b); return false; }
      const { faces, shade } = d as HouseMesh;
      b.spans[kind] = { page, v, nv, bundle: room[0], start: room[1], count, added: 0, faces, shade };
      by.push(v);
    }
    j.body = b;
    this.shifter.run(j.meshes.map((d) => d.index), by, (lists) => { j.meshes.forEach((d, i) => (d.index = lists[i])); j.shifted = true; });
    return true;
  }

  /** There was no room: the farthest of this group shall go. False if that is this one. */
  private full(j: Job): boolean {
    const g = j.group, now = this.last, { x, y, z } = this.at, reach = [this.reach.own, this.reach.one, this.reach.two][g], d = j.dist();
    if (g > 2) { trouble("The graphics card has no room left for some houses that are far away."); return false; }
    // what went last takes a moment to dissolve
    if (now - this.cut < 500) return true;
    let far = 0;
    this.tiles.forEach((t, k) => {
      if (g) { if (t.body[g]) far = Math.max(far, this.far[k]); return; }
      const S = t.street;
      for (let h = 0; S && h < S.n; h++) if (S.body[OWN][h] || S.body[FINE][h]) far = Math.max(far, Math.sqrt(away2(S.T, h * ROW + 7, x, y, z)));
    });
    this.cut = now;
    this.fits[g] = Math.min(this.fits[g], Math.max(0.05, (Math.max(far, d) * 0.95) / KEEP[g] / reach));
    this.again();
    return d < far;
  }

  private page(group: number, kind: number, size: number): Page {
    const page = new Page(`${["near", "1", "2", "3"][group]} ${NAMES[kind]}`, this.scene, this.material, kind === PANES ? this.material.panes : null, kind ? [...base(group > 0), ...GLASS] : base(group > 0), Math.ceil(size), Math.ceil(size * PER[group]), LIST[group][kind], group * 10 + kind, () => this.lists());
    // near by, the walls' plain forms close the windows as well
    if ((page.casts = kind === 0 || group > 1 || (this.thick && kind !== PANES))) this.shadows?.addShadowCaster(page.meshes[STEADY]);
    return page;
  }

  private put(meshes: MeshData[], group: number, dist: () => number, done: (b: Body | null) => void): void {
    this.jobs.push({ meshes, group, dist, body: null, shifted: false, mesh: 0, part: 0, from: 0, listed: false, done });
    this.unsorted = 0;
  }

  /** Hands what has arrived to the graphics card, a little in every frame, the nearest first. */
  private upload(): void {
    const J = this.jobs;
    let left = this.rush ? (this.early ? 64e6 : 6e6) : this.calmBytes, begun = 0, blocked = 0;
    if (J.length > 1 && this.unsorted-- <= 0) {
      this.unsorted = 20;
      // what has been begun goes on
      const far = new Map(J.map((j) => [j, j.body ? -1 : j.dist()]));
      J.sort((a, b) => { const p = far.get(a)!, q = far.get(b)!; return p < q ? -1 : p > q ? 1 : 0; });
    }
    const gone = (i: number, b: Body | null) => { const [j] = J.splice(i, 1); j.done(b); };
    for (let i = 0; i < J.length && left > 3; ) {
      const j = J[i];
      if (!j.body) {
        if (blocked & (1 << j.group) || (!this.rush && begun > 2)) { i++; continue; }
        if (j.dist() === Infinity) { gone(i, null); continue; }
        if (!this.place(j)) {
          // it has to wait until others have gone
          if (this.full(j)) { blocked |= 1 << j.group; i++; } else gone(i, null);
          continue;
        }
      }
      if (j.mesh < j.meshes.length) begun++;
      while (left > 3 && j.mesh < j.meshes.length) {
        const d = j.meshes[j.mesh], { page, v } = j.body!.spans[kindOf(d)]!, n = page.write(this.ferry, d, j.part, v, j.from, left, this.frame);
        left -= n;
        if ((j.from += n) < page.part(d, j.part).byteLength) continue;
        j.from = 0;
        if (++j.part === page.layout.length) { j.mesh++; j.part = 0; }
      }
      i++;
    }
    this.ferry.leave(this.frame);
    // then its indices, all at once. One list a frame goes to the card, with whatever has been added to it until now
    let most = this.rush ? Infinity : 1;
    for (const j of J) {
      if (j.listed || !j.body || !j.shifted || j.mesh < j.meshes.length) continue;
      for (const d of j.meshes) { const s = j.body.spans[kindOf(d)]!; s.bundle.list.set(d.index, s.start); s.added = ++s.bundle.added; }
      j.listed = true;
    }
    for (const j of J) if (j.listed) for (const s of j.body!.spans) if (s && s.bundle.sent < s.added && most-- > 0) s.bundle.send(this.gl);
    for (let i = 0; i < J.length; ) if (J[i].listed && J[i].body!.spans.every((s) => !s || s.bundle.sent >= s.added)) gone(i, J[i].body); else i++;
  }

  // ------------------------------------------------------------------------------------------------ from one form to the next

  private changing(k: number, f: (m: Mesh) => void): void {
    for (const p of this.flat) for (let i = k; i < p.meshes.length; i += 3) f(p.meshes[i]);
  }

  private setFade(): void {
    // panes that stay may follow others that go, in the next buffer
    this.changing(STEADY, (m) => { if (nearFade.has(m)) rebind(m); });
    // the shader compares the same noise with both: what the one leaves out, the other draws
    for (const [k, v] of [[COMING, this.t], [GOING, this.t - 1]] as const) this.changing(k, (m) => { nearFade.set(m, v); if (!m.isEnabled()) m.setEnabled(true); rebind(m); });
  }

  /**
   * The programs for changes have to be there before the first one, which mostly comes with the first steps: the loading screen waits for them. Asking Babylon takes a
   * while, so later it is one per frame, and only when a light or a texture has altered the flags.
   */
  private prepare(): void {
    const { changers: C, sure } = this;
    if (this.frame % 16 === 0) for (const m of C) if (m.subMeshes[0].materialDefines?.isDirty) sure.delete(m);
    for (let i = 0, n = this.rush ? 8 : 1; i < C.length && n && sure.size < C.length; i++) {
      const m = C[(this.frame + i) % C.length];
      // the program alone is asked more cheaply than everything it is given
      if (sure.has(m) || m.subMeshes[0].effect?.isReady() === false) continue;
      n--;
      if (m.isReady(true)) sure.add(m);
    }
  }

  /** What changes dissolves: each pixel shows the one or the other, more and more of them the new one. */
  private fade(dt: number): void {
    if (this.t === 0 && (this.sure.size < this.changers.length || this.made[0].forms < this.begun[0] || this.made[FAR].forms < this.begun[1])) {
      // lists are made while drawing, which may stop or leave them for later: then the change comes at once, or it would never come
      // until then each mesh is given its own share in every picture (rebind): with that of the mesh before it what is going was drawn like what is still to come, and the house was gone
      if (++this.idle > 60) this.finish(); else this.setFade();
      return;
    }
    this.t += dt / 0.35;
    if (this.t >= 1) this.finish(); else this.setFade();
  }

  private finish(): void {
    if (!this.swap.length) return;
    for (const [t, h] of this.swap) {
      if (h < 0) { if (t.next >= 0) t.now = t.next; t.next = -1; continue; }
      const S = t.street;
      if (S && S.next[h] !== NONE) { S.now[h] = S.next[h]; S.next[h] = NONE; }
    }
    for (const t of new Set(this.swap.map((c) => c[0]))) this.special(t);
    if (this.swap.some((c) => c[1] < 0)) this.must[2] = ++this.afar;
    this.swap = [];
    this.stir = true;
    this.must[0] = ++this.pictured;
    this.formed++;
    for (const k of [COMING, GOING]) this.changing(k, (m) => m.setEnabled(false));
  }

  // ------------------------------------------------------------------------------------------------ what a pass draws

  /**
   * What can't be seen, and whose shadow falls only where nobody looks: behind other houses or hills. Asked a few at a time, with enough room that the answers hold
   * until the next time: tiles, then the blocks of near ones, then those houses that might get a finer form.
   */
  private shade(): void {
    const H = view.horizon, B = this.box;
    this.asking = false;
    if (!H || view.off || this.thick) return;
    if (this.frame % 16 === 1 && this.shadows) {
      const sun = this.shadows.getLight().getShadowDirection(), down = Math.max(0.04, -sun.y), fx = sun.x / down, fz = sun.z / down;
      if (Math.hypot(fx - this.fall.x, fz - this.fall.z) > 0.03 * Math.hypot(fx, fz) + 0.01) { this.fall.set(fx, 0, fz); this.ask_.fill(this.firstAsk = 0); }
    }
    // is there a look around at all? Then what lies deep below is hidden. Whatever was asked without one has to be asked again
    const { x, y, z } = this.at, known = H.hides(x + 40, y - 500, z, x + 41, y - 499, z + 1, 0);
    if ((known && !this.known) || H.map !== this.map) { this.map = H.map; this.ask_.fill(this.firstAsk = 0); }
    // before a tile has come it is as high as the map says
    if (!this.roofs && H.roofs) { this.roofs = true; this.tiles.forEach((t, k) => { if (t.state[3] !== "there") this.box[k * 6 + 4] = Math.min(420, H.roofs![k] + 6); }); }
    if (known !== this.known && this.early) this.again();
    this.known = known;
    let left = this.rush ? Infinity : QUESTIONS;
    while (left > 0 && this.rest.length) left -= this.single(this.rest.pop()!);
    this.asking = this.rest.length > 0 || this.way >= this.firstAsk;
    if (this.way < this.firstAsk) return;
    for (const k of this.order) {
      if (this.way < this.ask_[k]) continue;
      if (left <= 0) return;
      const o = k * 6, d = this.far[k], step = Math.min(40, Math.max(8, d * 0.04)), slack = step * 1.6, hid = H.hides(B[o], B[o + 1], B[o + 2], B[o + 3], B[o + 4] + slack * 0.15, B[o + 5], slack) ? 1 : 0, dark = this.unseen(B, o, slack, 30) ? 1 : 0;
      left -= 3;
      this.ask_[k] = this.way + step;
      if (hid !== this.hid[k]) { this.hid[k] = hid; this.due[k] = this.firstDue = 0; this.veiled++; }
      if (dark !== this.dark[k]) { this.dark[k] = dark; if (this.early) this.due[k] = this.firstDue = 0; this.veiled++; }
      const S = this.tiles[k].street;
      if (!S || d > 500) continue;
      for (let b = 0, q = 0; b < S.hid.length; b++, q += BLOCK) {
        const C = S.B, h = hid || H.hides(C[q], C[q + 1], C[q + 2], C[q + 3], C[q + 4] + slack * 0.15, C[q + 5], slack) ? 1 : 0, s = dark || (d < 260 && this.unseen(C, q, slack, 10)) ? 1 : 0;
        left -= (hid ? 0 : 1) + (dark || d >= 260 ? 0 : 2);
        if (h !== S.hid[b] || s !== S.dark[b]) { S.hid[b] = h; S.dark[b] = s; this.veiled++; }
      }
      if (d < this.reach.own * 1.4 && !this.rest.includes(k)) this.rest.push(k);
    }
    let first = Infinity;
    for (let k = 0; k < this.ask_.length; k++) if (this.ask_[k] < first) first = this.ask_[k];
    this.firstAsk = first;
  }

  /** The houses of a tile one by one; returns how many questions that took. */
  private single(k: number): number {
    const S = this.tiles[k].street, H = view.horizon!, slack = 13;
    if (!S) return 0;
    let n = 0, seen = false;
    for (let b = 0, q = 0; b < S.hid.length; b++, q += BLOCK)
      for (let h = S.B[q + 6], e = h + S.B[q + 7]; h < e; h++) {
        const o = h * ROW + 7, T = S.T, hid = S.hid[b] || (n++, H.hides(T[o], T[o + 1], T[o + 2], T[o + 3], T[o + 4] + slack * 0.15, T[o + 5], slack)) ? 1 : 0;
        if (hid === S.hidden[h]) continue;
        S.hidden[h] = hid;
        seen ||= !hid;
      }
    if (seen) this.due[k] = this.firstDue = 0;
    return n;
  }

  /** Does the shadow of the box at place o fall on nothing that can be seen? `drop`: how far below its foot there may still be ground in its way. */
  private unseen(b: ArrayLike<number>, o: number, slack: number, drop: number): boolean {
    const h = Math.min(b[o + 4] - b[o + 1] + drop, 260), dx = (this.fall.x * h) / 2, dz = (this.fall.z * h) / 2, H = view.horizon!;
    // in two halves, the second one lower
    for (let i = 0; i < 2; i++) {
      const x0 = b[o] + dx * i, x1 = b[o + 3] + dx * i, z0 = b[o + 2] + dz * i, z1 = b[o + 5] + dz * i;
      if (!H.hides(Math.min(x0, x0 + dx), b[o + 1] - drop, Math.min(z0, z0 + dz), Math.max(x1, x1 + dx), b[o + 4] + slack * 0.15 - (i * h) / 2, Math.max(z1, z1 + dz), slack)) return false;
    }
    return true;
  }

  /**
   * The lists of the pass that begins now, unless those of last time still hold. Without a compiler each takes a millisecond or two, so what can wait does: until nothing else is made
   * anew in a frame, or until it no longer holds. What has changed its form or is hidden now may be drawn a little longer as it was; but not where its buffers are free for others (`must`).
   */
  private lists(): void {
    if (view.turn === this.turn) return;
    this.turn = view.turn;
    const q = view.pass === "picture" ? 0 : view.map < 0 ? 5 : 1 + view.map;
    if (q && q < 5) this.noon();
    if (this.loose) { this.loose = false; this.must[0] = this.pictured; this.must[1] = this.formed; this.must[2] = this.afar; }
    this.list(q);
    if (!q) this.list(FAR);
  }

  private list(q: number): void {
    const M = this.made[q], kind = q === FAR ? 2 : q ? 1 : 0, forms = kind === 2 ? this.afar : kind ? this.formed : this.pictured, used = this.moved(q);
    if (this.worked !== this.frame) { this.worked = this.frame; this.work = 0; }
    if (!(used >= 1 || M.forms < this.must[kind] || this.rush)) {
      if (M.forms === forms && !(M.veil !== this.veiled && this.frame - M.frame >= PATIENCE) && used < SOON) return;
      if (this.work && this.work + M.work > ENOUGH) return;
    } else if (M.forms === forms && M.veil === this.veiled && used < 1) return;
    this.aim(q, used);
    M.work = LOOK + (kind === 1 ? this.others(q) : this.picture(q === FAR));
    this.work += M.work;
    M.forms = forms;
    M.veil = this.veiled;
    M.frame = this.frame;
  }

  /** How much of the room that the list of this view was made with is used up: from 1 on it no longer holds. */
  private moved(q: number): number {
    const M = this.made[q], K = M.for, { x, y, z } = this.at;
    if (M.frame < 0) return 1;
    if (q === 5) return Math.hypot(x - K[0], y - K[1], z - K[2]) / DRIFT[4];
    if (q && q !== FAR) {
      const T = this.shadows?.getCascadeTransformMatrix(q - 1)?.m;
      if (!T) return 1;
      const near = DRIFT[q - 1], sun = this.shadows!.getLight().getShadowDirection();
      if (sun.x * K[8] + sun.y * K[9] + sun.z * K[10] < NOON) return 1;
      let off = 0;
      for (let r = 0; r < 2; r++) {
        const a = T[r], b = T[4 + r], c = T[8 + r], o = r * 4, size = Math.hypot(a, b, c), turned = Math.abs(a - K[o]) + Math.abs(b - K[o + 1]) + Math.abs(c - K[o + 2]);
        // in metres: how far the map has moved over the eye, and what its turning makes of 300 m
        off = Math.max(off, (Math.abs((a - K[o]) * x + (b - K[o + 1]) * y + (c - K[o + 2]) * z + T[12 + r] - K[o + 3]) + turned * 300) / size);
      }
      return off / near;
    }
    // the picture: right, up and forward are the columns of the view's matrix
    const V = this.scene.getViewMatrix().m, P = this.scene.getProjectionMatrix().m, e = this.scene.activeCamera!.globalPosition, same = V[2] * K[0] + V[6] * K[1] + V[10] * K[2], level = V[1] * K[3] + V[5] * K[4] + V[9] * K[5];
    if (P[0] + P[5] * 100 !== K[9]) return 9;
    return Math.max(Math.sqrt(Math.max(0, 1 - Math.min(same, level)) / (1 - K[11])), Math.hypot(e.x - K[6], e.y - K[7], e.z - K[8]) / K[10]);
  }

  /** From now on the list is for the view as it is; `used`: how much of its room the last one had used up. */
  private aim(q: number, used: number): void {
    const M = this.made[q], K = M.for;
    if (q === 5) { K[0] = this.at.x; K[1] = this.at.y; K[2] = this.at.z; return; }
    if (q && q !== FAR) {
      const T = this.shadows?.getCascadeTransformMatrix(q - 1)?.m;
      for (let k = 0; k < 3; k++) K[8 + k] = this.sun[k];
      if (T) for (let r = 0; r < 2; r++) { K[r * 4] = T[r]; K[r * 4 + 1] = T[4 + r]; K[r * 4 + 2] = T[8 + r]; K[r * 4 + 3] = T[12 + r]; }
      return;
    }
    const V = this.scene.getViewMatrix().m, P = this.scene.getProjectionMatrix().m, e = this.scene.activeCamera!.globalPosition, S = this.sides, room = (this.room = q ? 12 : Math.min(4, Math.max(0.5, view.speed * 0.12)));
    const same = V[2] * K[0] + V[6] * K[1] + V[10] * K[2], went = Math.hypot(e.x - K[6], e.y - K[7], e.z - K[8]);
    // whoever turns quickly gets more room, so that not every frame needs new lists
    M.wide = same > 0.5 && used >= SOON && went < K[10] * SOON && this.frame - M.frame < 6 ? Math.min(0.2, M.wide * 1.6) : Math.max(0.035, M.wide * 0.8);
    const c = Math.cos(M.wide), s = Math.sin(M.wide), lx = Math.hypot(P[0], 1), ly = Math.hypot(P[5], 1);
    for (let i = 0; i < 4; i++) {
      // left, right, below, above: the plane through the eye, turned outwards
      const sign = i & 1 ? -1 : 1, up = i > 1 ? 1 : 0, f = (up ? P[5] : P[0]) * sign, l = up ? ly : lx, o = i * 4;
      for (let k = 0; k < 3; k++) S[o + k] = ((f * V[k * 4 + up] + V[k * 4 + 2]) / l) * c + V[k * 4 + 2] * s;
      S[o + 3] = room - (S[o] * e.x + S[o + 1] * e.y + S[o + 2] * e.z);
    }
    this.path += Math.hypot(e.x - this.eye.x, e.y - this.eye.y, e.z - this.eye.z);
    this.eye.copyFrom(e);
    K.set([V[2], V[6], V[10], V[1], V[5], V[9], e.x, e.y, e.z, P[0] + P[5] * 100, room, c]);
  }

  /** Is the box of a tile, at place o, in the picture? Leaves in `open` which sides of the picture go through it: only those are asked for its houses. */
  private through(b: ArrayLike<number>, o: number): boolean {
    const S = this.sides, L = this.open;
    this.opens = 0;
    for (let i = 0; i < 16; i += 4) {
      const a = S[i], c = S[i + 1], e = S[i + 2], d = S[i + 3], x = a > 0 ? 3 : 0, y = c > 0 ? 4 : 1, z = e > 0 ? 5 : 2;
      if (a * b[o + x] + c * b[o + y] + e * b[o + z] + d < 0) return false;
      if (a * b[o + 3 - x] + c * b[o + 5 - y] + e * b[o + 7 - z] + d < 0) { const n = this.opens; L[n] = i; L[n + 1] = x; L[n + 2] = y; L[n + 3] = z; this.opens = n + 4; }
    }
    return true;
  }
  private inside(b: ArrayLike<number>, o: number): boolean {
    const S = this.sides, L = this.open;
    for (let n = 0; n < this.opens; n += 4) { const i = L[n]; if (S[i] * b[o + L[n + 1]] + S[i + 1] * b[o + L[n + 2]] + S[i + 2] * b[o + L[n + 3]] + S[i + 3] < 0) return false; }
    return true;
  }

  /** Asks everybody again before the sun has gone farther than what is known of its light allows. (A list made before that holds a little longer, see `moved`.) */
  private noon(): void {
    const d = this.shadows!.getLight().getShadowDirection(), S = this.sun;
    if (d.x * S[0] + d.y * S[1] + d.z * S[2] > MORNING) return;
    const l = Math.hypot(d.x, d.y, d.z) || 1, flat = Math.hypot(d.x, d.z);
    S[0] = d.x / l; S[1] = d.y / l; S[2] = d.z / l;
    S[3] = Math.atan2(-d.z, -d.x); S[4] = Math.min(1e3, Math.max(0, -d.y) / Math.max(flat, 1e-6));
    this.day++;
    this.formed++;
  }

  /** Where in `seen` it says which groups of this unit the eye may see until the next lists are made. */
  private faces(b: Body, unit: number): number {
    const at = unit * SEEN, { eye, room } = this;
    if (this.path + room <= b.good[unit]) return at;
    const o = unit * UNIT, U = b.units, d = Math.hypot(eye.x - U[o], eye.z - U[o + 1]) - U[o + 4] - U[o + 5], slack = room + Math.max(3, d * 0.04);
    b.seen[at] = facing(U, o, eye.x, eye.y, eye.z, slack, b.seen, at + 1);
    b.good[unit] = this.path + slack;
    return at;
  }

  /** Is this unit in the picture? */
  private holds(U: Float32Array, o: number): boolean {
    const S = this.sides, x = U[o], z = U[o + 1], c = U[o + 2], s = U[o + 3], hu = U[o + 4], hv = U[o + 5];
    for (let i = 0; i < 16; i += 4) {
      const a = S[i], e = S[i + 2];
      if (a * x + e * z + S[i + 3] + S[i + 1] * (S[i + 1] > 0 ? U[o + 7] : U[o + 6]) + Math.abs(a * c + e * s) * hu + Math.abs(e * c - a * s) * hv < 0) return false;
    }
    return true;
  }

  /** All that the eye sees of a tile or of a house. */
  private show(b: Body | null | undefined, to: number): void {
    if (!b) return;
    const every = this.every, see = every ? ALL : b.seen, step = b.step, bridge = every ? 0 : this.bridged;
    for (const s of b.spans) s?.bundle.runs[to].part();
    for (let u = 0; u < b.n; u++) {
      if (b.n > 1 && !view.off && !this.holds(b.units, u * UNIT)) continue;
      const at = every ? 0 : this.faces(b, u);
      for (let i = 0; i < 3; i++) { const s = b.spans[i]; if (s) s.bundle.runs[to].faces(s.start, s.faces, u * GROUPS * step, step, see, at, bridge); }
    }
  }

  /** The same for a map of the sun, or for the mirror. `whole`: all that is in the picture; `fine`: what only the finest map gets as well. */
  private cast(b: Body | null | undefined, to: number, whole: boolean, fine: boolean): void {
    if (!b) return;
    const some = !whole && !this.every, see = some ? this.sunlit(b) : ALL, { step, n } = b;
    for (let i = 0; i < 3; i++) {
      const s = b.spans[i], C = !s ? null : whole || (!s.shade && s.page.casts) ? s.faces : s.shade;
      if (!s || !C) continue;
      // a single house has two lists for the sun, the first of them for the finest map alone
      const two = C === s.shade && step === 1, R = s.bundle.runs[to];
      R.part();
      for (let k = two && !fine ? n : 0, e = two ? 2 * n : n; k < e; k++) R.faces(s.start, C, k * GROUPS * step, step, see, some ? (k < n ? k : k - n) * SEEN : 0, this.every ? 0 : this.shaded);
    }
  }
  /** Says for each unit which groups the sun may light. */
  private sunlit(b: Body): Uint8Array {
    if (b.day !== this.day) { b.day = this.day; for (let u = 0; u < b.n; u++) b.lit[u * SEEN] = lit(b.units, u * UNIT, this.sun[3], this.sun[4], b.lit, u * SEEN + 1); }
    return b.lit;
  }

  /** The lists of the picture for what is of level 0 and 1, or `far`: 2 and 3. Returns how many pieces it is. */
  private picture(far: boolean): number {
    const pages = far ? this.outer : this.inner;
    for (const p of pages) for (let i = 0; i < 3; i++) p.clear(i);
    const all = view.off, box = this.box, every = this.every, bridge = every ? 0 : this.bridged;
    for (const k of this.order) {
      const t = this.tiles[k];
      if (t.now === NOTHING || (this.hid[k] && !all) || (far ? t.now === 1 && t.next < 2 : t.now !== 1 && t.next !== 1)) continue;
      if (!all && !this.through(box, k * 6)) continue;
      if (t.next >= 0) { if (far === t.now > 1) this.show(t.body[t.now], GOING); if (far === t.next > 1) this.show(t.body[t.next], COMING); continue; }
      const one = t.now === 1 ? t.body[1] : null, S = t.street;
      if (!one || !S) { this.show(t.body[t.now], STEADY); continue; }
      const [walls, glass] = one.spans, W = walls?.bundle.runs, G = glass?.bundle.runs, ws = walls?.start ?? 0, gs = glass?.start ?? 0, wf = walls?.faces as Uint32Array, gf = glass?.faces as Uint32Array, { B, T } = S, see = every ? ALL : one.seen;
      W?.[STEADY].part(); G?.[STEADY].part();
      for (let b = 0, q = 0; b < S.hid.length; b++, q += BLOCK) {
        if ((S.hid[b] && !all) || (!all && !this.inside(B, q))) continue;
        const at = every ? 0 : this.faces(one, b), o = b * SIZE;
        if (!S.own[b]) { W?.[STEADY].faces(ws, wf, o, HOUSES, see, at, bridge); G?.[STEADY].faces(gs, gf, o, HOUSES, see, at, bridge); continue; }
        // neighbours that are part of the tile go together, and nothing that lies between them
        W?.[STEADY].part(); G?.[STEADY].part();
        const first = B[q + 6], n = B[q + 7];
        for (let i = 0, from = -1; i <= n; i++) {
          const h = first + i, f = i < n ? S.now[h] : NONE, c = i < n ? S.next[h] : NONE;
          if (f === TILED && c === NONE) { if (from < 0) from = i; continue; }
          if (from >= 0) { W?.[STEADY].some(ws, wf, o, from, i, see, at); G?.[STEADY].some(gs, gf, o, from, i, see, at); from = -1; }
          if (i === n || (f !== TILED && !all && !this.inside(T, h * ROW + 7))) continue;
          if (c === NONE) { this.show(S.body[f][h], STEADY); continue; }
          for (const [form, to] of [[f, GOING], [c, COMING]]) {
            if (form !== TILED) this.show(S.body[form][h], to);
            else { W?.[to].some(ws, wf, o, i, i + 1, see, at); G?.[to].some(gs, gf, o, i, i + 1, see, at); }
          }
        }
        W?.[STEADY].part(); G?.[STEADY].part();
      }
    }
    let n = 0;
    for (const p of pages) for (let i = 0; i < 3; i++) n += p.count(i);
    return n;
  }

  /** The lists of a map of the sun (1 to 4), or of the mirror (5). */
  private others(q: number): number {
    const to = MAP + q - 1, map = q - 1, mirror = q === 5, K = this.made[q].for, all = view.off, whole = mirror || this.thick, box = this.box, some = !whole && !this.every, bridge = this.every ? 0 : this.shaded;
    for (const p of this.flat) p.clear(to);
    // half the width of what the map covers, and how much wider it is taken
    const u = mirror ? 1 : 1 + DRIFT[map] * Math.hypot(K[0], K[1], K[2]), v = mirror ? 1 : 1 + DRIFT[map] * Math.hypot(K[4], K[5], K[6]), a = Math.abs(K[0]), b = Math.abs(K[1]), c = Math.abs(K[2]), d = Math.abs(K[4]), e = Math.abs(K[5]), f = Math.abs(K[6]);
    const sees = (Q: ArrayLike<number>, o: number): boolean => {
      const x = (Q[o] + Q[o + 3]) / 2, y = (Q[o + 1] + Q[o + 4]) / 2, z = (Q[o + 2] + Q[o + 5]) / 2, ex = Q[o + 3] - x, ey = Q[o + 4] - y, ez = Q[o + 5] - z;
      // a mirror this small shows nothing of what is far and small
      if (mirror) return Math.hypot(ex, ey, ez) > Math.hypot(x - K[0], y - K[1], z - K[2]) * 0.05;
      return Math.abs(K[0] * x + K[1] * y + K[2] * z + K[3]) - ex * a - ey * b - ez * c <= u && Math.abs(K[4] * x + K[5] * y + K[6] * z + K[7]) - ex * d - ey * e - ez * f <= v;
    };
    for (const k of this.order) {
      const t = this.tiles[k];
      if (t.now === NOTHING || (!all && (mirror ? this.hid[k] : this.dark[k])) || !(all || sees(box, k * 6))) continue;
      // the mirror of the cars, and the widest map
      if ((mirror || map === 3) && t.state[3] === "there") { this.cast(t.body[3], to, whole, false); continue; }
      const one = t.now === 1 ? t.body[1] : null, S = t.street;
      if (!one || !S) { this.cast(t.body[t.now], to, whole, false); continue; }
      const [walls, glass] = one.spans, W = walls?.bundle.runs[to], G = whole ? glass?.bundle.runs[to] : undefined, ws = walls?.start ?? 0, gs = glass?.start ?? 0, wf = (whole ? walls?.faces : walls?.shade) as Uint32Array, gf = glass?.faces as Uint32Array, { B, T } = S, see = some ? this.sunlit(one) : ALL;
      W?.part(); G?.part();
      for (let r = 0, p = 0; r < S.dark.length; r++, p += BLOCK) {
        if (!all && ((S.dark[r] && !mirror) || !sees(B, p))) continue;
        const o = r * SIZE, at = some ? r * SEEN : 0;
        if (!S.own[r] || map === 2) { W?.faces(ws, wf, o, HOUSES, see, at, bridge); G?.faces(gs, gf, o, HOUSES, see, at, bridge); continue; }
        const first = B[p + 6], n = B[p + 7];
        for (let i = 0, from = -1; i <= n; i++) {
          if (i < n && S.now[first + i] === TILED) { if (from < 0) from = i; continue; }
          if (from >= 0) { W?.some(ws, wf, o, from, i, see, at); G?.some(gs, gf, o, from, i, see, at); from = -1; }
        }
        for (let h = first; h < first + n; h++) {
          const form = S.now[h];
          if (form === TILED || !(all || sees(T, h * ROW + 7))) continue;
          // level 0 stands farther off than the finest map reaches: only what is large throws a shadow into it
          this.cast(S.body[form][h], to, whole, map === 0 && form === FINE);
        }
        W?.part(); G?.part();
      }
    }
    let n = 0;
    for (const p of this.flat) n += p.count(to);
    return n;
  }
}
