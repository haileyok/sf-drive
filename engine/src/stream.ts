/**
 * The city in cells with levels of detail (engine/tools/tile.ts, top.ts): what is near comes finely, what is far coarsely, and only that lies on the card. A cell and a thing at one level is
 * a unit; units come in packs over the line, are opened in workers, get their full size on the card (wgsl/unit.wgsl), and leave it when something else needs the room.
 */
import unitCode from "../wgsl/unit.wgsl?raw";
import { Gauge } from "./gauge";
import type { Ask, Got } from "./load.worker";
import type { Job, Laid } from "./tree.worker";
import { fetchPacked } from "./packed";
import { TOP_FREE } from "./tree";
import { ROOM, type Body } from "./figures";
import { PLACE } from "./tree";
import { BACKS } from "./most";
import { MASK, type Masks, type Pic } from "./pictures";
import { AIR, MOST_LIGHTS, TREE_WORDS, SPARE, type Scene, type SceneJson } from "./scene";

/** level | x, z, x, z | unit (-1: nothing there, -2: never drawn itself) | first thing, how many | children */
type Cell = [number, number, number, number, number, number, number, number, number[]];
/** pack, place in it, bytes, corners, triangles, nodes, box */
type Unit = [number, number, number, number, number, number, number, number, number, number, number, number];
interface CellsJson { levels: { size: number; from: number }[]; /** the level that does for a first picture of what is near */ first: number; cells: Cell[]; units: Unit[]; packs: number[]; /** the packs' files */ names?: string[]; kinds: number[][]; moving: { name: string; kind: number }[]; /** of units that bend: the first node of each tier of their tree */ tiers?: Record<string, number[]>; most: [number, number, number]; /** where the eye may be: x, z, x, z */ block?: number[]; /** cells that are whole tiles of the city, and the name of what tells more about each */ tiles?: [number, string][] }
/** A tile (engine/tools/tile.ts): the same with numbers of its own; its last cell is the tile itself. Kinds go by what is in them, for many tiles have the same; -1: nothing at that level, -2: there is, but not here. */
interface TileJson { cells: Cell[]; units: Unit[]; packs: number[]; names: string[]; kinds: { hash: string; units: number[] }[] }
/** What one sees from where one starts, in one small file (engine/tools/opening.mjs): place and compass | its units: place in the file, bytes, corners, triangles, nodes, box | thing or -1 and unit | pictures: number, size, place, bytes */
type Tell = (name: string, level: number, node: number, tri: number, box: number[], body?: Body, count?: number) => void;
export interface Opening { at: [number, number, number, number]; bytes: number; units: number[][]; list: [number, number][]; pics: [number, number, number, number][]; /** 16 numbers for each thing of the list */ things?: number[] }
/** Milliseconds of the card that new parts of the city may take in one picture while one plays. */
export const GENTLE = 1.5;
/** What beginning a step costs the card, in numbers written: a tree of a few hundred nodes has as many tiers as one of thousands. */
const STEP = 8000;
/** Bytes handed to the card in one picture of a sixtieth of a second while one plays: more of them make it late. */
const HANDED = 4e6;
/** So many nodes the tree over cells and things may have, and places in the list of what its leaves name. */
const PIECES = 16384, TABLE = PIECES * 8;
/** Triangles go by blocks of 128, so that each has its own box (`clusters`, wgsl/cull.wgsl). */
const whole = (n: number, k: number) => (k === 1 ? Math.ceil(n / 128) * 128 : n);
const NOT = 0, ASKED = 1, HERE = 2, BEFORE = 1500, /** the levels whose few cells give a rough picture all round */ ROUGH = 4, /** what must be there before the opening may go when one walks off: the rough picture within some 120 m, the car before it */ LEAVE = 22, /** and with the cars and what else stands about, up to half a megabyte each */ SOON = 60, /** and what makes the near things as good as the opening shows them: levels 0 to 3 of what one sees within some 15 to 20 m */ FINE = 180;

/** Room for so many places in one of the big lists; keeps what is free in order. */
class Room {
  private free: [number, number][]; constructor(readonly size: number) { this.free = [[0, size]]; }
  /** Small ones from the bottom up, large ones (a 400th of all and more) from the top down, each into the first gap that will do: so the large ones find each other's gaps, not ones full of small things. */
  take(n: number): number {
    const F = this.free, big = n * 400 > this.size;
    for (let k = 0; k < F.length; k++) { const i = big ? F.length - 1 - k : k, f = F[i]; if (f[1] < n) continue; const at = big ? f[0] + f[1] - n : f[0]; if (!big) f[0] += n; f[1] -= n; if (!f[1]) F.splice(i, 1); return at; }
    return -1;
  }
  give(at: number, n: number) { if (!n) return; let i = 0; while (i < this.free.length && this.free[i][0] < at) i++; this.free.splice(i, 0, [at, n]); const f = this.free; if (i + 1 < f.length && f[i][0] + f[i][1] === f[i + 1][0]) { f[i][1] += f[i + 1][1]; f.splice(i + 1, 1); } if (i > 0 && f[i - 1][0] + f[i - 1][1] === f[i][0]) { f[i - 1][1] += f[i][1]; f.splice(i, 1); } }
}

export class Stream {
  scene!: Scene; gauge!: Gauge; masks!: Masks; /** where the means of the pictures lie in `words`, counted in single numbers; 0: there are none */ means = 0; /** the materials, and the pictures of those with more than four */ mats!: Uint32Array; refs!: Uint32Array; /** compressed bytes that came so far */ bytes = 0; /** units drawn, triangles in them, things */ drawn = { units: 0, triangles: 0, things: 0 };
  private j!: CellsJson; private state!: Uint8Array; private place!: Int32Array; private used!: Float64Array; private rooms!: Room[]; private things!: Float32Array<ArrayBuffer>; private thingsU!: Uint32Array; private device!: GPUDevice; private roots: number[] = []; private open = new Set<number>();
  private loaders: Worker[] = []; private flying = 0; private got: { unit: number; data: ArrayBuffer }[] = []; private pipes!: GPUComputePipeline[]; private layout!: GPUBindGroupLayout; private trees!: Worker; private building: { units: Set<number>; triangles: number; list: [number, number, number][] } | null = null; /** cell, thing or -1, unit of everything that is drawn now */ list: [number, number, number][] = []; private onCard = new Set<number>(); private changed = true; private at: [number, number, number] = [NaN, 0, 0]; private asked = 0; /** what moves: unit, level, whether it is the car one drives, which comes first */ private pinned: [number, number, number][] = []; private last = 0;
  private most = 8192;

  static async open(device: GPUDevice, base: string, json: SceneJson, eye: [number, number, number], yaw: number): Promise<Stream> {
    const s = new Stream(), file = (f: string) => fetchPacked(`${base}/${f}`); s.base = base; s.device = device; s.gauge = new Gauge(device);
    const [cells, things, mats, recs, refs, means] = await Promise.all([file("cells.json").then((r) => r.json()) as Promise<CellsJson>, file("things.bin").then((r) => r.arrayBuffer()).catch(() => new ArrayBuffer(0)), ...["mats.bin", "recs.bin", "texrefs.bin"].map((f) => file(f).then((r) => r.arrayBuffer())), file("means.bin").then((r) => r.arrayBuffer()).catch(() => new ArrayBuffer(0))]) as [CellsJson, ArrayBuffer, ArrayBuffer, ArrayBuffer, ArrayBuffer, ArrayBuffer]; s.j = cells; s.mats = new Uint32Array(mats); json.materials?.forEach((m, i) => { if (/^wires\/(contact|span|power|cable)/.test(m)) s.mats[i * 32 + 1] |= 64; /* seen from inside only (wgsl/lib.wgsl INWARD): in houses at a corner the room behind one front reached out before the windows of the other */ if (/^houses\/room (wall|back lit|ceiling|floor)/.test(m)) s.mats[i * 32 + 1] |= 128; if (/^trees\/.*_(cluster|plain) leaves$/.test(m)) s.mats[i * 32 + 1] |= 256; }); s.refs = new Uint32Array(refs);
    if (!new URLSearchParams(location.search).has("noopening")) { const o = await fetch(`${base}/opening.json`).then((r) => (r.ok ? r.json() as Promise<Opening> : null)).catch(() => null); if (o && Math.hypot(o.at[0] - eye[0], o.at[2] - eye[2]) < 0.5 && Math.abs(((yaw - o.at[3] + 540) % 360) - 180) < 8) { s.opening = o; s.extra = cells.units.length; for (const u of o.units) cells.units.push([-1, ...u] as Unit); } }
    const n = cells.units.length, mine: ArrayBuffer = s.opening?.things ? Uint32Array.from(s.opening.things).buffer : things; s.state = new Uint8Array(n + 8192); s.place = new Int32Array((n + 8192) * 3).fill(-1); s.used = new Float64Array(n + 8192); s.count = mine.byteLength / 64; s.thingRoom.take(s.count); s.thingsU = new Uint32Array((s.count + 8192) * 16); s.thingsU.set(new Uint32Array(mine)); s.things = new Float32Array(s.thingsU.buffer as ArrayBuffer); s.most = 16384; for (const [c, name] of cells.tiles ?? []) s.tiles.set(c, { name, asked: false });
    const child = new Set(cells.cells.flatMap((c) => c[8])); cells.cells.forEach((_, i) => { if (!child.has(i)) s.roots.push(i); });
    // room: the most that any place in the block needs, and half as much again for what comes before the old goes
    const S = GPUBufferUsage.STORAGE, D = GPUBufferUsage.COPY_DST, limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize), room = (k: number, per: number) => Math.min(Math.ceil(cells.most[k] * 1.5) + 4096 + (cells.tiers ? ROOM[k] : 0), Math.floor(limit / per)); s.rooms = [new Room(room(0, 32)), new Room(room(1, 48)), new Room(room(2, 80))];
    const buf = (label: string, size: number, more = 0) => device.createBuffer({ label, size: Math.ceil(size / 16) * 16, usage: S | D | more }), [R0, R1, R2] = s.rooms.map((r) => r.size);
    const off: Record<string, number> = {}; let w = 0; const part = (name: string, vec4s: number) => { off[name] = w; w += vec4s; }; part("inst", (s.most + SPARE) * 8); part("mats", Math.ceil(mats.byteLength / 16)); part("recs", Math.ceil(recs.byteLength / 16)); part("refs", Math.ceil(refs.byteLength / 16)); part("tlas", TABLE / 4 + SPARE / 4); part("lights", MOST_LIGHTS * 4); part("grid", TREE_WORDS / 4); part("air", AIR * 2);
    // cut-out materials by their picture (the first of a material's 32 words are family, flags, colour), and room for a mask for each such picture
    const of = new Map<number, number[]>(), pic = new Map(((json as SceneJson & { pics?: Pic[] }).pics ?? []).map((p, i) => [((p.class << 16) | p.layer) >>> 0, i])), count = s.mats.length / 32; for (let i = 0; i < count; i++) { const p = s.mats[i * 32 + 1] & 1 ? pic.get(s.mats[i * 32 + 2]) : undefined; if (p !== undefined) (of.get(p) ?? of.set(p, []).get(p)!).push(i); }
    w = Math.ceil(w / 16) * 16; part("masks", Math.ceil(count / 64) * 16); part("mask", (of.size * MASK) / 16); part("means", Math.ceil(pic.size / 4)); s.means = means.byteLength === pic.size * 4 && pic.size ? off.means * 4 : 0; s.masks = { at: off.masks * 16, first: off.mask * 16, of };
    const words = buf("words", w * 16 + BACKS, GPUBufferUsage.COPY_SRC); device.queue.writeBuffer(words, off.masks * 16, new Uint32Array(Math.ceil(count / 64) * 64).fill(0xffffffff)); if (s.means) device.queue.writeBuffer(words, off.means * 16, means); for (const [f, b] of [["mats", mats], ["recs", recs], ["refs", refs]] as const) device.queue.writeBuffer(words, off[f] * 16, b, 0, b.byteLength & ~3);
    s.scene = { lamps: new Float32Array(0), json: { ...json, instances: s.most, tris: 0, moving: cells.moving.map((m) => ({ name: m.name, node: 0, tri: 0, box: [] })) }, verts: buf("verts", R0 * 32), tris: buf("tris", R1 * 16), btris: buf("btris", R1 * 48), nodes: buf("nodes", (R2 + TOP_FREE + PIECES) * 80), words, at: { inst: off.inst, mats: off.mats, recs: off.recs, refs: off.refs, tlas: off.tlas, lights: off.lights, grid: off.grid, air: off.air, masks: off.masks }, textures: [], bytes: 0, top: R2, moves: TABLE, stream: s };
    s.clusters = buf("clusters", Math.ceil(R1 / 128) * 32); s.boxes = buf("boxes of a unit", cells.units.reduce((a, u) => Math.max(a, u[5]), 200000) * 32); const C = GPUShaderStage.COMPUTE, module = device.createShaderModule({ code: unitCode }); s.layout = device.createBindGroupLayout({ entries: (["uniform", "read-only-storage", "storage", "storage", "storage", "storage", "read-only-storage", "storage", "storage"] as GPUBufferBindingType[]).map((type, binding) => ({ binding, visibility: C, buffer: { type, hasDynamicOffset: !binding } })) }); const pl = device.createPipelineLayout({ bindGroupLayouts: [s.layout] });
    s.pipes = await Promise.all(["corners", "triangles", "branches", "edges", "grow", "bound"].map((entryPoint) => device.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint } })));
    s.loaders = Array.from({ length: 4 }, () => { const l = new Worker(new URL("./load.worker.ts", import.meta.url), { type: "module" }); l.onmessage = (e: MessageEvent<Got>) => { const m = e.data; if ("data" in m) { s.got.push(m); s.waiting += s.j.units[m.unit][2]; } else if ("bytes" in m) { s.bytes += m.bytes; s.clock(m.bytes); } else if ("line" in m) { s.clock(0); s.lines_ += m.line; } else { console.warn("a part of the city didn't come:", m.failed); for (const u of m.units) { s.state[u] = NOT; s.asked--; s.way.delete(u); s.flying -= s.j.units[u][2]; } s.changed = true; } }; return l; });
    s.trees = new Worker(new URL("./tree.worker.ts", import.meta.url), { type: "module" }); s.trees.onmessage = (e: MessageEvent<Laid>) => s.show(e.data); s.hand(0, 0);
    for (const m of cells.moving) cells.kinds[m.kind].forEach((u, l) => { if (u >= 0) s.pinned.push([u, l, /^(coupe\/|walkers\/her )/.test(m.name) ? 2 : m.name.startsWith("walkers/") ? 1 : 0]); });
    return s;
  }
  private base = ""; private tell: Tell | null = null;
  /** tiles of which only the coarsest cell is known, by that cell */ private tiles = new Map<number, { name: string; asked: boolean }>(); /** how many things there are; how many tiles are on their way */ private count = 0; private coming = 0; private kindOf = new Map<string, number>(); /** hands over a tile's lamps and its middle */ lamps: ((lamps: Float32Array<ArrayBuffer>, at: [number, number]) => void) | null = null;
  /** Tells the worker that lays things out about units and things from these numbers on. */
  private hand(units: number, things: number) { const U = this.j.units, boxes = new Float32Array((U.length - units) * 6); for (let i = units; i < U.length; i++) for (let k = 0; k < 6; k++) boxes[(i - units) * 6 + k] = U[i][6 + k]; const t = this.things.slice(things * 16, this.count * 16); this.trees.postMessage({ things: t, boxes, units, first: things } satisfies Job, [boxes.buffer, t.buffer]); }
  /** One comes near a tile: what is in it is asked for once. */
  private approach(i: number, d: number) { const t = this.tiles.get(i); if (!t || t.asked || d > this.j.levels[this.j.cells[i][0]].from * 1.3) return; this.ahead_.push([i, this.playing && this.slow ? this.away(this.j.cells[i]) : 0]); }
  private ahead_: [number, number][] = [];
  /** Half a megabyte each, and nine of them round one: on a slow line first the street one stands in, then one after the other, the nearest first. */
  private welcome() { const w = this.ahead_.sort((a, b) => a[1] - b[1]); this.ahead_ = []; for (const [i, r] of w) { if (r > 110 && (this.coming || this.left().near > 2e5)) break; this.enter(i); } }
  private enter(i: number) { const t = this.tiles.get(i)!; t.asked = true; this.coming++; const file = (f: string) => fetchPacked(`${this.base}/tiles/${t.name}.${f}`); void Promise.all([file("json").then((r) => r.json()) as Promise<TileJson>, file("things.bin").then((r) => r.arrayBuffer()), file("lamps.bin").then((r) => r.arrayBuffer())]).then(([j, a, b]) => { const mine = this.adding.then(() => { this.tiles.delete(i); return this.add(i, t.name, j, new Uint32Array(a), new Float32Array(b)); }); this.adding = mine.catch(() => undefined); return mine; }).catch((e) => { console.warn(`a tile didn't come: ${t.name}: ${String(e)}`); setTimeout(() => { t.asked = false; this.changed = true; }, 3000); }).finally(() => { this.coming--; this.changed = true; }); }
  /** tiles are taken in one after the other, */ private adding: Promise<unknown> = Promise.resolve();
  /** each in small steps between the pictures while one plays: a fine tile has thousands of kinds, units and things, and a browser without a compiler takes some 40 ms for them. */
  private async add(i: number, name: string, t: TileJson, things: Uint32Array, lamps: Float32Array<ArrayBuffer>) {
    let from = performance.now(); const rest = (): Promise<void> | null => (this.playing && performance.now() - from > 2.5 ? new Promise((g) => setTimeout(() => { from = performance.now(); g(); }, 4)) : null);
    const j = this.j, old = this.known.get(i), packs = j.packs.length, cells = old?.cells ?? j.cells.length, units = j.units.length, first = this.thingRoom.take(things.length / 16), c = j.cells[i]; if (!old) { j.packs.push(...t.packs); (j.names ??= []).push(...t.names); }
    // room first, for a unit may be asked about as soon as it is there
    const n = units + (old ? 0 : t.units.length), m = first + things.length / 16; if (n > this.state.length) { const size = n * 2, a = new Uint8Array(size), b = new Int32Array(size * 3).fill(-1), d = new Float64Array(size); a.set(this.state); b.set(this.place); d.set(this.used); this.state = a; this.place = b; this.used = d; } if (m * 16 > this.thingsU.length) { const a = new Uint32Array(m * 32); a.set(this.thingsU); this.thingsU = a; this.things = new Float32Array(a.buffer); }
    const number = old?.units ?? new Int32Array(t.units.length).fill(-1), take = (u: number) => { if (number[u] < 0) { const q = t.units[u]; q[0] += packs; number[u] = j.units.push(q) - 1; } return number[u]; }, kinds = old?.kinds ?? new Uint32Array(t.kinds.length), /** kind, level, unit: known to all only when the worker knows their boxes */ later: number[] = [];
    if (!old) for (let q = 0; q < kinds.length; q++) { const k = t.kinds[q]; let n = this.kindOf.get(k.hash); if (n === undefined) { n = j.kinds.push(k.units.map(() => -2)) - 1; this.kindOf.set(k.hash, n); } const mine = j.kinds[n]; k.units.forEach((u, l) => { if (u === -1) mine[l] = -1; else if (u >= 0 && mine[l] < 0) later.push(n!, l, take(u)); }); kinds[q] = n; if ((q & 63) === 63) { const w = rest(); if (w) await w; } }
    this.thingsU.set(things, first * 16); for (let k = first; k < m; k++) { const o = k * 16 + 12; this.thingsU[o] = kinds[this.thingsU[o]]; if ((k & 511) === 511) { const w = rest(); if (w) await w; } }
    const last = t.cells.length - 1; for (let n = 0; n < last; n++) { const q = t.cells[n]; if (q[5] >= 0) q[5] = take(q[5]); q[6] += first; for (let k = 0; k < q[8].length; k++) q[8][k] += cells; } { const w = rest(); if (w) await w; }
    const U = j.units, boxes = new Float32Array((U.length - units) * 6); for (let n = units; n < U.length; n++) { const q = U[n], o = (n - units) * 6; boxes[o] = q[6]; boxes[o + 1] = q[7]; boxes[o + 2] = q[8]; boxes[o + 3] = q[9]; boxes[o + 4] = q[10]; boxes[o + 5] = q[11]; if ((n & 255) === 255) { const w = rest(); if (w) await w; } }
    // now it counts
    for (let k = 0; k < later.length; k += 3) j.kinds[later[k]][later[k + 1]] = later[k + 2]; for (let n = 0; n < last; n++) j.cells[cells + n] = t.cells[n]; c[8] = t.cells[last][8].map((k) => k + cells); this.count = Math.max(this.count, m); this.known.set(i, { name, cells, many: last, units: number, kinds, first, things: m - first, here: true }); const own = this.things.slice(first * 16, m * 16); this.trees.postMessage({ things: own, boxes, units, first } satisfies Job, [boxes.buffer, own.buffer]); if (lamps.length && !old) this.lamps?.(lamps, [(c[1] + c[3]) / 2, (c[2] + c[4]) / 2]);
  }
  /** What is known of the tiles that have come, by their coarsest cell: a second visit needn't learn it again. */
  private known = new Map<number, { name: string; /** the first of its cells, and how many there are */ cells: number; many: number; /** what its units and kinds are called here */ units: Int32Array; kinds: Uint32Array; /** where its things lie, and how many */ first: number; things: number; here: boolean }>();
  /** where things lie: what a tile left far behind gives back others take */ private thingRoom = new Room(2 ** 31); private forgotAt = 0;
  /** Now and then the things and cells of tiles far behind are let go (64 bytes a thing here and more in the worker, thousands of them a tile); if one comes back, they are fetched again. */
  private forget() {
    if (this.now - this.forgotAt < 2000 || this.building || this.coming) return; this.forgotAt = this.now; let drawn: Set<number> | null = null;
    for (const [i, t] of this.known) {
      if (!t.here) continue; const c = this.j.cells[i]; if (Math.hypot(Math.max(0, c[1] - this.at[0], this.at[0] - c[3]), Math.max(0, c[2] - this.at[2], this.at[2] - c[4])) < 900) continue;
      drawn ??= new Set(this.list.map((l) => l[0])); let still = false; for (let k = t.cells; k < t.cells + t.many && !still; k++) still = drawn.has(k); if (still) continue;
      c[8] = []; this.open.delete(i); this.holes.delete(i); for (let k = t.cells; k < t.cells + t.many; k++) { this.open.delete(k); this.holes.delete(k); const q = this.j.cells[k]; this.j.cells[k] = [q[0], q[1], q[2], q[3], q[4], -1, 0, 0, []] as Cell; }
      this.thingRoom.give(t.first, t.things); t.here = false; this.tiles.set(i, { name: t.name, asked: false });
    }
  }
  /** Calls back for every level of a moving thing that is on the card, now and later. */
  watch(f: Tell) { this.tell = f; for (const m of this.j.moving) this.j.kinds[m.kind].forEach((u, l) => { if (u >= 0 && this.state[u] === HERE) this.told(m.name, l, u); }); }
  private told(name: string, l: number, u: number) { const p = this.place, q = this.j.units[u], t = this.j.tiers?.[u]; this.tell?.(name, l, p[u * 3 + 2], p[u * 3 + 1], q.slice(6), t && { at: [p[u * 3], p[u * 3 + 1], p[u * 3 + 2]], n: [q[3], q[4], q[5]], tiers: t }, q[4]); }
  /** Room in the big lists for corners, triangles and nodes that are made on the card. */
  reserve(n: [number, number, number]): [number, number, number] | null { return this.fit(n) as [number, number, number] | null; }

  private want = new Map<number, number>();
  /** Asks for a unit; what has the lowest number comes first. Says whether it is there. */
  private need(u: number, first: number): boolean { if (u < 0) return true; this.used[u] = this.now; if (this.state[u] === HERE) return true; const w = this.want.get(u); if (this.state[u] === NOT && (w === undefined || first < w) && !(this.refused.get(u)! > this.now)) this.want.set(u, first); return false; }
  /** pieces that found no room on the card, and until when they aren't asked for again */ private refused = new Map<number, number>();
  private now = 0;
  /** `over`, `seen`: how near the cell above is and whether one sees it: it can only give way when all below it are there, so none of them may be asked for later than it deserves. */
  /** What is to be drawn of a cell: itself or its children. False: something of it is still missing; then what is there is drawn. */
  private cut(i: number, out: number[], coarse: boolean, over = Infinity, seen = false): boolean {
    const c = this.j.cells[i], real = this.away(c),
      // what stands behind the houses, whichever way one looks, needn't be fine: from a street that is most of the city, and was two thirds of all that had to come
      hidden = this.playing && !this.high && real > 60 && !this.visible(c), d = real * this.bias * this.ease * (hidden ? 4 : 1), from = this.j.levels[c[0]].from; if (this.tiles.size && this.tiles.has(i)) this.approach(i, d); const kids = c[8]; const near = kids.length > 0 && (c[5] === -2 || (!(coarse && c[0] <= this.rough) && d * (c[0] <= 2 ? this.haste : 1) < from * (this.open.has(i) ? 1.12 : 1)));
    if (near) {
      if (c[5] >= -1 && !this.playing && c[0] === this.j.first) this.ask(c, d);                              // the coarse picture of what is near comes first
      const n = out.length; let all = true; const gives = this.playing && c[5] >= 0 && this.state[c[5]] === HERE, see = gives && (seen || this.sees(c, d)); const own = c[5] >= 0 && this.state[c[5]] === HERE, lacked = this.lacks; let gone = 0; for (const k of kids) { const m = out.length; if (this.cut(k, out, coarse, gives ? d : Infinity, see)) gone |= 1 << this.quarter(c, this.j.cells[k]); else { all = false; if (own) out.length = m; } } if (all) { this.open.add(i); return true; } if (c[5] >= -1 && this.playing && (c[5] < 0 || this.state[c[5]] === HERE || (this.stands(c[0], d) && (c[0] !== 2 || real > this.straight)))) this.ask(c, Math.min(d, over), seen); /* until the finer ones are all there, this one stands in for them */ if (c[5] < -1 || (c[5] >= 0 && this.state[c[5]] !== HERE)) return false; this.lacks = lacked;
      // it gives way quarter by quarter: rays pass through those of it whose finer cells are there (wgsl/rays.wgsl)
      if (gone && kids.length <= 4 && this.j.levels[this.j.cells[kids[0]][0]].size * 2 === this.j.levels[c[0]].size) this.holes.set(i, gone); else out.length = n; out.push(i); return true;
    }
    if (this.ask(c, Math.min(d, over), seen)) { this.open.delete(i); out.push(i); return true; }
    const lack = () => { if (this.opening && c[0] >= 3 && !this.aside(c) && (seen || this.sees(c, d))) this.lacks++; return false; }; if (!kids.length || coarse) return lack(); const n = out.length; for (const k of kids) if (!this.there(k, out)) { out.length = n; return lack(); } return true;
  }
  /** How far off a cell is, or will be within the next two seconds: what lies ahead of a car has to be there before it. */
  private away(c: Cell): number {
    let best = Infinity; const [x, , z] = this.at, [vx, vz] = this.pace, n = vx * vx + vz * vz > 9 ? 3 : 1;
    for (let k = 0; k < n; k++) { const X = x + vx * k, Z = z + vz * k, a = Math.hypot(Math.max(0, c[1] - X, X - c[3]), Math.max(0, c[2] - Z, Z - c[4])); if (a < best) best = a; } return best;
  }
  /** metres a second, east and north */ private pace = [0, 0]; private paceAt = 0; private wasAt = [NaN, 0];
  /** May a cell of this level stand in at this distance (of its nearest place) for finer ones still to come? Level 2 does for all that is near; a coarser one right before one's eyes is a heap of shards, and would
   *  come before what one needs. Level 1 has the size of level 0 and would only delay it. */
  private stands(level: number, d: number): boolean { const from = this.j.levels; let want = 0; while (want + 1 < from.length && d >= from[want + 1].from) want++; return level >= 2 && level - want <= (want < 2 ? 2 - want : 1); }
  /** how much sooner the finest two levels end while one goes fast: at the wheel they would come when one has passed */ haste = 1; /** the eye is over the roofs, where one sees more than from the street */ high = false;
  /** of cells that have given way in part: which quarters */ private holes = new Map<number, number>();
  /** Which quarter of a cell another lies in: 1 further east, 2 further north. */
  private quarter(c: Cell, k: Cell): number { return (k[1] + k[3] > c[1] + c[3] ? 1 : 0) | (k[2] + k[4] > c[2] + c[4] ? 2 : 0); }
  /** when there was no room last, and since when; how many times each distance counts */
  private tight = -1e9; private since = 0; private bias = 1;
  /** While one goes away from a cell, its children stay until the coarser one has come. */
  private there(i: number, out: number[]): boolean { if (this.now - this.tight < 1500) return false; const c = this.j.cells[i]; if (c[5] === -1 || (c[5] >= 0 && this.state[c[5]] === HERE)) { if (c[5] >= 0) this.used[c[5]] = this.now; out.push(i); return true; } if (!c[8].length) return false; for (const k of c[8]) if (!this.there(k, out)) return false; return true; }
  private sees(c: Cell, d: number): boolean { const x = Math.max(c[1], Math.min(c[3], this.at[0] + this.ahead[0] * 60)) - this.at[0], z = Math.max(c[2], Math.min(c[4], this.at[2] + this.ahead[1] * 60)) - this.at[2]; return d < 24 || (x * this.ahead[0] + z * this.ahead[1] > 0.6 * Math.hypot(x, z) && this.visible(c)); }
  /** What comes first. For a first picture without an opening: coarse cells one looks at (under BEFORE, for it waits for them), then the others. Once one is there: the rough picture all round, then the
   *  nearest, whatever its level; what one doesn't see from here later. */
  private ask(c: Cell, d: number, seen = false): boolean {
    const sees = seen || this.sees(c, d);
    // rough and near: 10..22 | what is near and fine: 120.., by distance, level 3 first, for it stands in for the finer | rough and near behind one: 170..180 | the far city one looks at by distance: 170 (160 m), 230 (400 m) .. | what lies behind one: 300 more
    const L = c[0], r = this.away(c), first = this.playing ?
      // first a whole picture of what is near: level 2 to some 70 m, level 3 round it (under LEAVE: the opening waits for them), then the finest from near to far, then the streets further on, the skyline, and the far city
      Math.min(BEFORE - 100, (L < 2 && r <= this.straight ? 10 + r / 5 + (sees || r < 12 ? 0 : 12) : L === 2 ? (r < 60 ? 10 + r / 6 : 60 + r) : L === 3 ? (r < 110 ? 16 + r / 25 : 100 + r) : L < 2 ? 120 + r * 5 + (1 - L) * 4 : L === 4 ? 185 + r / 8 : L === 5 ? 260 + r / 8 : 215 + r / 200) + (sees || r < 12 ? 0 : L >= 4 && !this.high && !this.visible(c) ? 900 : L < 2 && r <= this.straight ? 0 : 300)) : c[0] >= this.j.first ? Math.min(d, BEFORE - 100) + (sees ? 0 : BEFORE) : 2 * BEFORE + d * 10 + (this.j.first - c[0]) * 60 + (sees ? 0 : 1000), here = this.need(c[5], first); for (let k = c[6]; k < c[6] + c[7]; k++) { const u = this.j.kinds[this.thingsU[k * 16 + 12]][c[0]]; if (u >= 0) this.need(u, first + (L < ROUGH && this.playing ? (L < 2 ? 8 + this.heavy(u) : 1) : 40)); } return here; }
  /** How much later a thing comes for its weight: walls, kerbs and the letters of signs weigh a sixth of what stands about within fifteen metres of one (6 MB to 34 on Columbus), and until they were there a plant of
   *  four megabytes went before them. Nothing up to 300 kB waits, half a megabyte (a car) hardly, four megabytes till the street is there. */
  private heavy(u: number): number { return 30 * Math.max(0, Math.log2(this.j.units[u][2] / 3e5)); }
  /** How far round one the finest two levels come at once, without level 2 standing in for them: that one weighs more than they do (18.5 MB to 11.6 within sixty metres), for everything on it is part of it. At the
   *  wheel less far, for there one is past before it matters. */
  private get straight(): number { return 45 / Math.max(1, this.haste); }

  /** Bytes that may go onto the card in one picture while one plays. */
  get gentle(): number { return Math.max(4e5, Math.min(24e6, this.gauge.room("unpack", Math.max(GENTLE, this.spare), 5e5))); }
  /** milliseconds of the card that a frame leaves over (main.ts) */ spare = 0;
  /** bytes a second that the line brings, measured only while something is on its way over it; 0: not known yet */ rate = 0; private clockAt = 0;
  /** what is on its way over the line just now, since when, and what came in how many milliseconds of that */ private lines_ = 0; private lineAt = 0; private lineMs = 0; private lineBytes = 0; /** bytes that are here and wait for the card */ private waiting = 0;
  private clock(bytes: number) { const t = performance.now(); if (this.lines_ > 0) this.lineMs += t - this.lineAt; this.lineAt = t; this.lineBytes += bytes; }
  /** lines of the picture (main.ts): every one of its pixels is drawn, and the levels were made for 1440 */ lines = 900; private ease = 1.25; private slowly = 1.4;
  /** Once a second: how fast is the line, and how much detail fits it and the picture. On a slow one everything gets fairly good first, then finer. */
  private weigh() {
    if (this.now - this.clockAt < 1000) return; for (const [u, t] of this.refused) if (t < this.now) { this.refused.delete(u); this.changed = true; }      // they are asked for again, also while one stands still
    this.clockAt = this.now; this.clock(0); if (this.lineMs > 600 || (this.lineBytes > 1e6 && this.lineMs > 20)) { const r = (this.lineBytes * 1000) / this.lineMs; this.rate = this.rate ? this.rate * 0.7 + r * 0.3 : r; this.lineMs = this.lineBytes = 0; }
    if (this.playing && this.rate && this.slowly > 1 && (this.rate > 6e6 || this.left().all < 3e6)) { this.slowly = Math.max(1, this.slowly - 0.1); this.changed = true; }
    const e = Math.max(1, Math.min(1.3, 1440 / this.lines)) * this.slowly; if (Math.abs(e - this.ease) > 0.08) { this.ease = e; this.changed = true; }
  }
  /** Bytes that are here and wait for the card, for the reports. */ get backlog() { return this.waiting; }
  /** Is the line so slow that one has to choose? Until it is known, yes. */ get slow() { return this.rate < 12e6; }
  /** To be called before every frame. `most`: bytes that may go onto the card now. */
  update(eye: [number, number, number], most = 12e6, yaw = 0) {
    const a = [Math.sin((yaw * Math.PI) / 180), Math.cos((yaw * Math.PI) / 180)]; if (a[0] * this.ahead[0] + a[1] * this.ahead[1] < 0.85) { this.ahead = a; if (this.want.size) this.changed = true; }
    this.now = performance.now(); this.weigh(); this.forget(); { const t = (this.now - this.paceAt) / 1000; if (t > 0.25) { const v = [(eye[0] - this.wasAt[0]) / t, (eye[2] - this.wasAt[1]) / t]; this.pace = Number.isNaN(v[0]) || Math.hypot(v[0], v[1]) > 60 ? [0, 0] : [this.pace[0] * 0.5 + v[0] * 0.5, this.pace[1] * 0.5 + v[1] * 0.5]; this.paceAt = this.now; this.wasAt = [eye[0], eye[2]]; } } if (this.bias > 1 && this.now - this.tight > 8000 && this.now - this.since > 4000) { this.bias = Math.max(1, this.bias / 1.15); this.since = this.now; this.changed = true; } this.take(most); if (!this.changed && Math.hypot(eye[0] - this.at[0], eye[2] - this.at[2]) < 1.5 && !Number.isNaN(this.at[0])) { this.send(); return; }
    if (this.building || this.now - this.last < 120) { this.send(); return; } this.last = this.now; this.at = [...eye]; this.changed = false; this.want.clear(); this.holes.clear(); this.lacks = 0; const out: number[] = []; for (const r of this.roots) this.cut(r, out, this.coarse); this.welcome(); this.until(); for (const [u, l, mine] of this.pinned) this.need(u, mine === 2 ? 2 - l : mine && this.playing ? 25 - l :      /* people: some 5 MB, and they stand before one's eyes */ this.playing ? (l === 2 ? 125 : BEFORE + 1000 - l) : BEFORE + 3 + (l === 2 ? 0 : 1000 - l)); this.build(out); this.send();
  }
  /** the opening, while it is what one sees */ opening: Opening | null = null; private extra = 0;
  /** Waits until what one looks at first is there, if only coarsely, and in the tree. */
  async begin(eye: [number, number, number], yaw: number) { await this.first(eye, yaw); this.playing = true; this.changed = true; }
  private async first(eye: [number, number, number], yaw: number) {
    const o = this.opening; if (o) { this.at = [...eye]; this.ahead = [Math.sin((yaw * Math.PI) / 180), Math.cos((yaw * Math.PI) / 180)]; const us = o.units.map((_, i) => this.extra + i); for (const u of us) { this.state[u] = ASKED; this.asked++; this.flying += this.j.units[u][2]; this.way.set(u, 0); } this.fetchPack(-1, us); while (us.some((u) => this.state[u] !== HERE)) { this.now = performance.now(); this.take(60e6); await new Promise((r) => setTimeout(r, 8)); } this.build([]); while (!this.shows) await new Promise((r) => setTimeout(r, 4)); return; }
    let from = -1; for (;;) { this.update(eye, 60e6, yaw); if (this.drawn.units && !this.left().first && !this.coming) { if (from < 0) { from = this.shows + (this.building ? 1 : 0); this.changed = true; } else if (this.shows > from) return; } else from = -1; await new Promise((r) => setTimeout(r, 8)); }
  }
  private shows = 0; /** the first picture stands */ private playing = false;
  /** Waits until everything that belongs to a place is there. */
  async settle(eye: [number, number, number]) { this.changed = true; for (;;) { this.update(eye, 200e6); if (!this.changed && !this.building && !this.want.size && !this.asked && !this.got.length && !this.coming) { this.changed = true; this.last = 0; this.update(eye, 200e6); while (this.building) await new Promise((r) => setTimeout(r, 4)); if (!this.want.size && !this.asked && !this.coming) return; } await this.device.queue.onSubmittedWorkDone(); await new Promise((r) => setTimeout(r, 10)); } }
  /** Bytes still to come for a first, coarse picture round the eye, and for everything. */
  left(): { first: number; all: number; near: number; soon: number; fine: number } { let first = 0, all = 0, near = 0, soon = 0, fine = 0; for (const list of [this.want, this.way]) for (const [u, p] of list) { const b = this.j.units[u][2]; all += b; if (p < BEFORE) first += b; if (p < LEAVE) near += b; if (p < SOON) soon += b; if (p >= 120 && p < FINE) fine += b; } return { first, all, near, soon, fine }; }
  /** what one sees from where, by tile */ private sights = new Map<string, Uint8Array>(); /** everything only as for a first picture (tools/sight.mjs) */ private coarse = new URLSearchParams(location.search).has("coarse"); private get rough() { return Number(new URLSearchParams(location.search).get("coarse")) || this.j.first; }
  get block(): number[] { return this.j.block ?? [-160, -128, 160, 128]; }
  /** Can any of a cell be seen from here, with the houses in between? */
  private visible(c: Cell): boolean {
    // what one sees from each square of 32 m of the tile one stands in: 64 x 64 squares of 64 m round its middle (tools/sight.mjs)
    const i = Math.round(this.at[0] / 256), j = Math.round(this.at[2] / 256), S = this.sights.get(`${i}_${j}`); if (!S || !S.length) { if (S === undefined && this.j.tiles) { const none = new Uint8Array(0); this.sights.set(`${i}_${j}`, none); void fetchPacked(`${this.base}/tiles/${i}_${j}.sight.bin`).then((r) => r.arrayBuffer()).then((b) => { if (b.byteLength === 64 * 4096) { this.sights.set(`${i}_${j}`, new Uint8Array(b)); this.changed = true; } }).catch(() => undefined); } return true; }
    const X = i * 256, Z = j * 256, x = Math.floor((this.at[0] - X + 128) / 32), z = Math.floor((this.at[2] - Z + 128) / 32), o = (Math.min(7, Math.max(0, z)) * 8 + Math.min(7, Math.max(0, x))) * 4096, k = (v: number) => Math.max(0, Math.min(63, v)), x1 = k(Math.ceil((c[3] - X) / 64) + 31), z1 = k(Math.ceil((c[4] - Z) / 64) + 31);
    for (let b = k(Math.floor((c[2] - Z) / 64) + 32); b <= z1; b++) for (let a = k(Math.floor((c[1] - X) / 64) + 32); a <= x1; a++) if (S[o + b * 64 + a] > 20) return true; return false;
  }
  private way = new Map<number, number>(); private ahead = [0, 0];

  private send() {
    const most = this.rate ? Math.max(1.5e6, Math.min(40e6, this.rate * (this.rate < 2e7 ? 1.2 : 3))) : 5e6;      // no more on its way than comes in three seconds, or what is wanted now waits behind what was wanted then
    const way = () => this.flying - this.waiting; if (!this.want.size || way() > most || this.waiting > 40e6 || this.asked > 1500) return; const alone = this.left().first > 0, list = [...this.want].filter((w) => !alone || w[1] < BEFORE).sort((a, b) => a[1] - b[1]), packs = new Map<number, number[]>();
    for (const [u, p] of list) { if (way() > most) break; this.want.delete(u); if (this.state[u] !== NOT) continue; this.state[u] = ASKED; this.asked++; this.way.set(u, p); const q = this.j.units[u]; this.flying += q[2]; (packs.get(q[0]) ?? packs.set(q[0], []).get(q[0])!).push(u); }
    for (const [p, us] of packs) this.fetchPack(p, us);
  }
  private fetchPack(p: number, us: number[]) {
    this.loaders[(p + 1) % this.loaders.length].postMessage({ url: new URL(p < 0 ? `${this.base}/opening.bin` : `${this.base}/packs/${this.j.names?.[p] ?? p}.bin`, location.href).href, keep: p >= 0 && this.j.packs[p] < 1.05e6, size: this.j.packs[p] ?? 0, parts: us.map((unit) => { const q = this.j.units[unit]; return { unit, at: q[1], bytes: q[2], n: [q[3], q[4], q[5]] as [number, number, number] }; }) } satisfies Ask);
  }
  /** the unit that is just going onto the card: its bytes, how many of them are there, and the pieces of the work that gives it its full size (step, first, how many, what it costs, how many are left of the step) */
  /** two for each node of a unit whose tree is being worked out */ private boxes!: GPUBuffer; /** boxes round 128 triangles each, for drawing (src/raster.ts) */ clusters!: GPUBuffer; /** triangles of everything that is drawn, in the order of the list, and another number whenever that is another */ counts = new Uint32Array(0); edition = 0;
  private now_: { unit: number; data: ArrayBuffer; raw: GPUBuffer; how: GPUBuffer; group: GPUBindGroup; place: number[]; sent: number; todo: [number, number, number, number, number][]; k: number } | null = null;
  private tookAt = 0;
  /** Puts what has come onto the card, `most` bytes at once, so that no picture comes late for it: large units go in pieces, over several pictures. */
  private take(most: number) {
    if (!this.got.length && !this.now_) return; const d = this.device, S = this.scene, done: GPUBuffer[] = []; let enc: GPUCommandEncoder | null = null, bytes = most > 30e6 ? Infinity : HANDED * Math.max(1, Math.min(2.5, (this.now - this.tookAt) / 17)), begun = 0; this.tookAt = this.now;
    while (most > 0 && bytes > 0) {
      let g = this.now_;
      if (!g) {
        if (bytes < Infinity && ++begun > 16) break; const c = this.got.shift(); if (!c) break; const u = c.unit, q = this.j.units[u], n = [q[3], q[4], q[5]], place = this.fit(n); if (!place) {
          // no room: what one has left behind goes first, even before what replaces it has come; if that has been so for four seconds, everything is drawn as if it were a little further off
          // The piece itself goes and is asked for again later; the others don't wait for it.
          this.state[u] = NOT; this.asked--; this.way.delete(u); this.flying -= q[2]; this.waiting -= q[2]; this.refused.set(u, this.now + 5000); if (this.now - this.tight > 3000) this.since = this.now; else if (this.now - this.since > 4000) { this.bias = Math.min(4, this.bias * 1.15); this.since = this.now; console.warn(`no room on the card for all of the city: distances count ${this.bias.toFixed(2)} times`); }
          this.tight = this.now; this.changed = true; continue;
        }
        // corners and triangles by blocks of 256, nodes by blocks of 64, what the rays test, then the boxes of the tree from its lowest tier up; what each writes is its cost. Each piece says how much of its
        // step is left from there on, so that pieces side by side can go as one: one after the other they keep only a sliver of the card busy
        const todo: [number, number, number, number, number][] = [], head = new Uint32Array(c.data, 0, 48), piece = (step: number, from: number, all: number, some: number, bytes: number) => { for (let k = 0; k < all; k += some) { const m = Math.min(some, all - k); todo.push([step, from + k, m, (m * bytes) / 4 + (k ? 0 : STEP), all - k]); } };
        piece(0, 0, n[0], 8192, 32); piece(1, 0, n[1], 8192, 16); piece(2, 0, n[2], 2048, 32); piece(3, 0, n[1], 32768, 48); piece(5, 0, Math.ceil(n[1] / 128), 1024, 1024); for (let t = head[1] - 1; t >= 0; t--) piece(4, head[2 + t], (t + 1 < head[1] ? head[3 + t] : n[2]) - head[2 + t], 8192, 128);
        const how = d.createBuffer({ size: Math.max(1, todo.length) * 256, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true }), h = new Uint32Array(how.getMappedRange()); todo.forEach((t, k) => h.set([...n, S.at.mats, ...place, t[1], t[4]], k * 64)); how.unmap(); const raw = d.createBuffer({ size: c.data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        this.now_ = g = { unit: u, data: c.data, raw, how, place, sent: 0, todo, k: 0, group: d.createBindGroup({ layout: this.layout, entries: [how, raw, S.verts, S.tris, S.nodes, S.btris, S.words, this.boxes, this.clusters].map((buffer, binding) => ({ binding, resource: binding ? { buffer } : { buffer, size: 48 } })) }) };
      }
      const left = g.data.byteLength - g.sent; if (left) { const n = Math.min(left, Math.max(65536, Math.ceil(Math.min(bytes, most * 8) / 4) * 4)); d.queue.writeBuffer(g.raw, g.sent, g.data, g.sent, n); g.sent += n; most -= n / 8; bytes -= n; if (n < left) break; }
      if (g.k < g.todo.length) { enc ??= d.createCommandEncoder(); let sum = 0, k = g.k; for (let left = most; k < g.todo.length && left > 0; k++) { left -= g.todo[k][3]; sum += g.todo[k][3]; } const pass = enc.beginComputePass(this.gauge.watch("unpack", sum)); while (g.k < g.todo.length && most > 0) { const first = g.k, [step] = g.todo[first]; let n = 0, more = true; while (more && most > 0) { const q = g.todo[g.k]; n += q[2]; most -= q[3]; more = q[2] < q[4]; g.k++; } pass.setPipeline(this.pipes[step]); pass.setBindGroup(0, g.group, [first * 256]); pass.dispatchWorkgroups(Math.ceil(n / [8192, 8192, 2048, 256, 64, 32][step])); } pass.end(); }
      if (g.k < g.todo.length) break;
      const u = g.unit, q = this.j.units[u], p = g.place; done.push(g.raw, g.how); this.now_ = null; this.asked--; this.flying -= q[2]; this.waiting -= q[2]; this.way.delete(u); this.place.set(p, u * 3); this.state[u] = HERE; this.onCard.add(u); this.used[u] = this.now; this.changed = true; for (const m of this.j.moving) { const l = this.j.kinds[m.kind].indexOf(u); if (l >= 0) this.told(m.name, l, u); }
    }
    if (enc) this.gauge.send(enc); for (const b of done) b.destroy();
  }
  private fit(n: number[]): number[] | null {
    let old: number[] | null = null;
    for (;;) {
      const p = this.rooms.map((r, k) => r.take(whole(n[k], k))); if (p.every((v) => v >= 0)) return p; p.forEach((v, k) => { if (v >= 0) this.rooms[k].give(v, whole(n[k], k)); });
      old ??= [...this.onCard].filter((u) => !this.shown.has(u) && !this.building?.units.has(u) && this.used[u] < this.now - 400).sort((a, b) => this.used[b] - this.used[a]); const u = old.pop(); if (u === undefined) return null; this.drop(u);
    }
  }
  /** For tools/opening.mjs: where a unit lies on the line, its level, and a thing's 16 numbers. */
  about(u: number): { pack: string; q: number[]; level: number } { const q = this.j.units[u]; let level = this.j.cells.find((c) => c[5] === u)?.[0] ?? -1; if (level < 0) for (const k of this.j.kinds) { const l = k.indexOf(u); if (l >= 0) level = l; } return { pack: this.j.names![q[0]], q: q.slice(1, 6), level: Math.max(0, level) }; }
  thing(k: number): number[] { return [...this.thingsU.subarray(k * 16, k * 16 + 16)]; }
  /** Where a unit's triangles lie on the card, and how many. */
  triangles(u: number): [number, number] { return [this.place[u * 3 + 1], this.j.units[u][4]]; }
  private drop(u: number) { const q = this.j.units[u]; this.rooms.forEach((r, k) => r.give(this.place[u * 3 + k], whole(q[3 + k], k))); this.state[u] = NOT; this.onCard.delete(u); }
  private shown = new Set<number>();

  /** The opening goes when the cells are as good: all there, or one has left the spot and at least the coarse ones near by are there. */
  private leaving = false; /** cells of the distance that should be seen and of which nothing is there yet */ private lacks = 0;
  private until() {
    const o = this.opening; if (!o) return; const away = Math.hypot(this.at[0] - o.at[0], this.at[2] - o.at[2]) > 1.5 || this.ahead[0] * Math.sin((o.at[3] * Math.PI) / 180) + this.ahead[1] * Math.cos((o.at[3] * Math.PI) / 180) < 0.85, left = this.left(), way = Math.hypot(this.at[0] - o.at[0], this.at[2] - o.at[2]);
    // a few steps from where it was made for it still looks better than a street without its cars
    // Near by it goes first; what it shows from 150 m on stays until the real distance has come: on a slow line the whole skyline was gone for ten seconds.
    if (left.all || this.coming) { if (away && !left.near && (left.soon < 5e5 || way > (this.slow ? 14 : 7))) this.leaving = true; if (this.leaving && (!this.lacks || way > 90)) this.opening = null; } else if (!this.asked && !this.got.length) this.opening = null;
  }
  /** May a cell take the place of the opening's copy of it? Its walls, ground and letters do at once; what stands on it does so one by one (build). */
  private whole(i: number): boolean { const c = this.j.cells[i]; return c[0] < 2 || (c[0] === 2 && this.away(c) >= this.straight); }
  /** Does a cell lie aside of what the opening shows? */
  private aside(c: Cell): boolean { const o = this.opening!, a = [Math.sin((o.at[3] * Math.PI) / 180), Math.cos((o.at[3] * Math.PI) / 180)]; for (const x of [c[1], c[3]]) for (const z of [c[2], c[4]]) { const dx = x - o.at[0], dz = z - o.at[2]; if (dx * a[0] + dz * a[1] > 0.62 * Math.hypot(dx, dz)) return false; } return !(o.at[0] > c[1] - 8 && o.at[0] < c[3] + 8 && o.at[2] > c[2] - 8 && o.at[2] < c[4] + 8); }

  /** Lists what is drawn; a worker puts it in its places and builds the tree over it. */
  private build(cells: number[]) {
    const U = this.thingsU, T = this.things, ask = new Int32Array(this.most * PLACE), at = new Float32Array(ask.buffer), units = new Set<number>(), list: [number, number, number][] = []; let n = 0, triangles = 0, count = 0;
    const put = (k: number, u: number, i: number, x = 0, z = 0) => { const o = n * PLACE; ask[o] = k; ask[o + 1] = u; ask[o + 2] = this.place[u * 3 + 2]; ask[o + 3] = this.place[u * 3 + 1]; at[o + 4] = x; at[o + 5] = z; units.add(u); triangles += this.j.units[u][4]; list.push([i, k, u]); n++; if (k >= 0) count++; };
    // The opening holds only what one sees from where one stands at first: from further on its cars and letters are shards. So each stretch of street that is there itself takes the place of its copy, and then
    // each car and plant that has come the place of its own.
    const own = this.opening ? cells.filter((i) => !this.aside(this.j.cells[i]) && ((this.leaving && this.away(this.j.cells[i]) < 150) || this.whole(i))) : [], real = new Set(own), inside = (x: number, z: number) => own.some((i) => { const c = this.j.cells[i]; return x >= c[1] && x < c[3] && z >= c[2] && z < c[4]; });
    // What isn't there yet hides what stands on the same spot and is smaller: a parked car's wheels are kinds of their own, shared by many cars, and stood in the street without a car.
    const some: [number, number, number][] = [], gaps = new Map<number, number[]>(), size = (l: number[]) => { for (const u of l) if (u >= 0) return this.j.units[u][4]; return 0; }, spot = (x: number, z: number) => Math.floor(x / 4) * 65536 + Math.floor(z / 4);
    for (const i of cells) {
      const c = this.j.cells[i]; if (this.opening && !real.has(i) && !this.aside(c)) continue; if (n >= this.most) break; const hole = this.holes.get(i) ?? 0, x = (c[1] + c[3]) / 2, z = (c[2] + c[4]) / 2; if (c[5] >= 0) put(-1 - hole, c[5], i, x, z);
      for (let k = c[6]; k < c[6] + c[7]; k++) {
        if (hole && (hole >> ((T[k * 16 + 3] > x ? 1 : 0) | (T[k * 16 + 11] > z ? 2 : 0))) & 1) continue;
        const l = this.j.kinds[U[k * 16 + 12]]; let u = -1; if (l[c[0]] >= 0 && this.state[l[c[0]]] === HERE) u = l[c[0]];
        // its own form isn't there yet: a finer one, else a coarser one, but none made for further off than twice as far as it stands (a car of thirty triangles right beside one is a heap of shards); rather nothing for a moment
        for (let q = c[0] - 1; q >= 0 && u < 0; q--) if (l[q] >= 0 && this.state[l[q]] === HERE) u = l[q];
        if (u < 0) { const near = Math.max(33, Math.hypot(T[k * 16 + 3] - this.at[0], T[k * 16 + 11] - this.at[2]) * this.ease * 1.25); for (let q = c[0] + 1; q < l.length && u < 0 && this.j.levels[q].from <= near; q++) if (l[q] >= 0 && this.state[l[q]] === HERE) u = l[q]; }
        if (l[c[0]] === -1) continue; if (u >= 0) { some.push([k, u, i]); continue; }
        if (c[0] < 4) { const X = T[k * 16 + 3], Z = T[k * 16 + 11], s = spot(X, Z), g = gaps.get(s); if (g) g.push(X, Z, size(l)); else gaps.set(s, [X, Z, size(l)]); }
      }
    }
    if (this.opening) {
      const place = (k: number) => `${Math.round(T[k * 16 + 3] * 20)} ${Math.round(T[k * 16 + 7] * 20)} ${Math.round(T[k * 16 + 11] * 20)}`, come = new Set(own.length ? some.map(([k]) => place(k)) : []), o = this.opening.at;
      // a copy has only the sides one saw from the first spot: whoever has gone more than some twelve degrees round it sees shards, and then rather nothing till the thing itself is there
      const round = (x: number, z: number) => { const ax = o[0] - x, az = o[2] - z, bx = this.at[0] - x, bz = this.at[2] - z; return ax * bx + az * bz < 0.978 * Math.hypot(ax, az) * Math.hypot(bx, bz); };
      for (const [k, u] of this.opening.list) { const q = this.j.units[this.extra + u]; if (k < 0 ? !own.length || !inside((q[6] + q[9]) / 2, (q[8] + q[11]) / 2) : !come.has(place(k)) && !((this.leaving || round(T[k * 16 + 3], T[k * 16 + 11])) && inside(T[k * 16 + 3], T[k * 16 + 11]))) { if (n >= this.most) break; put(k < 0 ? -1 : k, this.extra + u, -1); } }
    }
    for (const [k, u, i] of some) {
      if (n >= this.most) break;
      if (gaps.size) { const X = T[k * 16 + 3], Z = T[k * 16 + 11], mine = size(this.j.kinds[U[k * 16 + 12]]); let bare = false; for (let a = -4; a <= 4 && !bare; a += 4) for (let b = -4; b <= 4 && !bare; b += 4) { const g = gaps.get(spot(X + a, Z + b)); if (g) for (let q = 0; q < g.length && !bare; q += 3) bare = g[q + 2] > mine * 1.5 && Math.hypot(g[q] - X, g[q + 1] - Z) < 2.1; } if (bare) continue; }
      this.used[u] = this.now; put(k, u, i);
    }
    if (!n) return; this.building = { units, triangles, list }; this.drawn.things = count; const b = ask.slice(0, n * PLACE); this.trees.postMessage({ list: b } satisfies Job, [b.buffer]);
  }
  private show(tree: Laid) { const b = this.building!, S = this.scene, q = this.device.queue; if (tree.nodes.length / 20 > TOP_FREE + PIECES || tree.table.length > S.moves) { console.warn("the tree over the city is too large:", tree.nodes.length / 20, tree.table.length); this.building = null; return; } q.writeBuffer(S.words, S.at.inst * 16, tree.inst); q.writeBuffer(S.words, S.at.tlas * 16, tree.table); q.writeBuffer(S.nodes, S.top * 80, tree.nodes); this.shown = b.units; this.list = b.list; this.counts = Uint32Array.from(b.list, (l) => this.j.units[l[2]][4]); this.edition++; this.drawn.units = b.units.size; this.drawn.triangles = b.triangles; this.building = null; this.shows++; }
}
