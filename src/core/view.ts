import type { Camera } from "@babylonjs/core/Cameras/camera";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { Matrix } from "@babylonjs/core/Maths/math.vector";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { MeshData } from "./sfm";
import type { Heights } from "./heights";
import { AROUND, STEPS, before } from "./around";

/*
 * What can be seen, by the camera or by the light, piece by piece.
 *
 * Meshes are large, because every mesh costs the processor, and so most of each lies outside the picture or behind the first row of houses.
 * Their index lists are therefore sorted into pieces of some 32 m (`splitPieces`, in the worker), and each pass draws the pieces it sees,
 * all of them with one call (WEBGL_multi_draw).
 */

/**
 * How high houses and hills stand in every direction, up to every distance. Something behind them that doesn't reach above them is hidden.
 * Whatever is left out here (a wall between two samples, a roof above its eaves) only means that more gets drawn than needed.
 * A worker looks around (horizon.worker.ts); until it answers the last look counts, with as much slack as the eye has moved since.
 */
export class Horizon {
  private slope = new Float32Array(AROUND * STEPS);
  /** what the worker writes the next look into; null while it does */
  private spare: Float32Array<ArrayBuffer> | null = new Float32Array(AROUND * STEPS);
  /** where the last look was from, and how far above the eye's place */
  private x = NaN;
  private y = 0;
  private z = 0;
  private lift = 0;
  /** where the worker was last asked to look from */
  private readonly asked = { x: NaN, y: 0, z: 0, roam: 0 };
  /** metres between the eye and the last look */
  private off = 0;
  /** false: there's no look yet, or the eye was inside a house then */
  private seen = false;
  /** false: nobody can say what's hidden, and `hides` answers no to everything. Such an answer mustn't be kept */
  known = false;
  /** goes up by one with every look, and whenever `known` changes */
  round = 0;
  /** goes up by one with the first look by other heights: what the old ones hid has to be asked again */
  map = 0;
  private other = false;
  /** heights of the ground and the houses, for skyField.ts; whoever takes them sets this to null */
  tops: Uint16Array<ArrayBuffer>[] | null = null;
  /** how high the highest of each tile of the map stands, in metres, row by row */
  roofs: Float32Array | null = null;
  /** milliseconds the last look around took the worker */
  cost = 0;

  /** nobody will ever look around: the map of the houses didn't come */
  get blind(): boolean { return !this.worker; }
  /** it has looked, and the eye is inside a house */
  get inside(): boolean { return this.round > 0 && !this.seen; }

  private constructor(private worker: Worker | null) { this.listen(); }
  private listen(): void {
    if (this.worker) this.worker.onmessage = (e: MessageEvent<{ x: number; y: number; z: number; lift: number; slope: Float32Array<ArrayBuffer>; known: boolean; cost: number }>) => {
      const m = e.data;
      this.spare = this.slope as Float32Array<ArrayBuffer>;
      this.slope = m.slope;
      this.x = m.x; this.y = m.y; this.z = m.z; this.lift = m.lift;
      this.seen = m.known;
      this.cost = m.cost;
      this.round++;
      if (this.other) { this.other = false; this.map++; }
    };
  }

  /** Other heights than it began with: another worker takes over as soon as it has them. */
  async again(heights: Heights): Promise<void> {
    if (!this.worker) return;
    const h = await Horizon.load(heights);
    if (!h.worker) return;                                 // the old ones will do
    this.worker.terminate();
    this.worker = h.worker;
    this.spare = new Float32Array(AROUND * STEPS);
    this.asked.x = NaN;
    this.other = true;
    this.tops = h.tops;
    this.roofs = h.roofs;
    this.listen();
  }

  static async load(heights: Heights): Promise<Horizon> {
    try {
      const worker = new Worker(new URL("./horizon.worker.ts", import.meta.url), { type: "module" }), ground = heights.data.slice();
      const got = new Promise<{ ready: boolean; why?: string; levels?: Uint16Array<ArrayBuffer>[]; roofs?: Float32Array }>((done, fail) => { worker.onmessage = (e) => done(e.data); worker.onerror = (e) => fail(new Error(e.message)); });
      worker.postMessage({ meta: heights.meta, ground, url: new URL("data/solid.webp", location.href).href }, [ground.buffer]);
      const { ready, why, levels, roofs } = await got;
      if (!ready) { worker.terminate(); throw new Error(why); }
      const h = new Horizon(worker);
      h.tops = levels ?? null;
      h.roofs = roofs ?? null;
      return h;
    } catch (e) {
      console.warn("nothing hides anything: no solid.webp or .png,", e);
      return new Horizon(null);
    }
  }

  /** Looks around again when the eye has moved. */
  update(x: number, y: number, z: number): void {
    const { asked } = this, roam = view.speed > 12 ? 1 : 0, loose = Math.min(1.2, 0.25 + Math.max(0, view.speed - 3) * 0.06);
    this.off = Math.hypot(x - this.x, z - this.z);
    // hidden from a place above is hidden from here too; what is hidden from far away may not be
    const known = this.seen && this.off < Math.max(8, view.speed * 0.15) && y < this.y + this.lift + 0.05;
    if (known !== this.known) { this.known = known; this.round++; }
    if (!this.worker || !this.spare || (Math.abs(x - asked.x) < loose && Math.abs(z - asked.z) < loose && Math.abs(y - asked.y) < 0.15 && roam === asked.roam)) return;
    asked.roam = roam; asked.x = x; asked.y = y; asked.z = z;
    const slope = this.spare;
    this.spare = null;
    // higher for whoever moves: the way may go up until the next answer
    this.worker.postMessage({ x, y, z, lift: 0.3 + Math.min(1, view.speed * 0.04), roam, slope }, [slope.buffer]);
  }

  /** How many metres higher the eye may still go before what this look hides doesn't count any more. */
  above(y: number): number { return this.y + this.lift + 0.05 - y; }

  /** Is all of this box behind houses or hills? `slack`: metres it may be off, or the eye may move before the next question. */
  hides(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, slack = 0.5): boolean {
    if (!this.known) return false;
    const dx = (x0 + x1) / 2 - this.x, dz = (z0 + z1) / 2 - this.z, d = Math.sqrt(dx * dx + dz * dz);
    const r = Math.sqrt((x1 - x0) * (x1 - x0) + (z1 - z0) * (z1 - z0)) / 2 + slack + (this.off > 0.25 ? this.off - 0.25 : 0), near = d - r;
    if (near < 14) return false;
    const up = y1 + 0.2 - this.y, t = up / (up > 0 ? near : d + r) + 0.004, s = before(near), S = this.slope;
    const mid = (Math.atan2(dx, dz) / (2 * Math.PI)) * AROUND, half = (Math.asin(Math.min(1, r / d)) / (2 * Math.PI)) * AROUND;
    for (let a = Math.floor(mid - half), e = Math.ceil(mid + half); a <= e; a++) if (S[((a + AROUND) % AROUND) * STEPS + s] <= t) return false;
    return true;
  }
}

/**
 * A view with some room around it. What it sees holds until the eye or the map has left that room, so nobody has to ask again in every frame:
 * where the browser compiles nothing, asking a few thousand pieces took a third of the time of a picture.
 */
class Room {
  /** another number whenever the view has left it and it was made anew */
  turn = 0;
  readonly P = new Float64Array(20);
  readonly L = new Float64Array(8);
  /** half the width and height of one of the sun's maps with its room; 1 without */
  u = 1;
  v = 1;
  /** metres the eye may move, and how many of them upwards: what is hidden is so only up to some height */
  far = 0;
  rise = 0;
  /** what it was made for: the picture: forward, up, eye, both scales; a map: its first two rows */
  readonly K = new Float64Array(12).fill(NaN);
  /** cosine of the angle the eye may turn, and that angle */
  cos = 1;
  wide = 0.06;
  frame = -1e9;
  round = -1;
  known = false;
  /** made in peace: every piece is asked, also those that were in sight before */
  full = false;
}
/**
 * Not everybody asks in the same frame: there are three rooms for each view, each a little smaller than the one before. In metres: how far the sun's maps may move.
 */
const SIZES = [1, 0.8, 0.64], DRIFT = [2, 4, 12, 60];
let phases = 0;
/** Which of the rooms the next one who asks uses. */
export const phase = (): number => phases++ % SIZES.length;

/** The pass that is being drawn right now, and what it can see. */
class View {
  pass: "picture" | "shadow" | "mirror" = "picture";
  /** 0..3 while one of the sun's maps is drawn, -1 otherwise */
  map = -1;
  /** goes up by one with every pass */
  turn = 0;
  horizon: Horizon | null = null;
  /** which list belongs to this pass: 0 the picture, 1..4 the sun's maps, 5 the mirror */
  slot = 0;
  /** the room whose planes count right now; null: the exact ones */
  room: Room | null = null;
  private readonly rooms = [0, 1, 2, 3, 4].map(() => SIZES.map(() => new Room()));
  /** the picture's: what was found out about each room in this pass */
  private readonly checked = new Int32Array(5 * SIZES.length);
  private frames = 0;
  private made = 0;
  private readonly eye = { x: 0, y: 0, z: 0 };
  /** forward and up, across and upwards per metre ahead: the picture's */
  private readonly now = new Float64Array(8);
  /** the planes (a, b, c, d) that bound what this pass sees; the picture: left, right, bottom, top, near; one of the sun's maps: its four sides */
  private readonly exact = new Float64Array(20);
  private P = this.exact;
  private planes = 0;
  /** what `cut` found: the planes that go through the box, in the mesh's own frame, and which corner of a box to ask for each (places in its row of the table) */
  readonly Q = new Float64Array(20);
  readonly K = new Int32Array(20);
  private readonly exactL = new Float64Array(8);
  private L = this.exactL;
  private u = 1;
  private v = 1;
  /** metres the eye may move while what is hidden stays so */
  slack = 0.5;
  private texels = 0;
  private mx = 0;
  private my = 0;
  private mz = 0;
  private ax = 0;
  private ay = 0;
  private az = 0;
  /** metres per second the eye moves; whoever races past needs no doorbells */
  speed = 0;
  /** the scene is drawn with this much of the finished picture's width and height (post.ts makes the rest from earlier frames) */
  share = 1;
  /** ?all: everything counts as seen, for comparing pictures */
  off = false;
  /** no rooms: everybody asks in every frame, for comparing times */
  strict = false;

  /** Before the picture is drawn. */
  look(camera: Camera, viewProjection: Matrix): void {
    this.begin("picture");
    this.frames++;
    const m = viewProjection.m, P = this.P, e = camera.globalPosition, N = this.now, sx = Math.sqrt(m[0] * m[0] + m[4] * m[4] + m[8] * m[8]), sy = Math.sqrt(m[1] * m[1] + m[5] * m[5] + m[9] * m[9]);
    N[0] = m[3]; N[1] = m[7]; N[2] = m[11]; N[3] = m[1] / sy; N[4] = m[5] / sy; N[5] = m[9] / sy; N[6] = sx; N[7] = sy;
    this.eye.x = e.x; this.eye.y = e.y; this.eye.z = e.z;
    // column 3 plus or minus column 0 and 1; the near plane is the eye's own
    for (let i = 0; i < 4; i++) {
      const x = m[i * 4], y = m[i * 4 + 1], w = m[i * 4 + 3];
      P[i] = w + x; P[4 + i] = w - x; P[8 + i] = w + y; P[12 + i] = w - y; P[16 + i] = w;
    }
    this.planes = 20;
    this.horizon?.update(e.x, e.y, e.z);
  }

  private begin(pass: View["pass"], map = -1): void {
    this.pass = pass;
    this.map = map;
    this.slot = pass === "picture" ? 0 : pass === "mirror" ? 5 : 1 + map;
    this.turn++;
    this.leave();
  }

  /** The picture is drawn after the sun's maps and the mirror; what it sees was chosen before them. */
  picture(): void {
    this.pass = "picture";
    this.map = -1;
    this.slot = 0;
  }

  /**
   * From now on, until `leave`, the pass sees what one of its rooms sees. Returns that room's number: whoever has chosen with the same number before
   * needn't choose again. 0: this pass has no rooms, and what was chosen before doesn't count.
   */
  enter(phase: number): number {
    if (this.room) return this.room.turn;
    if (this.slot > 4 || this.off || this.strict) return 0;
    const r = this.rooms[this.slot][phase], i = this.slot * SIZES.length + phase;
    if (this.checked[i] !== this.turn) {
      this.checked[i] = this.turn;
      if (this.slot ? this.leftMap(r, phase) : this.left(r, phase)) r.turn = ++this.made;
    }
    this.room = r;
    this.P = r.P; this.L = r.L; this.u = r.u; this.v = r.v;
    this.slack = 0.5 + r.far;
    return r.turn;
  }

  leave(): void {
    this.room = null;
    this.P = this.exact; this.L = this.exactL; this.u = this.v = 1;
    this.slack = 0.5;
  }

  /** Has the eye left this room? Then it is made anew around where the eye is now. */
  private left(r: Room, phase: number): boolean {
    const { K, P } = r, { now: N, eye: e, horizon: H, exact: E } = this, known = !!H?.known;
    const same = N[0] * K[0] + N[1] * K[1] + N[2] * K[2], level = N[3] * K[3] + N[4] * K[4] + N[5] * K[5], dx = e.x - K[6], dy = e.y - K[7], dz = e.z - K[8];
    const age = this.frames - r.frame, far = Math.min(2.5, Math.max(0.75, this.speed * 0.1)) * SIZES[phase];
    // what a new look around hides may wait a little, and so may a smaller room for whoever has stopped
    if (same > r.cos && level > r.cos && dx * dx + dy * dy + dz * dz < r.far * r.far && dy <= r.rise && Math.abs(N[6] - K[9]) < 0.01 * N[6] && Math.abs(N[7] - K[10]) < 0.01 * N[7] && known === r.known
      && (age < 24 || (r.full && (!H || H.round === r.round) && r.far < far * 1.5 && r.wide < 0.08))) return false;
    // whoever turns quickly gets more room, so that not every frame asks again
    const wide = (r.wide = same > 0.5 && !(same > r.cos && level > r.cos) && age < 5 ? Math.min(0.2, r.wide * 1.6) : Math.max(0.06, r.wide * 0.8)) * SIZES[phase];
    const x = Math.tan(Math.min(1.45, Math.atan(1 / N[6]) + 1.25 * wide)) * N[6], y = Math.tan(Math.min(1.45, Math.atan(1 / N[7]) + 1.25 * wide)) * N[7];
    const lx = Math.sqrt(x * x + N[6] * N[6]) * far, ly = Math.sqrt(y * y + N[7] * N[7]) * far;
    for (let i = 0; i < 4; i++) {
      const w = E[16 + i], a = E[i] - w, b = E[8 + i] - w;
      P[i] = w * x + a; P[4 + i] = w * x - a; P[8 + i] = w * y + b; P[12 + i] = w * y - b; P[16 + i] = w;
    }
    P[3] += lx; P[7] += lx; P[11] += ly; P[15] += ly; P[19] += far;
    for (let i = 0; i < 6; i++) K[i] = N[i];
    K[6] = e.x; K[7] = e.y; K[8] = e.z; K[9] = N[6]; K[10] = N[7];
    r.cos = Math.cos(wide); r.far = far; r.rise = known ? H!.above(e.y) : Infinity; r.frame = this.frames; r.round = H?.round ?? -1; r.known = known; r.full = age >= 24;
    return true;
  }

  /** Has one of the sun's maps left this room? */
  private leftMap(r: Room, phase: number): boolean {
    const { K, L, P } = r, E = this.exactL, { x, y, z } = this.eye, room = DRIFT[this.map] * SIZES[phase];
    let off = 0;
    for (let o = 0; o < 8; o += 4) {
      const a = E[o] - K[o], b = E[o + 1] - K[o + 1], c = E[o + 2] - K[o + 2], size = Math.sqrt(E[o] * E[o] + E[o + 1] * E[o + 1] + E[o + 2] * E[o + 2]);
      // in metres: how far the map has moved over the eye, and what its turning makes of 300 m
      off = Math.max(off, (Math.abs(a * x + b * y + c * z + E[o + 3] - K[o + 3]) + (Math.abs(a) + Math.abs(b) + Math.abs(c)) * 300) / size);
    }
    if (off < room) return false;                                          // not a number at first: then neither
    for (let i = 0; i < 8; i++) K[i] = L[i] = E[i];
    r.u = 1 + room * Math.sqrt(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]); r.v = 1 + room * Math.sqrt(L[4] * L[4] + L[5] * L[5] + L[6] * L[6]);
    this.sides(P, L, r.u, r.v);
    return true;
  }

  private sides(P: Float64Array, L: Float64Array, u: number, v: number): void {
    for (let i = 0; i < 4; i++) { P[i] = L[i]; P[4 + i] = -L[i]; P[8 + i] = L[4 + i]; P[12 + i] = -L[4 + i]; }
    P[3] += u; P[7] += u; P[11] += v; P[15] += v;
  }

  /** Before one of the sun's maps is drawn: `m` maps the world into it, `size` pixels wide, `map` is its number. */
  shine(m: ArrayLike<number>, size: number, map: number): void {
    this.begin("shadow", map);
    const L = this.L;
    L[0] = m[0]; L[1] = m[4]; L[2] = m[8]; L[3] = m[12]; L[4] = m[1]; L[5] = m[5]; L[6] = m[9]; L[7] = m[13];
    this.sides(this.P, L, 1, 1);
    this.planes = 16;
    this.texels = size;
  }

  /** Before a side of the mirror for the cars is drawn, the one that looks along (ax, ay, az). */
  reflect(x: number, y: number, z: number, ax: number, ay: number, az: number): void {
    this.begin("mirror");
    this.mx = x; this.my = y; this.mz = z;
    this.ax = ax; this.ay = ay; this.az = az;
  }

  /** Does a ball show in this side of the mirror, larger than the share `small` of its distance? */
  faces(cx: number, cy: number, cz: number, r: number, small: number): boolean {
    const x = cx - this.mx, y = cy - this.my, z = cz - this.mz, d = Math.sqrt(x * x + y * y + z * z);
    if (r < d * small) return false;
    const along = x * this.ax + y * this.ay + z * this.az;
    if (d > r && along < -r) return false;
    const u = Math.sqrt(Math.max(0, d * d - along * along)); // off the axis; the corners of the side stand at sqrt(2)
    return u <= Math.max(0, along) * 1.4143 + r * 1.7321;
  }

  /**
   * Compares the box of a whole mesh that stands at (x, y, z) with this pass's planes. -1: it lies outside; otherwise four times the number of planes
   * that go through it. Only those are asked for its pieces.
   */
  cut(B: Float32Array, x: number, y: number, z: number): number {
    const { P, Q, K, planes } = this;
    let n = 0;
    for (let i = 0; i < planes; i += 4) {
      const a = P[i], b = P[i + 1], c = P[i + 2], d = P[i + 3] + a * x + b * y + c * z, kx = a > 0 ? 3 : 0, ky = b > 0 ? 4 : 1, kz = c > 0 ? 5 : 2;
      if (a * B[kx] + b * B[ky] + c * B[kz] + d < 0) return -1;
      if (a * B[3 - kx] + b * B[5 - ky] + c * B[7 - kz] + d >= 0) continue;                 // all of it on the right side
      Q[n] = a; Q[n + 1] = b; Q[n + 2] = c; Q[n + 3] = d;
      K[n] = 2 + kx; K[n + 1] = 2 + ky; K[n + 2] = 2 + kz;
      n += 4;
    }
    return n;
  }

  /** Can this pass see anything of this box? */
  sees(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): boolean {
    if (this.off) return true;
    if (this.pass === "picture") {
      const P = this.P;
      for (let i = 0; i < 20; i += 4) if (P[i] * (P[i] > 0 ? x1 : x0) + P[i + 1] * (P[i + 1] > 0 ? y1 : y0) + P[i + 2] * (P[i + 2] > 0 ? z1 : z0) + P[i + 3] < 0) return false;
      return !this.horizon?.hides(x0, y0, z0, x1, y1, z1, this.slack);
    }
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, cz = (z0 + z1) / 2, ex = x1 - cx, ey = y1 - cy, ez = z1 - cz;
    if (this.pass === "shadow") {
      const L = this.L;
      const rx = Math.abs(L[0]) * ex + Math.abs(L[1]) * ey + Math.abs(L[2]) * ez, ry = Math.abs(L[4]) * ex + Math.abs(L[5]) * ey + Math.abs(L[6]) * ez;
      if (Math.max(rx, ry) * this.texels < 3) return false;
      return Math.abs(L[0] * cx + L[1] * cy + L[2] * cz + L[3]) - rx <= this.u && Math.abs(L[4] * cx + L[5] * cy + L[6] * cz + L[7]) - ry <= this.v;
    }
    // a mirror this small shows nothing of what is far and small
    const d = Math.hypot(cx - this.mx, cy - this.my, cz - this.mz), r = Math.hypot(ex, ey, ez);
    return r > d * 0.05;
  }
}
export const view = new View();

/** Runs of index lists drawn since the page began: each of them is a call of its own for the card's driver, however few calls we make. */
export const runs = { n: 0 };
interface MultiDraw { multiDrawElementsWEBGL(mode: number, counts: Int32Array, co: number, type: number, offsets: Int32Array, oo: number, n: number): void }
let multi: MultiDraw | null | undefined;

/** Draws `n` runs of a mesh's index list with one call. `starts` counts indices, not bytes. */
export function drawPieces(engine: AbstractEngine, starts: Int32Array, counts: Int32Array, n: number): void {
  if (!n) return;
  const e = engine as unknown as { _gl: WebGL2RenderingContext; applyStates(): void; _uintIndicesCurrentlySet: boolean; _reportDrawCall(): void }, gl = e._gl;
  if (multi === undefined) multi = gl.getExtension("WEBGL_multi_draw") as MultiDraw | null;
  e.applyStates();
  e._reportDrawCall();
  runs.n += n;
  const wide = e._uintIndicesCurrentlySet, type = wide ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, bytes = wide ? 4 : 2;
  if (n === 1) gl.drawElements(gl.TRIANGLES, counts[0], type, starts[0] * bytes);
  else if (multi) {
    if (offsets.length < n) offsets = new Int32Array(n * 2);
    for (let i = 0; i < n; i++) offsets[i] = starts[i] * bytes;
    multi.multiDrawElementsWEBGL(gl.TRIANGLES, counts, 0, type, offsets, 0, n);
  } else for (let i = 0; i < n; i++) gl.drawElements(gl.TRIANGLES, counts[i], type, starts[i] * bytes);
}
let offsets = new Int32Array(256);

/** Something that decides itself what of it is drawn. */
export interface Choosy {
  /** Chooses what the current pass sees; false: nothing of it. */
  pick(): boolean;
  draw(engine: AbstractEngine): void;
  /** triangles in the last picture */
  readonly drawn: number;
}

interface Choice { start: Int32Array; count: Int32Array; n: number; triangles: number; room: number; news: number }
/** Whoever decides what of a mesh may show counts his changes here: then what was chosen before doesn't hold any more. */
export interface News { n: number }

/** The pieces of one mesh, with a choice for the picture, each of the sun's maps and the mirror. */
export class Pieces implements Choosy {
  readonly n: number;
  private readonly row: number;
  private readonly choice: (Choice | null)[] = [null, null, null, null, null, null];
  private readonly phase = phase();
  /** around all pieces */
  private readonly box = new Float32Array([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]);
  /** what the horizon said about each piece: 0 never asked, 1 in sight, 2 hidden */
  private readonly hidden: Uint8Array;

  /**
   * `table`: first index, count, and the box in the mesh's own frame, eight numbers each (`splitPieces`). `x`, `y`, `z`: where the mesh stands.
   * With `shows` each piece has a ninth number, its tag, and only those are drawn for whose tag it says yes; `news` counts whenever its answers change.
   */
  constructor(private readonly table: Float32Array, private readonly x: number, private readonly y: number, private readonly z: number, private readonly shows: ((tag: number) => boolean) | null = null, private readonly news: News | null = null) {
    const row = (this.row = shows ? 9 : 8);
    this.n = table.length / row;
    this.hidden = new Uint8Array(this.n);
    const B = this.box;
    for (let o = 0; o < table.length; o += row) for (let k = 0; k < 3; k++) { B[k] = Math.min(B[k], table[o + 2 + k]); B[3 + k] = Math.max(B[3 + k], table[o + 5 + k]); }
  }

  pick(): boolean {
    const c = (this.choice[view.slot] ??= { start: new Int32Array(this.n), count: new Int32Array(this.n), n: 0, triangles: 0, room: 0, news: -1 }), news = this.news, own = !view.room, room = !this.shows || news ? view.enter(this.phase) : 0;
    if (!room || c.room !== room || (news && c.news !== news.n)) {
      c.room = room;
      if (news) c.news = news.n;
      this.choose(c, room);
    }
    if (own) view.leave();
    return c.n > 0;
  }

  private choose(c: Choice, turn: number): void {
    const T = this.table, { x, y, z, n, row, shows, hidden } = this, all = view.off, mirror = view.pass === "mirror";
    c.n = 0;
    c.triangles = 0;
    const m = all || mirror ? 0 : view.cut(this.box, x, y, z);
    if (m < 0) return;
    const { Q, K } = view, every = !!view.room?.full, horizon = view.pass === "picture" && !all && view.horizon?.known ? view.horizon : null, slack = view.slack, starts = c.start, counts = c.count;
    let end = -1, runs = 0, sum = 0;
    pieces: for (let i = 0, o = 0; i < n; i++, o += row) {
      for (let k = 0; k < m; k += 4) if (Q[k] * T[o + K[k]] + Q[k + 1] * T[o + K[k + 1]] + Q[k + 2] * T[o + K[k + 2]] + Q[k + 3] < 0) continue pieces;
      if (shows && !shows(T[o + 8])) continue;
      if (horizon) {
        // what was in sight may stay so for two more times: that only draws too much
        if (every || hidden[i] !== 1 || (i + turn) % 3 === 0) hidden[i] = horizon.hides(T[o + 2] + x, T[o + 3] + y, T[o + 4] + z, T[o + 5] + x, T[o + 6] + y, T[o + 7] + z, slack) ? 2 : 1;
        if (hidden[i] === 2) continue;
      } else if (mirror && !view.sees(T[o + 2] + x, T[o + 3] + y, T[o + 4] + z, T[o + 5] + x, T[o + 6] + y, T[o + 7] + z)) continue;
      const first = T[o], len = T[o + 1];
      if (first === end) counts[runs - 1] += len;
      else { starts[runs] = first; counts[runs++] = len; }
      end = first + len;
      sum += len;
    }
    c.n = runs;
    c.triangles = sum / 3;
  }

  get drawn(): number { return this.choice[0]?.triangles ?? 0; }

  draw(engine: AbstractEngine): void {
    const c = this.choice[view.slot];
    if (c) drawPieces(engine, c.start, c.count, c.n);
  }
}

/** The meshes that are drawn in pieces. Nobody asks for their own bounds, only `pick`. */
export const pieces = new WeakMap<object, Choosy>();

/** From now on this mesh is drawn in pieces. It mustn't move any more. */
export function inPieces(mesh: Mesh, table: Float32Array | undefined): void {
  if (!table?.length) return;
  byChoice(mesh, new Pieces(table, mesh.position.x, mesh.position.y, mesh.position.z));
}

/** `p` draws this mesh from now on. */
export function byChoice(mesh: Mesh, p: Choosy): void {
  const had = pieces.has(mesh);
  pieces.set(mesh, p);
  if (had) return;
  const m = mesh as unknown as { _draw(sub: unknown, fill: number, n?: number): unknown }, whole = m._draw.bind(mesh), engine = mesh.getEngine();
  m._draw = (sub, fill, n) => {
    if (fill !== 0 || n) return whole(sub, fill, n);
    pieces.get(mesh)!.draw(engine);
    return mesh;
  };
}

/**
 * Sorts the triangles of a mesh into squares of `cell` metres, and lists the squares: first index, count, box.
 * In rows that run back and forth, so that neighbours often follow each other in the list and can be drawn as one run.
 */
export function splitPieces(d: MeshData, cell: number): MeshData {
  const P = d.attributes.position.data as Float32Array, I = d.index, n = I.length / 3;
  if (n < 200) return d;
  let lx = Infinity, lz = Infinity, hx = -Infinity, hz = -Infinity;
  for (let i = 0; i < P.length; i += 3) { lx = Math.min(lx, P[i]); hx = Math.max(hx, P[i]); lz = Math.min(lz, P[i + 2]); hz = Math.max(hz, P[i + 2]); }
  const w = Math.max(1, Math.ceil((hx - lx) / cell)), h = Math.max(1, Math.ceil((hz - lz) / cell));
  if (w * h < 2) return d;
  const at = new Uint32Array(n), size = new Uint32Array(w * h + 1);
  for (let t = 0; t < n; t++) {
    const a = I[t * 3] * 3, b = I[t * 3 + 1] * 3, c = I[t * 3 + 2] * 3;
    const i = Math.min(w - 1, Math.floor(((P[a] + P[b] + P[c]) / 3 - lx) / cell)), j = Math.min(h - 1, Math.floor(((P[a + 2] + P[b + 2] + P[c + 2]) / 3 - lz) / cell));
    at[t] = j * w + (j & 1 ? w - 1 - i : i);
    size[at[t] + 1]++;
  }
  for (let i = 0; i < w * h; i++) size[i + 1] += size[i];
  const next = size.slice(), index = new Uint32Array(I.length), box = new Float32Array(w * h * 6);
  for (let i = 0; i < w * h; i++) box.set([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity], i * 6);
  for (let t = 0; t < n; t++) {
    const c = at[t], o = next[c]++ * 3, q = c * 6;
    for (let k = 0; k < 3; k++) {
      const v = I[t * 3 + k], x = P[v * 3], y = P[v * 3 + 1], z = P[v * 3 + 2];
      index[o + k] = v;
      if (x < box[q]) box[q] = x; if (y < box[q + 1]) box[q + 1] = y; if (z < box[q + 2]) box[q + 2] = z;
      if (x > box[q + 3]) box[q + 3] = x; if (y > box[q + 4]) box[q + 4] = y; if (z > box[q + 5]) box[q + 5] = z;
    }
  }
  const rows: number[] = [];
  for (let c = 0; c < w * h; c++) if (size[c + 1] > size[c]) rows.push(size[c] * 3, (size[c + 1] - size[c]) * 3, ...box.subarray(c * 6, c * 6 + 6));
  return { ...d, index, pieces: new Float32Array(rows) };
}
