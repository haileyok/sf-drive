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
  private readonly asked = { x: NaN, y: 0, z: 0 };
  /** metres between the eye and the last look */
  private off = 0;
  /** false: there's no look yet, or the eye was inside a house then */
  private seen = false;
  /** false: nobody can say what's hidden, and `hides` answers no to everything. Such an answer mustn't be kept */
  known = false;
  /** goes up by one with every look, and whenever `known` changes */
  round = 0;
  /** heights of the ground and the houses, for skyField.ts; whoever takes them sets this to null */
  tops: Uint16Array<ArrayBuffer>[] | null = null;
  /** milliseconds the last look around took the worker */
  cost = 0;

  private constructor(private readonly worker: Worker | null) {
    if (worker) worker.onmessage = (e: MessageEvent<{ x: number; y: number; z: number; lift: number; slope: Float32Array<ArrayBuffer>; known: boolean; cost: number }>) => {
      const m = e.data;
      this.spare = this.slope as Float32Array<ArrayBuffer>;
      this.slope = m.slope;
      this.x = m.x; this.y = m.y; this.z = m.z; this.lift = m.lift;
      this.seen = m.known;
      this.cost = m.cost;
      this.round++;
    };
  }

  static async load(heights: Heights): Promise<Horizon> {
    try {
      const worker = new Worker(new URL("./horizon.worker.ts", import.meta.url), { type: "module" }), ground = heights.data.slice();
      const got = new Promise<{ ready: boolean; why?: string; levels?: Uint16Array<ArrayBuffer>[] }>((done, fail) => { worker.onmessage = (e: MessageEvent<{ ready: boolean; why?: string; levels?: Uint16Array<ArrayBuffer>[] }>) => done(e.data); worker.onerror = (e) => fail(new Error(e.message)); });
      worker.postMessage({ meta: heights.meta, ground, url: new URL("data/solid.png", location.href).href }, [ground.buffer]);
      const { ready, why, levels } = await got;
      if (!ready) { worker.terminate(); throw new Error(why); }
      const h = new Horizon(worker);
      h.tops = levels ?? null;
      return h;
    } catch (e) {
      console.warn("nothing hides anything: no solid.png,", e);
      return new Horizon(null);
    }
  }

  /** Looks around again when the eye has moved. */
  update(x: number, y: number, z: number): void {
    const { asked } = this, loose = Math.min(1.2, 0.25 + Math.max(0, view.speed - 3) * 0.06);
    this.off = Math.hypot(x - this.x, z - this.z);
    // hidden from a place above is hidden from here too; what is hidden from far away may not be
    const known = this.seen && this.off < Math.max(8, view.speed * 0.15) && y < this.y + this.lift + 0.05;
    if (known !== this.known) { this.known = known; this.round++; }
    if (!this.worker || !this.spare || (Math.abs(x - asked.x) < loose && Math.abs(z - asked.z) < loose && Math.abs(y - asked.y) < 0.15)) return;
    asked.x = x; asked.y = y; asked.z = z;
    const slope = this.spare;
    this.spare = null;
    // higher for whoever moves: the way may go up until the next answer
    this.worker.postMessage({ x, y, z, lift: 0.3 + Math.min(1, view.speed * 0.04), slope }, [slope.buffer]);
  }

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

/** The pass that is being drawn right now, and what it can see. */
class View {
  pass: "picture" | "shadow" | "mirror" = "picture";
  /** 0..3 while one of the sun's maps is drawn, -1 otherwise */
  map = -1;
  /** goes up by one with every pass */
  turn = 0;
  horizon: Horizon | null = null;
  /** the planes (a, b, c, d) that bound what this pass sees; the picture: left, right, bottom, top, near; one of the sun's maps: its four sides */
  private readonly P = new Float64Array(20);
  private planes = 0;
  /** what `cut` found: the planes that go through the box, in the mesh's own frame, and which corner of a box to ask for each (places in its row of the table) */
  readonly Q = new Float64Array(20);
  readonly K = new Int32Array(20);
  private readonly L = new Float64Array(8);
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

  /** Before the picture is drawn. */
  look(camera: Camera, viewProjection: Matrix): void {
    this.begin("picture");
    const m = viewProjection.m, P = this.P, e = camera.globalPosition;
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
    this.turn++;
  }

  /** Before one of the sun's maps is drawn: `m` maps the world into it, `size` pixels wide, `map` is its number. */
  shine(m: ArrayLike<number>, size: number, map: number): void {
    this.begin("shadow", map);
    const L = this.L;
    L[0] = m[0]; L[1] = m[4]; L[2] = m[8]; L[3] = m[12]; L[4] = m[1]; L[5] = m[5]; L[6] = m[9]; L[7] = m[13];
    const P = this.P;
    for (let i = 0; i < 4; i++) { const w = i === 3 ? 1 : 0; P[i] = w + L[i]; P[4 + i] = w - L[i]; P[8 + i] = w + L[4 + i]; P[12 + i] = w - L[4 + i]; }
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
      return !this.horizon?.hides(x0, y0, z0, x1, y1, z1);
    }
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, cz = (z0 + z1) / 2, ex = x1 - cx, ey = y1 - cy, ez = z1 - cz;
    if (this.pass === "shadow") {
      const L = this.L;
      const rx = Math.abs(L[0]) * ex + Math.abs(L[1]) * ey + Math.abs(L[2]) * ez, ry = Math.abs(L[4]) * ex + Math.abs(L[5]) * ey + Math.abs(L[6]) * ez;
      if (Math.max(rx, ry) * this.texels < 3) return false;
      return Math.abs(L[0] * cx + L[1] * cy + L[2] * cz + L[3]) - rx <= 1 && Math.abs(L[4] * cx + L[5] * cy + L[6] * cz + L[7]) - ry <= 1;
    }
    // a mirror this small shows nothing of what is far and small
    const d = Math.hypot(cx - this.mx, cy - this.my, cz - this.mz), r = Math.hypot(ex, ey, ez);
    return r > d * 0.05;
  }
}
export const view = new View();

interface MultiDraw { multiDrawElementsWEBGL(mode: number, counts: Int32Array, co: number, type: number, offsets: Int32Array, oo: number, n: number): void }
let multi: MultiDraw | null | undefined;

/** Draws `n` runs of a mesh's index list with one call. `starts` counts indices, not bytes. */
export function drawPieces(engine: AbstractEngine, starts: Int32Array, counts: Int32Array, n: number): void {
  if (!n) return;
  const e = engine as unknown as { _gl: WebGL2RenderingContext; applyStates(): void; _uintIndicesCurrentlySet: boolean; _reportDrawCall(): void }, gl = e._gl;
  if (multi === undefined) multi = gl.getExtension("WEBGL_multi_draw") as MultiDraw | null;
  e.applyStates();
  e._reportDrawCall();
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

/** The pieces of one mesh, with a choice for the picture and one for whatever else is being drawn. */
export class Pieces implements Choosy {
  readonly n: number;
  private readonly row: number;
  private readonly choice = [0, 1].map(() => ({ start: new Int32Array(0), count: new Int32Array(0), n: 0, triangles: 0 }));
  /** around all pieces */
  private readonly box = new Float32Array([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]);
  /** which of the horizon's rounds each piece was last asked about, and whether it was hidden then */
  private readonly round: Uint32Array;
  private readonly hidden: Uint8Array;

  /**
   * `table`: first index, count, and the box in the mesh's own frame, eight numbers each (`splitPieces`). `x`, `y`, `z`: where the mesh stands.
   * With `shows` each piece has a ninth number, its tag, and only those are drawn for whose tag it says yes.
   */
  constructor(private readonly table: Float32Array, private readonly x: number, private readonly y: number, private readonly z: number, private readonly shows: ((tag: number) => boolean) | null = null) {
    const row = (this.row = shows ? 9 : 8);
    this.n = table.length / row;
    this.round = new Uint32Array(this.n);
    this.hidden = new Uint8Array(this.n);
    for (const c of this.choice) { c.start = new Int32Array(this.n); c.count = new Int32Array(this.n); }
    const B = this.box;
    for (let o = 0; o < table.length; o += row) for (let k = 0; k < 3; k++) { B[k] = Math.min(B[k], table[o + 2 + k]); B[3 + k] = Math.max(B[3 + k], table[o + 5 + k]); }
  }

  pick(): boolean {
    const picture = view.pass === "picture", c = this.choice[picture ? 0 : 1], T = this.table, { x, y, z, n, row, shows, round, hidden } = this, all = view.off, mirror = view.pass === "mirror";
    c.n = 0;
    c.triangles = 0;
    const m = all || mirror ? 0 : view.cut(this.box, x, y, z);
    if (m < 0) return false;
    const { Q, K } = view, horizon = picture && !all && view.horizon?.known ? view.horizon : null, now = horizon ? horizon.round + 1 : 0, starts = c.start, counts = c.count;
    let end = -1, runs = 0, sum = 0;
    pieces: for (let i = 0, o = 0; i < n; i++, o += row) {
      for (let k = 0; k < m; k += 4) if (Q[k] * T[o + K[k]] + Q[k + 1] * T[o + K[k + 1]] + Q[k + 2] * T[o + K[k + 2]] + Q[k + 3] < 0) continue pieces;
      if (shows && !shows(T[o + 8])) continue;
      if (horizon) {
        // what was in sight may stay so for two more looks around: that only draws too much
        if (round[i] !== now && (hidden[i] || !round[i] || now - round[i] > 2)) {
          round[i] = now;
          hidden[i] = horizon.hides(T[o + 2] + x, T[o + 3] + y, T[o + 4] + z, T[o + 5] + x, T[o + 6] + y, T[o + 7] + z) ? 1 : 0;
        }
        if (hidden[i]) continue;
      } else if (mirror && !view.sees(T[o + 2] + x, T[o + 3] + y, T[o + 4] + z, T[o + 5] + x, T[o + 6] + y, T[o + 7] + z)) continue;
      const first = T[o], len = T[o + 1];
      if (first === end) counts[runs - 1] += len;
      else { starts[runs] = first; counts[runs++] = len; }
      end = first + len;
      sum += len;
    }
    c.n = runs;
    c.triangles = sum / 3;
    return runs > 0;
  }

  get drawn(): number { return this.choice[0].triangles; }

  draw(engine: AbstractEngine): void {
    const c = this.choice[view.pass === "picture" ? 0 : 1];
    drawPieces(engine, c.start, c.count, c.n);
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
