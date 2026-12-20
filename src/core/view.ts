import type { Camera } from "@babylonjs/core/Cameras/camera";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine";
import type { Matrix } from "@babylonjs/core/Maths/math.vector";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import type { MeshData } from "./sfm";
import type { Heights } from "./heights";

/*
 * What can be seen, by the camera or by the light, piece by piece.
 *
 * Meshes are large, because every mesh costs the processor, and so most of each lies outside the picture or behind the first row of houses.
 * Their index lists are therefore sorted into pieces of some 32 m (`splitPieces`, in the worker), and each pass draws the pieces it sees,
 * all of them with one call (WEBGL_multi_draw).
 */

/** Directions around the eye, and samples along each: every 2 m at first, then farther and farther apart. */
const AROUND = 768, FINE = 50, GROW = Math.log(1.025), FAR = 5200, STEPS = FINE + Math.ceil(Math.log(FAR / 102) / GROW);
const DIST = Float32Array.from({ length: STEPS }, (_, s) => (s < FINE ? 4 + 2 * s : 102 * Math.exp((s - FINE + 1) * GROW)));
/** The last sample that is nearer than `d`. */
const before = (d: number): number => (d < 102 ? Math.floor((d - 4) / 2) : Math.min(STEPS - 1, FINE - 1 + Math.floor(Math.log(d / 102) / GROW)));

/**
 * How high houses and hills stand in every direction, up to every distance. Something behind them that doesn't reach above them is hidden.
 * Whatever is left out here (a wall between two samples, a roof above its eaves) only means that more gets drawn than needed.
 */
export class Horizon {
  private readonly slope = new Float32Array(AROUND * STEPS);
  private x = NaN;
  private y = 0;
  private z = 0;
  /** false: the eye is inside a house, or there's no raster */
  private known = false;
  /** milliseconds the last look around took */
  cost = 0;

  private constructor(private readonly heights: Heights, private readonly top: Uint16Array | null) {}

  static async load(heights: Heights): Promise<Horizon> {
    const { nx, nz, scale } = heights.meta;
    try {
      const r = await fetch("data/solid.png");
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none" });
      if (bmp.width !== nx || bmp.height !== nz) throw new Error(`${bmp.width} x ${bmp.height}`);
      const c = new OffscreenCanvas(nx, nz).getContext("2d", { willReadFrequently: true })!;
      c.drawImage(bmp, 0, 0);
      const px = c.getImageData(0, 0, nx, nz).data, top = new Uint16Array(nx * nz), low = Math.round(0.4 / scale), per = 0.5 / scale;
      for (let i = 0; i < top.length; i++) top[i] = Math.min(65535, Math.max(0, heights.data[i] - low + px[i * 4] * per));
      return new Horizon(heights, top);
    } catch (e) {
      console.warn("nothing hides anything: no solid.png,", e);
      return new Horizon(heights, null);
    }
  }

  /** Looks around again when the eye has moved. */
  update(x: number, y: number, z: number): void {
    if (!this.top || (Math.abs(x - this.x) < 0.25 && Math.abs(z - this.z) < 0.25 && Math.abs(y - this.y) < 0.15)) return;
    const t0 = performance.now(), { nx, nz, x0, z0, step, base, scale } = this.heights.meta, T = this.top, S = this.slope;
    this.x = x; this.y = y; this.z = z;
    const at = (px: number, pz: number): number => {
      const i = Math.round((px - x0) / step), k = Math.round((pz - z0) / step);
      return i < 0 || k < 0 || i >= nx || k >= nz ? -1e4 : base + scale * T[k * nx + i];
    };
    this.known = at(x, z) < y;
    if (!this.known) return;
    // half a metre up: what's hidden from there is hidden from here, also after the next few steps
    const eye = (y + 0.3 - base) / scale, k = scale, fx = (x - x0) / step + 0.5, fz = (z - z0) / step + 0.5;
    for (let a = 0, o = 0; a < AROUND; a++) {
      const w = (a / AROUND) * 2 * Math.PI, dx = Math.sin(w) / step, dz = Math.cos(w) / step;
      let m = -1e3;
      for (let s = 0; s < STEPS; s++, o++) {
        const d = DIST[s], i = (fx + dx * d) | 0, j = (fz + dz * d) | 0;
        if (i >= 0 && j >= 0 && i < nx && j < nz && fx + dx * d > 0 && fz + dz * d > 0) {
          const v = ((T[j * nx + i] - eye) * k) / d;
          if (v > m) m = v;
        }
        S[o] = m;
      }
    }
    this.cost = performance.now() - t0;
  }

  /** Is all of this box behind houses or hills? `slack`: metres it may be off, or the eye may move before the next question. */
  hides(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, slack = 0.5): boolean {
    if (!this.known) return false;
    const dx = (x0 + x1) / 2 - this.x, dz = (z0 + z1) / 2 - this.z, d = Math.sqrt(dx * dx + dz * dz);
    const r = Math.sqrt((x1 - x0) * (x1 - x0) + (z1 - z0) * (z1 - z0)) / 2 + slack, near = d - r;
    if (near < 14) return false;
    const up = y1 + 0.2 - this.y, t = up / (up > 0 ? near : d + r) + 0.004, s = before(near);
    const mid = (Math.atan2(dx, dz) / (2 * Math.PI)) * AROUND, half = (Math.asin(Math.min(1, r / d)) / (2 * Math.PI)) * AROUND;
    for (let a = Math.floor(mid - half), e = Math.ceil(mid + half); a <= e; a++) if (this.slope[((a + AROUND) % AROUND) * STEPS + s] <= t) return false;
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
  /** five planes (a, b, c, d): left, right, bottom, top, near */
  private readonly P = new Float64Array(20);
  private readonly L = new Float64Array(8);
  private texels = 0;
  private mx = 0;
  private my = 0;
  private mz = 0;
  /** metres per second the eye moves; whoever races past needs no doorbells */
  speed = 0;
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
    this.texels = size;
  }

  /** Before a side of the mirror for the cars is drawn. */
  reflect(x: number, y: number, z: number): void {
    this.begin("mirror");
    this.mx = x; this.my = y; this.mz = z;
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
  private readonly choice = [0, 1].map(() => ({ start: new Int32Array(0), count: new Int32Array(0), n: 0, triangles: 0 }));

  /** `table`: first index, count, and the box in the mesh's own frame, eight numbers each (`splitPieces`). `x`, `y`, `z`: where the mesh stands. */
  constructor(private readonly table: Float32Array, private readonly x: number, private readonly y: number, private readonly z: number) {
    this.n = table.length / 8;
    for (const c of this.choice) { c.start = new Int32Array(this.n); c.count = new Int32Array(this.n); }
  }

  pick(): boolean {
    const c = this.choice[view.pass === "picture" ? 0 : 1], T = this.table, { x, y, z } = this;
    c.n = 0;
    c.triangles = 0;
    let end = -1;
    for (let i = 0, o = 0; i < this.n; i++, o += 8) {
      if (!view.sees(T[o + 2] + x, T[o + 3] + y, T[o + 4] + z, T[o + 5] + x, T[o + 6] + y, T[o + 7] + z)) continue;
      if (T[o] === end) c.count[c.n - 1] += T[o + 1];
      else { c.start[c.n] = T[o]; c.count[c.n++] = T[o + 1]; }
      end = T[o] + T[o + 1];
      c.triangles += T[o + 1] / 3;
    }
    return c.n > 0;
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

/** The same for a list whose order must stay: runs of `run` triangles, each with its box. Good where things follow each other house by house. */
export function runPieces(d: MeshData, run: number): MeshData {
  const P = d.attributes.position.data as Float32Array, I = d.index, rows: number[] = [];
  for (let s = 0; s < I.length; s += run * 3) {
    const e = Math.min(I.length, s + run * 3), b = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    for (let i = s; i < e; i++) for (let k = 0; k < 3; k++) {
      const v = P[I[i] * 3 + k];
      if (v < b[k]) b[k] = v;
      if (v > b[k + 3]) b[k + 3] = v;
    }
    rows.push(s, e - s, ...b);
  }
  return { ...d, pieces: new Float32Array(rows) };
}
