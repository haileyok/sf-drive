import type { Grid } from "./drive";

/**
 * What the coupe (drive.ts) and she (her.ts) bump into: building outlines, poles, trees, parked cars, hydrants, benches as shapes seen from above, each with the
 * heights between which it stands, and the cars of the traffic as boxes that move. Some are light (café tables and chairs, boards, crates, bikes, people): they
 * stop her, while the coupe only knocks them and goes on (qlight below). Made by engine/export/coupe_solid.mjs, read from the coupe's data files (unpack()
 * below; older scenes carry it base64 as `solid`). Scene coordinates.
 *
 * Binary, little-endian. "SOL2" (engine/export/solid_file.mjs writes it), small numbers that pack well:
 *   header  "SOL2", circles, boxes, polygons, corners, x0, z0, cell, nx, nz,             (32-bit words: counts u32, x0 z0 cell f32, nx nz u32)
 *           heavy circles, heavy boxes, step                                             (u32: the circles and boxes from there on are light; f32: m a step of x, z)
 *   then arrays of 16-bit numbers, one field after another, each array padded to 4 bytes:
 *   circles x, z, r, lo, hi                       x, z i16 steps from the scene's origin; r u16 mm; lo, hi i16 cm (world heights between which it stands)
 *   boxes   x, z, half along, half across, heading, lo, hi        halves u16 mm; heading u16 in 1/65536 of a turn clockwise from north ("along" is the box's own z)
 *   polys   corners, lo, hi                       u16, i16 cm, i16 cm: each outline's corners follow the last one's, the outline either way round
 *   corners x, z                                  u16: each the difference (mod 65536, steps) from the corner before it
 *   cells   nx * nz counts (u16), then the list: shape << 2 | kind (0 circle, 1 box, 2 polygon), rising within each cell and each stored as its difference from the one
 *           before, as u16 low halves, then u16 high halves
 * "SOL1" (older scenes, tests) is 32-bit words: the header to nz, then circles (f32 x 5), boxes (f32 x 8: x, z, halves, cos, sin, lo, hi), polys (first corner u32,
 * corners u32, lo, hi f32), corners (f32 x 2), cells (nx * nz + 1 offsets u32, then the list); everything in it is heavy.
 */

/** A map's arrays (Solid's fields of the same names): circles 5 numbers each, boxes 8, polys 4 (first corner, corners, then lo and hi as f32 in the same words), corners 2; the cells
 *  (x0, z0, cell, nx, nz), `start` (nx * nz + 1 offsets into `list`) and `list` (shape << 2 | kind); circles and boxes from heavyCircles, heavyBoxes on are light. */
export interface SolidArrays { circles: Float32Array; boxes: Float32Array; polys: Uint32Array; corners: Float32Array; x0: number; z0: number; cell: number; nx: number; nz: number; start: Uint32Array; list: Uint32Array; heavyCircles: number; heavyBoxes: number }

/** One touch: where (px, pz), which way the car is pushed out (nx, nz, a unit vector), how deep, and how fast the other thing moves there (vx, vz). */
export interface Touch { px: number; pz: number; nx: number; nz: number; depth: number; vx: number; vz: number }

const MOST_TOUCHES = 8, MOST_CARS = 128, MOST_LIGHTS = 16;
/** points of the car's outline tested against buildings, as (along, across) in halves: the corners, the middles of the ends, three more along each side */
const SAMPLES = [1, 1, 1, -1, -1, 1, -1, -1, 1, 0, -1, 0, 0.5, 1, 0.5, -1, 0, 1, 0, -1, -0.5, 1, -0.5, -1];
/** and for a box no bigger than a person (her.ts): the corners and the middles of the sides */
const SMALL = [1, 1, 1, -1, -1, 1, -1, -1, 1, 0, -1, 0, 0, 1, 0, -1];

export class Solid {
  circles!: Float32Array; boxes!: Float32Array; polys!: Uint32Array; polyH!: Float32Array; corners!: Float32Array;
  x0 = 0; z0 = 0; cell = 1; nx = 1; nz = 1;
  /** circles and boxes from these on are light */
  heavyCircles = 0; heavyBoxes = 0;
  private start!: Uint32Array; private list!: Uint32Array;
  /** made on load, for quick misses: each box's half extent along x and z, each outline's box (x0, z0, x1, z1) */
  private reach!: Float32Array; private polyBox!: Float32Array;
  /** shapes seen in this query, so that one in several cells counts once */
  private stamp!: Uint32Array; private now = 0;
  /** the cars of the traffic near the coupe as boxes, set by them (traffic.ts) in every step: x, z, half along, half across, cos, sin, vx, vz */
  readonly cars = new Float32Array(MOST_CARS * 8); /** how high each stands */ readonly carY = new Float32Array(MOST_CARS); carCount = 0;
  /** what the last query found */
  readonly touches: Touch[] = Array.from({ length: MOST_TOUCHES }, () => ({ px: 0, pz: 0, nx: 0, nz: 0, depth: 0, vx: 0, vz: 0 })); count = 0;
  /** with qlight 2, the light things the last query met, apart from the touches: their ids (a circle's number, or circles + a box's number; see size()) */
  readonly lights = new Int32Array(MOST_LIGHTS); lightCount = 0;

  constructor(data: ArrayBuffer | Uint8Array | string | null) { this.load(data); }

  /** Another map in place of this one (the nearer part comes first, all of it later): the format above, base64 or bytes; null for nothing to bump into. */
  load(data: ArrayBuffer | Uint8Array | string | null): void {
    const bytes = typeof data === "string" ? Uint8Array.from(atob(data), (c) => c.charCodeAt(0)) : data instanceof Uint8Array ? data : data ? new Uint8Array(data) : new Uint8Array(0);
    const two = bytes.length >= 52 && bytes[3] === 50;
    if (bytes.length < 40 || bytes[0] !== 83 || bytes[1] !== 79 || bytes[2] !== 76 || (bytes[3] !== 49 && !two)) {
      // nothing to bump into: an empty map of one cell
      this.circles = new Float32Array(0); this.boxes = new Float32Array(0); this.polys = new Uint32Array(0); this.polyH = new Float32Array(0); this.corners = new Float32Array(0);
      this.x0 = this.z0 = -1e6; this.cell = 2e6; this.nx = this.nz = 1; this.start = new Uint32Array(2); this.list = new Uint32Array(0); this.stamp = new Uint32Array(0);
      this.heavyCircles = this.heavyBoxes = 0; this.reach = new Float32Array(0); this.polyBox = new Float32Array(0); return;
    }
    const buf = bytes.byteOffset % 4 ? bytes.slice().buffer : bytes.buffer, o = bytes.byteOffset % 4 ? 0 : bytes.byteOffset;
    const u = new Uint32Array(buf, o, 13), f = new Float32Array(buf, o, 13);
    const nc = u[1], nb = u[2], np = u[3], nv = u[4];
    this.x0 = f[5]; this.z0 = f[6]; this.cell = f[7]; this.nx = u[8]; this.nz = u[9];
    const cells = this.nx * this.nz;
    if (!two) {
      this.heavyCircles = nc; this.heavyBoxes = nb;
      let at = o + 40;
      this.circles = new Float32Array(buf, at, nc * 5); at += nc * 20;
      this.boxes = new Float32Array(buf, at, nb * 8); at += nb * 32;
      this.polys = new Uint32Array(buf, at, np * 4); this.polyH = new Float32Array(buf, at, np * 4); at += np * 16;
      this.corners = new Float32Array(buf, at, nv * 2); at += nv * 8;
      this.start = new Uint32Array(buf, at, cells + 1); at += (cells + 1) * 4;
      this.list = new Uint32Array(buf, at, this.start[cells]);
    } else {
      this.heavyCircles = u[10]; this.heavyBoxes = u[11];
      const step = f[12];
      let at = o + 52;
      const i16 = (n: number): Int16Array => { const a = new Int16Array(buf, at, n); at += (n * 2 + 3) & ~3; return a; };
      const u16 = (n: number): Uint16Array => { const a = new Uint16Array(buf, at, n); at += (n * 2 + 3) & ~3; return a; };
      const C = (this.circles = new Float32Array(nc * 5));
      { const x = i16(nc), z = i16(nc), r = u16(nc), lo = i16(nc), hi = i16(nc); for (let n = 0; n < nc; n++) { const b = n * 5; C[b] = x[n] * step; C[b + 1] = z[n] * step; C[b + 2] = r[n] / 1000; C[b + 3] = lo[n] / 100; C[b + 4] = hi[n] / 100; } }
      const B = (this.boxes = new Float32Array(nb * 8));
      {
        const x = i16(nb), z = i16(nb), hl = u16(nb), hw = u16(nb), h = u16(nb), lo = i16(nb), hi = i16(nb);
        for (let n = 0; n < nb; n++) { const b = n * 8, a = (h[n] / 65536) * 2 * Math.PI; B[b] = x[n] * step; B[b + 1] = z[n] * step; B[b + 2] = hl[n] / 1000; B[b + 3] = hw[n] / 1000; B[b + 4] = Math.cos(a); B[b + 5] = Math.sin(a); B[b + 6] = lo[n] / 100; B[b + 7] = hi[n] / 100; }
      }
      const P = (this.polys = new Uint32Array(np * 4)), PH = (this.polyH = new Float32Array(P.buffer));
      { const k = u16(np), lo = i16(np), hi = i16(np); let first = 0; for (let n = 0; n < np; n++) { P[n * 4] = first; P[n * 4 + 1] = k[n]; PH[n * 4 + 2] = lo[n] / 100; PH[n * 4 + 3] = hi[n] / 100; first += k[n]; } }
      const V = (this.corners = new Float32Array(nv * 2));
      { const dx = u16(nv), dz = u16(nv); let x = 0, z = 0; for (let k = 0; k < nv; k++) { x = (x + dx[k]) & 0xffff; z = (z + dz[k]) & 0xffff; V[k * 2] = ((x << 16) >> 16) * step; V[k * 2 + 1] = ((z << 16) >> 16) * step; } }
      const count = u16(cells), S = (this.start = new Uint32Array(cells + 1));
      for (let c = 0; c < cells; c++) S[c + 1] = S[c] + count[c];
      const m = S[cells], lo = u16(m), hi = u16(m), L = (this.list = new Uint32Array(m));
      for (let c = 0; c < cells; c++) { let e = 0; for (let j = S[c]; j < S[c + 1]; j++) { e = (e + (lo[j] | (hi[j] << 16))) >>> 0; L[j] = e; } }
    }
    this.ready();
  }

  /** The arrays of a map as load() makes them (src/where.ts merges the tiles' maps into one in a worker): no copy is made. */
  take(m: SolidArrays): void {
    this.circles = m.circles; this.boxes = m.boxes; this.polys = m.polys; this.polyH = new Float32Array(m.polys.buffer, m.polys.byteOffset, m.polys.length); this.corners = m.corners;
    this.x0 = m.x0; this.z0 = m.z0; this.cell = m.cell; this.nx = m.nx; this.nz = m.nz; this.start = m.start; this.list = m.list; this.heavyCircles = m.heavyCircles; this.heavyBoxes = m.heavyBoxes;
    this.ready();
  }

  /** What a map holds as arrays, for take() and arrays(). */
  arrays(): SolidArrays {
    return { circles: this.circles, boxes: this.boxes, polys: this.polys, corners: this.corners, x0: this.x0, z0: this.z0, cell: this.cell, nx: this.nx, nz: this.nz, start: this.start, list: this.list, heavyCircles: this.heavyCircles, heavyBoxes: this.heavyBoxes };
  }

  /** what is made on load for quick misses */
  private ready(): void {
    const nc = this.circles.length / 5, nb = this.boxes.length / 8, np = this.polys.length / 4;
    this.stamp = new Uint32Array(nc + nb + np); this.now = 0;
    const B = this.boxes, R = (this.reach = new Float32Array(nb * 2));
    for (let n = 0; n < nb; n++) { const b = n * 8, c = Math.abs(B[b + 4]), s = Math.abs(B[b + 5]); R[n * 2] = s * B[b + 2] + c * B[b + 3]; R[n * 2 + 1] = c * B[b + 2] + s * B[b + 3]; }
    const P = this.polys, V = this.corners, PB = (this.polyBox = new Float32Array(np * 4));
    for (let n = 0; n < np; n++) {
      let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
      for (let k = P[n * 4], e = k + P[n * 4 + 1]; k < e; k++) { const x = V[k * 2], z = V[k * 2 + 1]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (z < z0) z0 = z; if (z > z1) z1 = z; }
      PB[n * 4] = x0; PB[n * 4 + 1] = z0; PB[n * 4 + 2] = x1; PB[n * 4 + 3] = z1;
    }
  }

  /** How big a light (or any) thing is: a circle's radius, a box's longer half side; id as in lights. */
  size(id: number): number {
    const nc = this.circles.length / 5;
    return id < nc ? this.circles[id * 5 + 2] : Math.max(this.boxes[(id - nc) * 8 + 2], this.boxes[(id - nc) * 8 + 3]);
  }

  /** whoever asks is in a tunnel: the houses on the hill over it, whose cellars the map takes to reach down to the lowest street round them, are not in the way there */
  under = false;
  /** Is the point inside a building's outline (that stands higher than y, and not on a hill over a tunnel in which y is)? For the camera's arm. */
  inside(x: number, z: number, y = -1e9): boolean {
    const i = Math.floor((x - this.x0) / this.cell), k = Math.floor((z - this.z0) / this.cell);
    if (i < 0 || k < 0 || i >= this.nx || k >= this.nz) return false;
    const c = k * this.nx + i, L = this.list;
    for (let j = this.start[c]; j < this.start[c + 1]; j++) {
      const e = L[j], s = e >> 2;
      if ((e & 3) !== 2) continue;
      const P = this.polys, base = s * 4, PB = this.polyBox;
      if (x < PB[base] || x > PB[base + 2] || z < PB[base + 1] || z > PB[base + 3] || this.polyH[base + 3] < y || (y > -1e8 && this.polyH[base + 2] > y + 2.5) || (this.under && this.polyH[base + 2] > -900)) continue;
      if (inPoly(this.corners, P[base], P[base + 1], x, z)) return true;
    }
    return false;
  }

  /**
   * How high a camera at (x, z) must be that would like to be at height y, the ground there being at g: CLEAR metres above what stands there and is no taller than TALL (parked
   * cars, the traffic's), easing up over the last metre before it; y where there is nothing. Infinity where something taller stands in its way (a van, a bus, a container). Not the
   * water, which reaches as high as anything (where_tiles.ts): the camera goes out over it.
   */
  over(x: number, z: number, y: number, g: number): number {
    const B = this.boxes, K = this.cars, L = this.list, most = 1 + LENS;
    let up = y;
    const i0 = Math.max(0, Math.floor((x - most - this.x0) / this.cell)), i1 = Math.min(this.nx - 1, Math.floor((x + most - this.x0) / this.cell));
    const k0 = Math.max(0, Math.floor((z - most - this.z0) / this.cell)), k1 = Math.min(this.nz - 1, Math.floor((z + most - this.z0) / this.cell));
    for (let k = k0; k <= k1; k++) for (let i = i0; i <= i1; i++) for (let j = this.start[k * this.nx + i], e = this.start[k * this.nx + i + 1]; j < e; j++) {
      const n = L[j] >>> 2, b = n * 8;
      if ((L[j] & 3) !== 1 || n >= this.heavyBoxes || B[b + 7] > 5000 || B[b + 7] + CLEAR <= up || B[b + 6] > y) continue;
      up = Math.max(up, clear(B, b, x, z, y, B[b + 7], g));
    }
    for (let j = 0; j < this.carCount; j++) if (Math.abs(this.carY[j] - g) < 3.5) up = Math.max(up, clear(K, j * 8, x, z, y, g + (K[j * 8 + 2] > LONG ? 3.2 : 1.6), g));
    return up;
  }

  /**
   * What a box (the car seen from above: middle cx, cz, heading's sin and cos, half length and width) between heights lo and hi touches: `touches[0 .. count)`,
   * the deepest first. Buildings, things that stand, and the cars of the traffic; light things as `light` says (qlight). (For what is not done in every step; the
   * step sets the q fields and calls ask().)
   */
  query(cx: number, cz: number, s: number, c: number, hl: number, hw: number, lo: number, hi: number, light = 0): number {
    this.qx = cx; this.qz = cz; this.qs = s; this.qc = c; this.qhl = hl; this.qhw = hw; this.qlo = lo; this.qhi = hi; this.qlight = light;
    return this.ask();
  }

  /** the box that ask() tests, as query() takes it; numbers go by fields, never as arguments, so that a step makes nothing new on the heap */
  qx = 0; qz = 0; qs = 0; qc = 1; qhl = 0; qhw = 0; qlo = 0; qhi = 0;
  /** light things: 0 not asked for (the coupe's knocks), 1 they touch as the rest do (her), 2 they are listed apart in lights (what the coupe goes through) */
  qlight = 0;
  /** query() on the q fields */
  ask(): number {
    this.count = 0; this.lightCount = 0;
    const cx = this.qx, cz = this.qz, lo = this.qlo, hi = this.qhi, reach = this.qhl + this.qhw, light = this.qlight;
    // the box round the query: whatever lies wholly outside it is missed at once
    const ax0 = cx - reach, ax1 = cx + reach, az0 = cz - reach, az1 = cz + reach;
    const i0 = Math.max(0, Math.floor((ax0 - this.x0) / this.cell)), i1 = Math.min(this.nx - 1, Math.floor((ax1 - this.x0) / this.cell));
    const k0 = Math.max(0, Math.floor((az0 - this.z0) / this.cell)), k1 = Math.min(this.nz - 1, Math.floor((az1 - this.z0) / this.cell));
    const nc = this.circles.length / 5, nb = this.boxes.length / 8, hc = this.heavyCircles, hb = this.heavyBoxes;
    const C = this.circles, B = this.boxes, R = this.reach, PB = this.polyBox, PH = this.polyH, L = this.list, st = this.start, stamp = this.stamp;
    this.now = (this.now + 1) >>> 0; if (this.now === 0) { stamp.fill(0); this.now = 1; }
    const now = this.now;
    for (let k = k0; k <= k1; k++) for (let i = i0; i <= i1; i++) {
      const cell = k * this.nx + i;
      for (let j = st[cell], e1 = st[cell + 1]; j < e1; j++) {
        const e = L[j], kind = e & 3, n = e >>> 2;
        if (kind === 0) {
          if (n >= hc && light === 0) continue;
          const b = n * 5, x = C[b], z = C[b + 1], r = C[b + 2];
          if (x + r < ax0 || x - r > ax1 || z + r < az0 || z - r > az1 || C[b + 4] < lo || C[b + 3] > hi || stamp[n] === now) continue;
          stamp[n] = now; this.alight = n >= hc && light === 2; this.aid = n;
          this.circle(b);
        } else if (kind === 1) {
          if (n >= hb && light === 0) continue;
          const b = n * 8, x = B[b], z = B[b + 1], rx = R[n * 2], rz = R[n * 2 + 1], id = nc + n;
          if (x + rx < ax0 || x - rx > ax1 || z + rz < az0 || z - rz > az1 || B[b + 7] < lo || B[b + 6] > hi || stamp[id] === now) continue;
          stamp[id] = now; this.alight = n >= hb && light === 2; this.aid = id;
          this.box(B, b, 0);
        } else {
          const b = n * 4, id = nc + nb + n;
          if (PB[b + 2] < ax0 || PB[b] > ax1 || PB[b + 3] < az0 || PB[b + 1] > az1 || PH[b + 3] < lo || PH[b + 2] > hi || (this.under && PH[b + 2] > -900) || stamp[id] === now) continue;
          stamp[id] = now; this.alight = false;
          this.poly(this.polys[b], this.polys[b + 1]);
        }
      }
    }
    this.alight = false;
    const K = this.cars, rq = this.qhl + this.qhw;
    for (let j = 0; j < this.carCount; j++) {
      if (Math.abs(this.carY[j] - lo) > 3.5) continue;
      const b = j * 8, dx = K[b] - cx, dz = K[b + 1] - cz, r = rq + K[b + 2] + K[b + 3];
      if (dx * dx + dz * dz > r * r) continue;
      this.box(K, b, 1);
    }
    return this.count;
  }

  /** a touch to add (add() reads these) */
  private apx = 0; private apz = 0; private anx = 0; private anz = 0; private adepth = 0; private avx = 0; private avz = 0;
  /** the shape being tested: listed apart (qlight 2) rather than touched, and its id */
  private alight = false; private aid = 0;
  private add(): void {
    const depth = this.adepth;
    if (!(depth > 0)) return;
    if (this.alight) { if (this.lightCount < MOST_LIGHTS) this.lights[this.lightCount++] = this.aid; return; }
    const T = this.touches;
    let at = this.count;
    if (at === MOST_TOUCHES) { if (depth <= T[at - 1].depth) return; at--; } else this.count++;
    while (at > 0 && T[at - 1].depth < depth) { const a = T[at], b = T[at - 1]; a.px = b.px; a.pz = b.pz; a.nx = b.nx; a.nz = b.nz; a.depth = b.depth; a.vx = b.vx; a.vz = b.vz; at--; }
    const t = T[at]; t.px = this.apx; t.pz = this.apz; t.nx = this.anx; t.nz = this.anz; t.depth = depth; t.vx = this.avx; t.vz = this.avz;
  }

  /** a round thing (circles from b): the car's point nearest to its middle */
  private circle(b: number): void {
    const C = this.circles, x = C[b], z = C[b + 1], r = C[b + 2], s = this.qs, c = this.qc, hl = this.qhl, hw = this.qhw;
    const dx = x - this.qx, dz = z - this.qz, a = dx * s + dz * c, w = dx * c - dz * s;          // along and across the car (across: to its right)
    if (Math.abs(a) > hl + r || Math.abs(w) > hw + r) return;
    const qa = a < -hl ? -hl : a > hl ? hl : a, qb = w < -hw ? -hw : w > hw ? hw : w;
    if (qa !== a || qb !== w) {
      const ea = a - qa, eb = w - qb, d = Math.sqrt(ea * ea + eb * eb);
      if (d >= r || d < 1e-9) return;
      const nx = -(ea * s + eb * c) / d, nz = -(ea * c - eb * s) / d;              // from the thing towards the car
      { this.apx = x + nx * r; this.apz = z + nz * r; this.anx = nx; this.anz = nz; this.adepth = r - d; this.avx = 0; this.avz = 0; this.add(); }
      return;
    }
    // its middle is inside the car: out along the nearest side
    const da = hl - Math.abs(a), db = hw - Math.abs(w);
    if (da < db) { const g = a > 0 ? -1 : 1; { this.apx = x; this.apz = z; this.anx = g * s; this.anz = g * c; this.adepth = da + r; this.avx = 0; this.avz = 0; this.add(); } }
    else { const g = w > 0 ? -1 : 1; { this.apx = x; this.apz = z; this.anx = g * c; this.anz = -g * s; this.adepth = db + r; this.avx = 0; this.avz = 0; this.add(); } }
  }

  /** a box (a bench, a parked car: A = boxes; another car of the traffic, moving: A = cars) from b: pushed out along the axis where they overlap least, at the corner that is deepest in the other */
  private box(A: Float32Array, b: number, moving: number): void {
    const cx = this.qx, cz = this.qz, s = this.qs, c = this.qc, hl = this.qhl, hw = this.qhw;
    const x = A[b], z = A[b + 1], ol = A[b + 2], ow = A[b + 3], oc = A[b + 4], os = A[b + 5];
    const dx = x - cx, dz = z - cz;
    let best = 1e9, nx = 0, nz = 0;
    for (let k = 0; k < 4; k++) {
      const ax = k === 0 ? s : k === 1 ? c : k === 2 ? os : oc, az = k === 0 ? c : k === 1 ? -s : k === 2 ? oc : -os;
      const mine = hl * Math.abs(s * ax + c * az) + hw * Math.abs(c * ax - s * az), other = ol * Math.abs(os * ax + oc * az) + ow * Math.abs(oc * ax - os * az);
      const d = dx * ax + dz * az, deep = mine + other - Math.abs(d);
      if (deep <= 0) return;
      if (deep < best) { best = deep; const g = d > 0 ? -1 : 1; nx = ax * g; nz = az * g; }
    }
    let px = cx + dx / 2, pz = cz + dz / 2, far = -1e9;
    for (let side = 0; side < 2; side++) for (let f = -1; f <= 1; f += 2) for (let r = -1; r <= 1; r += 2) {
      const bx = side ? x : cx, bz = side ? z : cz, bs = side ? os : s, bc = side ? oc : c, bl = side ? ol : hl, bw = side ? ow : hw;
      const qx = bx + bs * f * bl + bc * r * bw, qz = bz + bc * f * bl - bs * r * bw;
      const tx = side ? cx : x, tz = side ? cz : z, ts = side ? s : os, tc = side ? c : oc, tl = side ? hl : ol, tw = side ? hw : ow;
      const ex = qx - tx, ez = qz - tz, inside = Math.min(tl - Math.abs(ex * ts + ez * tc), tw - Math.abs(ex * tc - ez * ts));
      if (inside > far) { far = inside; px = qx; pz = qz; }
    }
    this.apx = px; this.apz = pz; this.anx = nx; this.anz = nz; this.adepth = best; this.avx = moving ? A[b + 6] : 0; this.avz = moving ? A[b + 7] : 0;
    this.add();
  }

  /** a building: the car's corners and the middles of its sides that are inside, and the building's corners that are inside the car */
  private poly(first: number, n: number): void {
    const V = this.corners, cx = this.qx, cz = this.qz, s = this.qs, c = this.qc, hl = this.qhl, hw = this.qhw;
    // missed if the box's middle is outside and the outline is further from it than the box's corners
    {
      let inside = false, d2 = Infinity;
      for (let j = 0, m = n - 1; j < n; m = j++) {
        const a = (first + j) * 2, b = (first + m) * 2, ax = V[a], az = V[a + 1], bx = V[b], bz = V[b + 1];
        if (az > cz !== bz > cz && cx < ((bx - ax) * (cz - az)) / (bz - az) + ax) inside = !inside;
        const ex = bx - ax, ez = bz - az, l2 = ex * ex + ez * ez;
        let t = l2 > 0 ? ((cx - ax) * ex + (cz - az) * ez) / l2 : 0; t = t < 0 ? 0 : t > 1 ? 1 : t;
        const px = ax + ex * t - cx, pz = az + ez * t - cz, e2 = px * px + pz * pz;
        if (e2 < d2) d2 = e2;
      }
      if (!inside && d2 > hl * hl + hw * hw) return;
    }
    // the deepest point, or the middle of those as deep as it within 2 cm (a nose square on a wall is pushed at its middle, not at one corner)
    let best = 0, bx = 0, bz = 0, bnx = 0, bnz = 0, sx = 0, sz = 0, many = 0;
    const SM = hl <= 0.5 && hw <= 0.5 ? SMALL : SAMPLES;
    for (let k = 0; k < SM.length; k += 2) {
      const f = SM[k], r = SM[k + 1];
      const qx = cx + s * f * hl + c * r * hw, qz = cz + c * f * hl - s * r * hw;
      // inside the outline? (crossing number)
      let inside = false;
      for (let j = 0, m = n - 1; j < n; m = j++) {
        const a = (first + j) * 2, b = (first + m) * 2, zj = V[a + 1], zk = V[b + 1];
        if (zj > qz !== zk > qz && qx < ((V[b] - V[a]) * (qz - zj)) / (zk - zj) + V[a]) inside = !inside;
      }
      if (!inside) continue;
      // the nearest point of the outline: out that way
      let d2 = 1e18, ox = 0, oz = 0;
      for (let j = 0; j < n; j++) {
        const a = (first + j) * 2, b = (first + ((j + 1) % n)) * 2, ax = V[a], az = V[a + 1], ex = V[b] - ax, ez = V[b + 1] - az, l2 = ex * ex + ez * ez;
        let t = l2 > 0 ? ((qx - ax) * ex + (qz - az) * ez) / l2 : 0; t = t < 0 ? 0 : t > 1 ? 1 : t;
        const px = ax + ex * t, pz = az + ez * t, e2 = (px - qx) * (px - qx) + (pz - qz) * (pz - qz);
        if (e2 < d2) { d2 = e2; ox = px; oz = pz; }
      }
      const d = Math.sqrt(d2);
      if (d > best + 0.02) { sx = 0; sz = 0; many = 0; }
      if (d > best - 0.02) { sx += qx; sz += qz; many++; }
      if (d > best && d > 1e-6) { best = d; bx = qx; bz = qz; bnx = (ox - qx) / d; bnz = (oz - qz) / d; }
    }
    if (best > 0) { this.apx = many > 1 ? sx / many : bx; this.apz = many > 1 ? sz / many : bz; this.anx = bnx; this.anz = bnz; this.adepth = best; this.avx = 0; this.avz = 0; this.add(); }
    // a corner of the building in the car's side: pushed away from it along the nearest side of the car
    for (let j = 0; j < n; j++) {
      const a = (first + j) * 2, dx = V[a] - cx, dz = V[a + 1] - cz, al = dx * s + dz * c, ac = dx * c - dz * s;
      if (Math.abs(al) >= hl || Math.abs(ac) >= hw) continue;
      const da = hl - Math.abs(al), db = hw - Math.abs(ac);
      if (da < db) { const g = al > 0 ? -1 : 1; { this.apx = V[a]; this.apz = V[a + 1]; this.anx = g * s; this.anz = g * c; this.adepth = da; this.avx = 0; this.avz = 0; this.add(); } }
      else { const g = ac > 0 ? -1 : 1; { this.apx = V[a]; this.apz = V[a + 1]; this.anx = g * c; this.anz = -g * s; this.adepth = db; this.avx = 0; this.avz = 0; this.add(); } }
    }
  }
}

/** a camera's way over a box (over() above): how far it keeps from it and how high above it, how tall a thing it still looks over, and from which half length on one of the traffic's cars is a bus */
const LENS = 0.3, CLEAR = 0.15, TALL = 2.05, LONG = 3.2;
function clear(A: Float32Array, b: number, x: number, z: number, y: number, hi: number, g: number): number {
  const dx = x - A[b], dz = z - A[b + 1], a = Math.max(0, Math.abs(dx * A[b + 5] + dz * A[b + 4]) - A[b + 2]), w = Math.max(0, Math.abs(dx * A[b + 4] - dz * A[b + 5]) - A[b + 3]), d = Math.sqrt(a * a + w * w);
  if (hi > g + TALL) return d < LENS && hi > y ? Infinity : y;
  const t = Math.min(1, 1 + LENS - d);
  return t <= 0 || hi + CLEAR <= y ? y : y + (hi + CLEAR - y) * t * t * (3 - 2 * t);
}

function inPoly(V: Float32Array, first: number, n: number, x: number, z: number): boolean {
  let inside = false;
  for (let j = 0, k = n - 1; j < n; k = j++) {
    const a = (first + j) * 2, b = (first + k) * 2, zj = V[a + 1], zk = V[b + 1];
    if (zj > z !== zk > z && x < ((V[b] - V[a]) * (z - zj)) / (zk - zj) + V[a]) inside = !inside;
  }
  return inside;
}

/** The drawn ground as a grid of heights (engine/export/coupe_solid.mjs samples part ground's own surface): mm above base, 65535 where it has none, base64. */
export interface Heights { x0: number; z0: number; step: number; nx: number; nz: number; base: number; data: string }

/** Heights as drive.ts reads them (Ground's grids), or null if there are none. */
export function grid(h: Heights | null | undefined): Grid | null {
  if (!h || !h.data) return null;
  const raw = Uint8Array.from(atob(h.data), (c) => c.charCodeAt(0)), H = new Uint16Array(raw.buffer, 0, raw.length >> 1);
  if (H.length < h.nx * h.nz) return null;
  return { x0: h.x0, z0: h.z0, step: h.step, nx: h.nx, nz: h.nz, base: h.base, scale: 0.001, h: H, none: 65535 };
}

/**
 * The coupe's data in files of its own (moves_coupe.json names them; engine/export/coupe_moves.mjs writes them): `near` holds the collision map and the ground
 * within some 128 m of where it waits and comes first, `far` holds all of it and comes after the first picture. Each file is arrays one after another (every one
 * on a 4-byte boundary): the collision map (format above) and grids of heights as u16 mm above base (65535: no ground there), each height stored as its
 * difference (mod 65536) from the plane through the three before it (left, below, below left), which packs well.
 */
export interface Pack { file: string; bytes: number; solid: [number, number] | null; grids: { x0: number; z0: number; step: number; nx: number; nz: number; base: number; at: number }[] }

/** What one of those files holds: the collision map's bytes (for Solid.load) and the grids as drive.ts reads them, the finest first. */
export function unpack(p: Pack, file: ArrayBuffer): { solid: Uint8Array | null; grids: Grid[] } {
  const grids: Grid[] = p.grids.map((g) => {
    const n = g.nx * g.nz, d = new Uint16Array(file, g.at, n), h = new Uint16Array(n), nx = g.nx;
    for (let i = 0; i < nx && i < n; i++) h[i] = ((i ? h[i - 1] : 0) + d[i]) & 0xffff;
    for (let o = nx; o < n; o += nx) {
      h[o] = (h[o - nx] + d[o]) & 0xffff;
      for (let i = 1; i < nx; i++) h[o + i] = (h[o + i - 1] + h[o + i - nx] - h[o + i - nx - 1] + d[o + i]) & 0xffff;
    }
    return { x0: g.x0, z0: g.z0, step: g.step, nx: g.nx, nz: g.nz, base: g.base, scale: 0.001, h, none: 65535 };
  });
  return { solid: p.solid ? new Uint8Array(file, p.solid[0], p.solid[1]) : null, grids };
}
