/**
 * Part `houses`: every building of the city that is not a landmark, from the same generator as the game (src/buildings), written for the engine (engine/CONTRACT.md).
 *
 *   npx rolldown engine/export/houses.ts --platform=node --format=cjs --file /tmp/houses.cjs && node /tmp/houses.cjs [--only A|AB|ABC] [--dry] [--probe]
 *   --probe: counts rooms that leave the outline of their house (must be none). SF_PARTS as in part.mjs; part items (lamps in shops) and part landmarks are read from there.
 *
 * Rings by distance of a house's box from the block (x 700..960, z 2010..2260): A to 25 m at its finest (joinery), B to 120 m near forms, C to 400 m level 0, D beyond level 1,
 * D only what can be seen from Columbus towards downtown. One mesh per house in A and B, one per tile further out.
 *
 * What the game drew in its window shader is geometry here: the wall between the windows, casings, reveals, sashes and bars, the pane (`glass`) and behind it a room, a box
 * with floor, ceiling, back and sides (A and B; where none fits inside the house, a dark wall 0.6 m behind the pane), or a dark wall a metre behind (C and D). The light pools
 * in front of shops are left out: the engine makes its own light. Houses that a landmark of part `landmarks` replaces are left out.
 * No baked occlusion: the vertex colour's alpha is the wear, not shade.
 */
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { homedir } from "node:os";
import { buildTile } from "../../src/buildings/index";
import { LAYERS, METAL, FURNITURE, USE, SASH, SASH_TABLE, SASH_COLORS, BARE } from "../../src/buildings/layers";
import type { Building, TileJson } from "../../src/buildings/types";
import { ORIGIN, PARTS, Part } from "./part.mjs";

const HOME = homedir(), R7 = join(HOME, "scratch-ref/sf-drive/round7"), TEX = join(HOME, "scratch-ref/sf-drive/engine/cache/houses_tex");
const BLOCK = [700, 2010, 960, 2260], RING = { A: 25, B: 120, C: 400 };
/** Where the first picture is taken from, and which way it looks: ring D is what lies in that half of the city. */
const EYE = [797, 2193], LOOK = (135 * Math.PI) / 180, WIDE = (44 * Math.PI) / 180;
const args = process.argv.slice(2), ONLY = args.includes("--only") ? args[args.indexOf("--only") + 1] : "ABCD", DRY = args.includes("--dry");

// ------------------------------------------------------------------------------------------------ growing arrays

class Grow<T extends Float32Array | Uint32Array | Uint8Array | Uint16Array> {
  a: T; n = 0;
  constructor(private readonly make: (n: number) => T, cap = 1 << 16) { this.a = make(cap); }
  room(k: number) { if (this.n + k > this.a.length) { const b = this.make(Math.max(this.a.length * 2, this.n + k)); b.set(this.a.subarray(0, this.n)); this.a = b; } }
  push1(v: number) { this.room(1); this.a[this.n++] = v; }
  out(): T { return this.a.slice(0, this.n) as T; }
}

/** One mesh being written: vertices with normal, uv, colour (sRGB, a as the family says) and a word; triangles with a material each. */
class Mesh {
  pos = new Grow((n) => new Float32Array(n)); nrm = new Grow((n) => new Float32Array(n)); uv = new Grow((n) => new Float32Array(n));
  col = new Grow((n) => new Uint8Array(n)); x = new Grow((n) => new Uint32Array(n)); idx = new Grow((n) => new Uint32Array(n)); mats = new Grow((n) => new Uint16Array(n));
  get verts() { return this.pos.n / 3; }
  vert(p: ArrayLike<number>, n: ArrayLike<number>, u: number, v: number, c: ArrayLike<number>, x: number) {
    this.pos.room(3); this.nrm.room(3); this.uv.room(2); this.col.room(4); this.x.room(1);
    for (let k = 0; k < 3; k++) { this.pos.a[this.pos.n++] = p[k]; this.nrm.a[this.nrm.n++] = n[k]; }
    this.uv.a[this.uv.n++] = u; this.uv.a[this.uv.n++] = v;
    for (let k = 0; k < 4; k++) this.col.a[this.col.n++] = c[k];
    this.x.a[this.x.n++] = x >>> 0;
  }
  tri(a: number, b: number, c: number, mat: number) { this.idx.room(3); this.idx.a[this.idx.n++] = a; this.idx.a[this.idx.n++] = b; this.idx.a[this.idx.n++] = c; this.mats.push1(mat); }
  /** Four corners in order round the edge, all facing n; uv in the order of the corners. */
  quad(P: number[][], n: ArrayLike<number>, uv: number[], c: ArrayLike<number>, x: number, mat: number) {
    const a = this.verts;
    for (let k = 0; k < 4; k++) this.vert(P[k], n, uv[k * 2], uv[k * 2 + 1], c, x);
    // wound so that the front is the side n points to (cross of the first two edges along n), whichever way round the corners came
    const e1 = [P[1][0] - P[0][0], P[1][1] - P[0][1], P[1][2] - P[0][2]], e2 = [P[2][0] - P[0][0], P[2][1] - P[0][1], P[2][2] - P[0][2]];
    const f = (e1[1] * e2[2] - e1[2] * e2[1]) * n[0] + (e1[2] * e2[0] - e1[0] * e2[2]) * n[1] + (e1[0] * e2[1] - e1[1] * e2[0]) * n[2];
    if (f < 0) { this.tri(a, a + 2, a + 1, mat); this.tri(a, a + 3, a + 2, mat); quadsTurned++; } else { this.tri(a, a + 1, a + 2, mat); this.tri(a, a + 2, a + 3, mat); }
  }
  write(part: Part, name: string) {
    if (!this.idx.n) return -1;
    return part.mesh({ name, pos: this.pos.out(), nrm: this.nrm.out(), uv: this.uv.out(), col: this.col.out(), x: this.x.out(), idx: this.idx.out(), mats: this.mats.out() });
  }
}

// ------------------------------------------------------------------------------------------------ materials

const part = DRY ? null : new Part("houses");
const mats: { name: string; m: Record<string, unknown> }[] = [], matOf = new Map<string, number>();
function mat(name: string, m: Record<string, unknown>) {
  if (!matOf.has(name)) { matOf.set(name, mats.length); mats.push({ name, m: { name, ...m } }); }
  return matOf.get(name)!;
}
const pic = (file: string) => (part ? part.picture(join(TEX, file)) : file);
/** The tiling layers: colour and detail pictures, metres per picture in p[0], how bright a white tint makes them in p[1] (the pictures are grey with a mean of 0.5). */
function layerMat(l: number): number {
  const L = LAYERS[l];
  if (L.size > 0) return mat(L.name, { family: "wall", color: pic(`${L.name}_c.webp`), detail: pic(`${L.name}_d.png`), base: [1, 1, 1], rough: 1, metal: 0, bump: 1, p: [L.size, L.gain, l, 0, 0, 0, 0, 0, 0, 0, 0, 0] });
  // doors, garage doors, ornament and the sheets of names: pictures over the whole thing, tinted
  return mat(L.name, { family: "pbr", color: pic(`${L.name}_c.webp`), detail: pic(`${L.name}_d.png`), base: [Math.min(0.85, L.gain * 0.42)].flatMap((g) => [g, g, g]), rough: 1, metal: 0, bump: 1 });
}
const M = {
  metal: () => mat("metal", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.38, metal: 1 }),
  furniture: () => mat("furniture", { family: "pbr", base: [0.8, 0.8, 0.8], rough: 0.6, metal: 0 }),
  glass: () => mat("glass", { family: "pbr", flags: ["glass"], base: [0.96, 0.97, 0.96], rough: 0.02, metal: 0 }),
  spandrel: () => mat("spandrel", { family: "pbr", base: [0.5, 0.5, 0.5], rough: 0.08, metal: 0 }),
  sash: () => mat("sash paint", { family: "pbr", base: [0.82, 0.82, 0.82], rough: 0.42, metal: 0 }),
  roomWall: () => mat("room wall", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.85, metal: 0 }),
  roomFloor: () => mat("room floor", { family: "pbr", base: [0.85, 0.85, 0.85], rough: 0.45, metal: 0 }),
  roomCeiling: () => mat("room ceiling", { family: "pbr", base: [0.82, 0.82, 0.82], rough: 0.9, metal: 0 }),
  behind: () => mat("behind", { family: "pbr", base: [0.12, 0.11, 0.1], rough: 0.9, metal: 0 }),
  // what glows where a lamp burns: it has its light in `lights`, so it is `lit`. emit in cd/m² (the shade of a lamp, a panel in a shop's ceiling)
  shade: () => mat("lamp shade", { family: "pbr", flags: ["lit", "thin", "nocast", "timed"], base: [0.8, 0.74, 0.62], rough: 0.8, metal: 0, emit: [900, 700, 430], p: [0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  // behind the panes (thin: light comes through, p[0] of it): curtains of linen or jacquard, sheers, roller shades, the slats of blinds. The pictures are grey with a mean of
  // 0.92 (linen) or 0.55 (jacquard); the vertex colour is the dye. x of their vertices: how far drawn in thousandths | the kind << 16 (DRESS)
  drape: () => mat("curtain linen", { family: "pbr", flags: ["thin"], color: pic("linen_c.webp"), detail: pic("linen_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 0.7, p: [0.28, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  heavy: () => mat("curtain jacquard", { family: "pbr", flags: ["thin"], color: pic("jacquard_c.webp"), detail: pic("jacquard_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 0.8, p: [0.08, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  sheer: () => mat("sheer", { family: "pbr", flags: ["thin"], color: pic("linen_c.webp"), detail: pic("linen_d.png"), base: [0.85, 0.85, 0.85], rough: 1, metal: 0, bump: 0.25, p: [0.7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  roller: () => mat("roller shade", { family: "pbr", flags: ["thin"], color: pic("linen_c.webp"), detail: pic("linen_d.png"), base: [0.85, 0.85, 0.85], rough: 0.95, metal: 0, bump: 0.35, p: [0.3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  slat: () => mat("blind slat", { family: "pbr", flags: ["thin"], base: [0.85, 0.85, 0.85], rough: 0.45, metal: 0, p: [0.04, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  panel: () => mat("ceiling panel", { family: "pbr", flags: ["lit", "nocast", "timed"], base: [0.8, 0.8, 0.8], rough: 0.5, metal: 0, emit: [2600, 2500, 2300] }),
};

// ------------------------------------------------------------------------------------------------ the generator's meshes, converted

type Gen = { name: string; vertexCount: number; attributes: Record<string, { data: ArrayLike<number>; size: number }>; index: Uint32Array; uses?: number[] };
const at = (k: string, m: Gen) => m.attributes[k]?.data as ArrayLike<number>;

/** Walls, trim, roofs: the triangles for the picture (not those that only the sun's maps had), each vertex once. */
function solid(out: Mesh, g: Gen, ox: number, oz: number) {
  const P = at("position", g), N = at("normal", g), U = at("fuv", g), T = at("ftint", g), D = at("fdat", g);
  const count = g.uses ? g.uses[1] : g.index.length, map = new Int32Array(g.vertexCount).fill(-1);
  const n = [0, 0, 0], p = [0, 0, 0], c = [0, 0, 0, 0];
  for (let t = 0; t < count; t += 3) {
    const v0 = g.index[t], l = D[v0 * 4], m = l >= FURNITURE ? M.furniture() : l >= METAL ? M.metal() : l < LAYERS.length ? layerMat(l) : M.metal();
    const vs = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      const v = g.index[t + k];
      if (map[v] < 0) {
        map[v] = out.verts;
        const lv = D[v * 4], size = lv < LAYERS.length ? LAYERS[lv].size : 0;
        p[0] = P[v * 3] + ox - ORIGIN[0]; p[1] = P[v * 3 + 1] - ORIGIN[1]; p[2] = P[v * 3 + 2] + oz - ORIGIN[2];
        const nx = N[v * 4] / 127, ny = N[v * 4 + 1] / 127, nz = N[v * 4 + 2] / 127, nl = Math.hypot(nx, ny, nz) || 1;
        n[0] = nx / nl; n[1] = ny / nl; n[2] = nz / nl;
        c[0] = T[v * 4]; c[1] = T[v * 4 + 1]; c[2] = T[v * 4 + 2]; c[3] = D[v * 4 + 3];
        out.vert(p, n, size > 0 ? U[v * 2] / size : U[v * 2], size > 0 ? U[v * 2 + 1] / size : U[v * 2 + 1], c, D[v * 4] | (D[v * 4 + 1] << 8) | (D[v * 4 + 2] << 16) | (D[v * 4 + 3] << 24));
      }
      vs[k] = map[v];
    }
    out.tri(vs[0], vs[1], vs[2], m);
  }
}

const flips = [0, 0];
let probe: number[][] | null = null;
const inRing = (r: number[], x: number, z: number) => { let o = false; for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2) if (r[i + 1] > z !== r[j + 1] > z && x < ((r[j] - r[i]) * (z - r[i + 1])) / (r[j + 1] - r[i + 1]) + r[i]) o = !o; return o; };
const fh = (n: number) => { const s = Math.sin(n * 91.3458) * 47453.5453; return s - Math.floor(s); };
const lin = (c: number) => (c / 255) ** 2.2, srgb = (v: number) => Math.round(Math.min(1, Math.max(0, v)) ** (1 / 2.2) * 255);

/** Paint of a room's walls, its floor and ceiling: what one sees through a window. */
const PAINT = [[0.78, 0.75, 0.68], [0.8, 0.79, 0.75], [0.7, 0.66, 0.58], [0.62, 0.66, 0.62], [0.72, 0.62, 0.52], [0.55, 0.6, 0.66], [0.82, 0.8, 0.74], [0.66, 0.58, 0.5]];
const FLOOR = [[0.32, 0.2, 0.12], [0.42, 0.3, 0.18], [0.22, 0.15, 0.1], [0.35, 0.33, 0.3], [0.5, 0.42, 0.3]];

/**
 * A wall with windows (Sink.window): the pattern of cells the shader drew, as geometry. Corners a .. a+3: lower left, upper left, upper right, lower right.
 * `fine`: rooms and sashes (rings A and B); without, a pane and a dark wall behind it.
 */
function windows(out: Mesh, g: Gen, ox: number, oz: number, fine: boolean, own: boolean, seen: Shops, foot: Foot, far = false) {
  const P = at("position", g), N = at("normal", g), U = at("fuv", g), T = at("ftint", g), D = at("fdat", g), TR = at("ftrim", g), W = at("fwin", g), W2 = at("fwin2", g);
  for (let a = 0; a + 3 < g.vertexCount; a += 4) {
    const use = W2[a * 4 + 3];
    if (use === USE.spill) continue;
    const corner = (v: number) => [P[v * 3] + ox - ORIGIN[0], P[v * 3 + 1] - ORIGIN[1], P[v * 3 + 2] + oz - ORIGIN[2]];
    const c0 = corner(a), c1 = corner(a + 1), c3 = corner(a + 3);
    const U0 = U[a * 2], V0 = U[a * 2 + 1], U1 = U[(a + 3) * 2], V1 = U[(a + 1) * 2 + 1];
    if (!(U1 - U0 > 1e-4 && V1 - V0 > 1e-4)) continue;
    const su = Math.hypot(c3[0] - c0[0], c3[2] - c0[2]) / (U1 - U0), sv = (c1[1] - c0[1]) / (V1 - V0);
    const t = [(c3[0] - c0[0]) / (su * (U1 - U0)), 0, (c3[2] - c0[2]) / (su * (U1 - U0))];
    // outwards as Frame has it (sink.ts): the corners run clockwise as seen from the street
    const n = [t[2], 0, -t[0]];
    if (N[a * 4] * n[0] + N[a * 4 + 2] * n[2] < 0) flips[own ? 1 : 0]++;
    /** A point of the pattern (u, v) at depth w towards the street. */
    const pt = (u: number, v: number, w: number) => [c0[0] + t[0] * (u - U0) * su + n[0] * w, c0[1] + (v - V0) * sv, c0[2] + t[2] * (u - U0) * su + n[2] * w];
    const kb = D[a * 4 + 3], k = kb & 15, sparse = (kb & 32) !== 0, bare = (kb & 64) !== 0, seed = D[a * 4 + 1], layer = own ? 2 : D[a * 4];
    const shop = use === USE.shop, curtain = k === SASH.curtain;
    let cw = W[a * 4] * 0.05, ch = W[a * 4 + 1] * 0.025;
    const ow = W[a * 4 + 2] * 0.025, oh = W[a * 4 + 3] * 0.025, sill = W2[a * 4] * 0.025;
    const cas = shop ? 0 : W2[a * 4 + 1] * 0.005, rev = shop ? 0 : W2[a * 4 + 2] * 0.005;
    if (cw < 0.05) cw = U1 - U0;
    if (ch < 0.05) ch = V1 - V0;
    const tint = [T[a * 4], T[a * 4 + 1], T[a * 4 + 2], D[a * 4 + 3] || 40], trimC = [TR[a * 4] * 0.75, TR[a * 4 + 1] * 0.75, TR[a * 4 + 2] * 0.75, 40].map(Math.round);
    const sashC = SASH_COLORS[(own ? 0 : TR[a * 4 + 3]) % SASH_COLORS.length].concat(30);
    const wallMat = curtain ? M.spandrel() : layerMat(Math.min(layer, LAYERS.length - 1)), wallX = layer | (seed << 8);
    const size = !curtain && layer < LAYERS.length ? LAYERS[layer].size || 1 : 1;
    /** A flat rectangle of the pattern at depth w, facing out. */
    const flat = (u0: number, u1: number, v0: number, v1: number, w: number, c: ArrayLike<number>, m: number, x: number, s: number) =>
      out.quad([pt(u0, v0, w), pt(u0, v1, w), pt(u1, v1, w), pt(u1, v0, w)], n, [u0 * su / s, v0 * sv / s, u0 * su / s, v1 * sv / s, u1 * su / s, v1 * sv / s, u1 * su / s, v0 * sv / s], c, x, m);
    /** A box standing out of the pattern between w0 and w1 (w1 nearer the street): its front and four sides. */
    const box = (u0: number, u1: number, v0: number, v1: number, w0: number, w1: number, c: ArrayLike<number>, m: number) => {
      flat(u0, u1, v0, v1, w1, c, m, 0, 1);
      const up = [0, 1, 0], dn = [0, -1, 0], lt = [-t[0], 0, -t[2]], rt = t;
      out.quad([pt(u0, v1, w0), pt(u0, v1, w1), pt(u1, v1, w1), pt(u1, v1, w0)], up, [0, 0, 0, 1, 1, 1, 1, 0], c, 0, m);
      out.quad([pt(u0, v0, w1), pt(u0, v0, w0), pt(u1, v0, w0), pt(u1, v0, w1)], dn, [0, 0, 0, 1, 1, 1, 1, 0], c, 0, m);
      out.quad([pt(u0, v0, w0), pt(u0, v0, w1), pt(u0, v1, w1), pt(u0, v1, w0)], lt, [0, 0, 0, 1, 1, 1, 1, 0], c, 0, m);
      out.quad([pt(u1, v0, w1), pt(u1, v0, w0), pt(u1, v1, w0), pt(u1, v1, w1)], rt, [0, 0, 0, 1, 1, 1, 1, 0], c, 0, m);
    };
    if (far) {
      // far away (ring D) one sheet: the wall, darker by the share of glass in it
      const share = curtain ? 0.9 : Math.min(1, (ow * oh) / Math.max(cw * ch, 1e-3)) * (sparse ? 0.78 : 1), k2 = 1 - 0.75 * share;
      flat(U0, U1, V0, V1, 0, [Math.round(tint[0] * k2), Math.round(tint[1] * k2), Math.round(tint[2] * k2), tint[3]], wallMat, wallX, size);
      continue;
    }
    // the openings, cell by cell
    const ops: number[][] = [];
    if (shop && bare) ops.push([U0, U1, V0, V1, 0]);
    else for (let i = Math.floor(U0 / cw); i * cw < U1 - 1e-4; i++) for (let j = Math.floor(V0 / ch); j * ch < V1 - 1e-4; j++) {
      if (sparse && fh(i * 12.9898 + j * 78.233 + seed * 0.37) < 0.22) continue;
      const x0 = Math.max(U0, i * cw + (cw - ow) / 2), x1 = Math.min(U1, i * cw + (cw + ow) / 2), y0 = Math.max(V0, j * ch + sill), y1 = Math.min(V1, j * ch + sill + oh);
      if (x1 - x0 > 0.08 && y1 - y0 > 0.08) ops.push([x0, x1, y0, y1, fh(i * 3.7 + j * 11.3 + seed * 1.31)]);
    }
    // the wall around them, in bands
    const ys = [...new Set([V0, V1, ...ops.flatMap((o) => [o[2], o[3]])])].sort((p, q) => p - q), xs = [...new Set([U0, U1, ...ops.flatMap((o) => [o[0], o[1]])])].sort((p, q) => p - q);
    for (let j = 0; j + 1 < ys.length; j++) {
      const ym = (ys[j] + ys[j + 1]) / 2;
      let run = -1;
      for (let i = 0; i + 1 < xs.length; i++) {
        const xm = (xs[i] + xs[i + 1]) / 2, hole = ops.some((o) => xm > o[0] && xm < o[1] && ym > o[2] && ym < o[3]);
        if (!hole && run < 0) run = i;
        if ((hole || i + 2 === xs.length) && run >= 0) { const e = hole ? i : i + 1; flat(xs[run], xs[e], ys[j], ys[j + 1], 0, tint, wallMat, wallX, size); run = -1; }
      }
    }
    for (const [x0, x1, y0, y1, hh] of ops) {
      const R = rev > 0 ? rev : shop ? 0.02 : 0.05;
      // casing: a flat frame standing 2.5 cm out
      if (cas > 0 && !curtain && !fine) {
        // from 120 m on a band on the wall is enough
        const m = layerMat(3);
        flat(x0 - cas, x0, y0 - cas * 0.8, y1 + cas * 1.5, 0.012, trimC, m, 0, 1); flat(x1, x1 + cas, y0 - cas * 0.8, y1 + cas * 1.5, 0.012, trimC, m, 0, 1);
        flat(x0, x1, y0 - cas * 0.8, y0, 0.012, trimC, m, 0, 1); flat(x0, x1, y1, y1 + cas * 1.5, 0.012, trimC, m, 0, 1);
      } else if (cas > 0 && !curtain) {
        const m = layerMat(3);
        box(x0 - cas, x0, y0 - cas * 0.8, y1 + cas * 1.5, 0, 0.025, trimC, m); box(x1, x1 + cas, y0 - cas * 0.8, y1 + cas * 1.5, 0, 0.025, trimC, m);
        box(x0, x1, y0 - cas * 0.8, y0, 0, 0.025, trimC, m); box(x0, x1, y1, y1 + cas * 1.5, 0, 0.025, trimC, m);
      }
      if (!fine) {
        flat(x0, x1, y0, y1, -0.06, [255, 255, 255, 255], M.glass(), 0, 1);
        flat(x0 - 0.3, x1 + 0.3, y0 - 0.3, y1 + 0.3, -1.3, [255, 255, 255, 255], M.behind(), 0, 1);
        continue;
      }
      // reveal: the sides of the hole, to the pane
      const rc = cas > 0 ? trimC : tint, rm = cas > 0 ? layerMat(3) : wallMat;
      out.quad([pt(x0, y0, 0), pt(x0, y0, -R), pt(x0, y1, -R), pt(x0, y1, 0)], t, [0, 0, R, 0, R, (y1 - y0), 0, (y1 - y0)], rc, wallX, rm);
      out.quad([pt(x1, y0, -R), pt(x1, y0, 0), pt(x1, y1, 0), pt(x1, y1, -R)], [-t[0], 0, -t[2]], [0, 0, R, 0, R, (y1 - y0), 0, (y1 - y0)], rc, wallX, rm);
      out.quad([pt(x0, y1, 0), pt(x0, y1, -R), pt(x1, y1, -R), pt(x1, y1, 0)], [0, -1, 0], [0, 0, R, 0, R, (x1 - x0), 0, (x1 - x0)], rc, wallX, rm);
      out.quad([pt(x0, y0, -R), pt(x0, y0, 0), pt(x1, y0, 0), pt(x1, y0, -R)], [0, 1, 0], [0, 0, R, 0, R, (x1 - x0), 0, (x1 - x0)], rc, wallX, rm);
      // the pane
      flat(x0, x1, y0, y1, -R, [255, 255, 255, 255], M.glass(), 0, 1);
      // sash and bars in front of it, unless the generator made them (BARE) or it is a shop or curtain wall
      if (fine && !bare && !shop && !curtain) {
        const S = SASH_TABLE[k] ?? SASH_TABLE[0], fw = Math.min(S[5], (x1 - x0) / 4, (y1 - y0) / 4), mw = S[6], split = S[4], d0 = -R, d1 = -R + 0.045, sm = M.sash();
        box(x0, x1, y0, y0 + fw, d0, d1, sashC, sm); box(x0, x1, y1 - fw, y1, d0, d1, sashC, sm);
        box(x0, x0 + fw, y0 + fw, y1 - fw, d0, d1, sashC, sm); box(x1 - fw, x1, y0 + fw, y1 - fw, d0, d1, sashC, sm);
        const ym = split > 0 && split < 1 ? y0 + (y1 - y0) * split : -1;
        if (ym > 0) box(x0 + fw, x1 - fw, ym - fw / 2, ym + fw / 2, d0, d1 + 0.01, sashC, sm);
        const bars = (cols: number, rows: number, b0: number, b1: number) => {
          for (let q = 1; q < cols; q++) { const u = x0 + fw + ((x1 - x0 - 2 * fw) * q) / cols; box(u - mw / 2, u + mw / 2, b0, b1, d0, d0 + 0.03, sashC, sm); }
          for (let q = 1; q < rows; q++) { const v = b0 + ((b1 - b0) * q) / rows; box(x0 + fw, x1 - fw, v - mw / 2, v + mw / 2, d0, d0 + 0.03, sashC, sm); }
        };
        if (ym > 0) { bars(S[0], S[1], ym + fw / 2, y1 - fw); bars(S[2], S[3], y0 + fw, ym - fw / 2); } else bars(S[0], S[1], y0 + fw, y1 - fw);
      }
      // behind it: a room
      const i = Math.floor(((x0 + x1) / 2) / cw), j = Math.floor(((y0 + y1) / 2) / ch);
      let ry0 = Math.min(j * ch + 0.02, y0 - 0.02), ry1 = Math.max(j * ch + ch - 0.32, y1 + 0.05);
      const off = (W2[a * 4 + 1] - 128) * 0.1, wide = W2[a * 4 + 2] * 0.1, together = shop && wide >= x1 - x0 - 0.05 && Math.abs(off) <= wide / 2 + 0.05;
      if (shop) { ry0 = y0 - (bare ? 0.05 : 0.6); ry1 = Math.max(y1 + 0.4, y0 + 3.2); }
      const C = pt((x0 + x1) / 2, (y0 + y1) / 2, -R), b0 = pt(x0, ry0, -R), b1 = pt(x1, ry0, -R);
      const look = { paint: PAINT[Math.floor(fh(seed + hh * 7) * PAINT.length)], floor: FLOOR[Math.floor(fh(seed * 2.1 + hh) * FLOOR.length)], depth: (shop ? 4.5 : 3) + 2 * hh, y0: pt(x0, ry0, 0)[1], y1: pt(x0, ry1, 0)[1], use, key: seed * 7.13 + hh * 131.7 + j * 3.1, house: seed, storey: j };
      if (foot.inside(C[0] - n[0] * 0.3, C[2] - n[2] * 0.3) && !own) {
        // a window in a wall: the room square to it, as wide as its cell (or the shop), as deep as the house lets it be
        const lo = together ? (x0 + x1) / 2 - off - wide / 2 : Math.max(i * cw, x0 - 1.2), hi = together ? lo + wide : Math.min((i + 1) * cw, x1 + 1.2);
        // the panes of one shop share its room: the first of them makes it (or finds that none fits), the others look it up
        const s0 = pt(lo, 0, 0), was = together ? seen.find((q) => Math.abs(q.x - s0[0]) < 0.4 && Math.abs(q.z - s0[2]) < 0.4 && Math.abs(q.wide - wide) < 0.3 && Math.abs(q.y0 - look.y0) < 0.3) : undefined;
        if (was?.room) continue;
        const o = pt((x0 + x1) / 2, 0, -R), hw = (x1 - x0) / 2;
        const got = was ? null : room(out, foot, [o[0], o[2]], t, n, lo - (x0 + x1) / 2 + 0.03, hi - (x0 + x1) / 2 - 0.03, -0.12, look, probe, -hw, hw, [pt(x0, y0, 0)[1], pt(x0, y1, 0)[1]]), made = !!got;
        if (together && !was) seen.push({ x: s0[0], z: s0[2], wide, y0: look.y0, room: made });
        // what hangs behind it
        const Pw = (q: number, y: number, w: number) => [o[0] + t[0] * q + n[0] * w, y, o[2] + t[2] * q + n[2] * w];
        if (!shop) dress(out, Pw, t, n, hw, pt(x0, y0, 0)[1], pt(x0, y1, 0)[1], got, use, seed, j, hh);
        if (made) continue;
        if (!was) roomsLeft++;
        dark(out, [pt(x0, y0, -R), pt(x0, y1, -R), pt(x1, y1, -R), pt(x1, y0, -R)], n);
      } else {
        // a bay, or a shop pane at an angle: the room stands square to the outer wall nearest to it, and the bay's floor and ceiling close the space in front of that wall
        const e = foot.nearest(C[0], C[2]);
        bays.push({ pane: [pt(x0, y0, -R), pt(x0, y1, -R), pt(x1, y1, -R), pt(x1, y0, -R)], n, e, a: [b0, b1].map((p) => (p[0] - e.o[0]) * e.t[0] + (p[2] - e.o[1]) * e.t[2]), d: [b0, b1].map((p) => (p[0] - e.o[0]) * e.n[0] + (p[2] - e.o[1]) * e.n[2]), look,
          shop: together ? { mid: (C[0] - e.o[0]) * e.t[0] + (C[2] - e.o[1]) * e.t[2] - off, wide } : null });
      }
    }
  }
}

type Edge = { o: number[]; t: number[]; n: number[]; k: number };
type Shops = { x: number; z: number; wide: number; y0: number; room: boolean }[];
type Look = { paint: number[]; floor: number[]; depth: number; y0: number; y1: number; use: number; key: number; house: number; storey: number };
const bays: { pane: number[][]; n: number[]; e: Edge; a: number[]; d: number[]; look: Look; shop: { mid: number; wide: number } | null }[] = [];

/** Where no room fits behind a pane: a dark wall 0.6 m behind it, closed at the sides, all within the pane's own outline. Corners lower left, upper left, upper right, lower right. */
function dark(out: Mesh, c: number[][], n: number[]) {
  const b = c.map((p) => [p[0] - n[0] * 0.6, p[1], p[2] - n[2] * 0.6]), col = [255, 255, 255, 255], m = M.behind(), uv = [0, 0, 0, 1, 1, 1, 1, 0];
  const t = [c[3][0] - c[0][0], 0, c[3][2] - c[0][2]], l = Math.hypot(t[0], t[2]) || 1, tt = [t[0] / l, 0, t[2] / l];
  out.quad(b, n, uv, col, 0, m);
  out.quad([c[0], b[0], b[1], c[1]], tt, uv, col, 0, m);
  out.quad([b[3], c[3], c[2], b[2]], [-tt[0], 0, -tt[2]], uv, col, 0, m);
  out.quad([c[0], c[3], b[3], b[0]], [0, 1, 0], uv, col, 0, m);
  out.quad([b[1], b[2], c[2], c[1]], [0, -1, 0], uv, col, 0, m);
  darks++;
}
let darks = 0;

/**
 * What hangs behind a pane: per household (a house and floor) a way of dressing its windows, per window how far it is drawn. A frame for the pane: P(a, y, w) with a along the wall
 * from the pane's middle, y the scene's height, w towards the street from the pane (negative: indoors); `half` its half width, yb and yt its bottom and top. `room`: floor and
 * ceiling, from and to along the wall, of the room behind; null where there is none (a dark wall at 0.6 m) and for a bay's panes: then only what hangs right behind the glass.
 */
const DRESS = { none: 0, sheer: 1, roller: 2, venetian: 3, curtains: 4, curtainsSheer: 5, heavy: 6 };
// dyes, linear reflectance before the pictures: linen and cotton, greys, sand, slate blue, sage, oxblood, ochre, charcoal, white
const DYES = [[0.78, 0.74, 0.66], [0.62, 0.6, 0.56], [0.5, 0.52, 0.5], [0.58, 0.5, 0.4], [0.33, 0.39, 0.48], [0.42, 0.47, 0.39], [0.36, 0.14, 0.12], [0.6, 0.47, 0.2], [0.24, 0.23, 0.22], [0.83, 0.82, 0.79]];
const SHADES = [[0.84, 0.82, 0.76], [0.78, 0.73, 0.62], [0.7, 0.7, 0.68], [0.58, 0.55, 0.5], [0.86, 0.85, 0.83], [0.32, 0.31, 0.3]];
const SLATS = [[0.84, 0.84, 0.82], [0.62, 0.63, 0.64], [0.42, 0.29, 0.18], [0.8, 0.77, 0.7]];
/** A dye as a vertex colour: the picture (mean 0.92) and the base (0.85) make about 0.78 of it. */
const dye = (c: number[]) => [...c.map((v) => srgb(Math.min(1, v / 0.78))), 255];
const dressed = [0, 0, 0, 0, 0, 0, 0];
let ringNow = "A";
function dress(out: Mesh, P: (a: number, y: number, w: number) => number[], t: number[], n: number[], half: number, yb: number, yt: number, room: number[] | null, use: number, house: number, floor: number, h: number, hide = !room) {
  if (use === USE.shop || use === USE.service || use === USE.church || use === USE.lobby || yt - yb < 0.3) return;
  const office = use === USE.office, hotel = use === USE.hotel, hh = fh(house * 0.731 + 0.17), fl = fh(house * 1.7 + floor * 3.3 + 0.41), fine = ringNow === "A";
  let kind: number;
  // one household, one way: offices the same blinds on every floor, flats per floor
  if (office) kind = hh < 0.35 ? DRESS.none : fine && hh < 0.7 ? DRESS.venetian : DRESS.roller;
  else if (hotel) kind = hh < 0.5 ? DRESS.heavy : DRESS.curtainsSheer;
  else kind = fl < 0.14 ? DRESS.none : fl < 0.3 ? DRESS.sheer : fl < 0.55 ? DRESS.roller : fl < 0.66 ? (fine ? DRESS.venetian : DRESS.roller) : fl < 0.84 ? DRESS.curtains : DRESS.curtainsSheer;
  // without a room (or in a bay) only what hangs right behind the glass; where it hides a dark wall, drawn far
  if (!room) kind = kind === DRESS.venetian ? DRESS.venetian : kind === DRESS.none && !hide ? DRESS.none : kind === DRESS.sheer || kind === DRESS.none ? DRESS.sheer : DRESS.roller;
  const drawn = hide ? 0.8 + 0.2 * h : kind === DRESS.heavy ? 0.3 + 0.7 * h : 0.05 + 0.9 * h * h;
  const x = (Math.round(drawn * 1000) | (kind << 16)) >>> 0;
  dressed[kind]++;
  if (kind === DRESS.none) return;
  const lo = room ? Math.max(room[2] + 0.03, -half - 0.16) : -half + 0.005, hi = room ? Math.min(room[3] - 0.03, half + 0.16) : half - 0.005;
  const bar = (a0: number, a1: number, y0: number, y1: number, w0: number, w1: number, c: number[], m: number) => {
    out.quad([P(a0, y0, w1), P(a0, y1, w1), P(a1, y1, w1), P(a1, y0, w1)], n, [0, 0, 0, 1, 1, 1, 1, 0], c, x, m);
    out.quad([P(a0, y1, w0), P(a0, y1, w1), P(a1, y1, w1), P(a1, y1, w0)], [0, 1, 0], [0, 0, 0, 1, 1, 1, 1, 0], c, x, m);
    out.quad([P(a0, y0, w1), P(a0, y0, w0), P(a1, y0, w0), P(a1, y0, w1)], [0, -1, 0], [0, 0, 0, 1, 1, 1, 1, 0], c, x, m);
  };
  const H = yt - yb;
  if (kind === DRESS.roller) {
    // a roller shade in the opening, 4.5 cm behind the glass: pulled down by `drawn`, a bar at its hem, the roll in its case at the top
    const c = dye(SHADES[Math.floor(fh(house * 3.1 + (office ? 0 : fl * 7)) * SHADES.length)]), yh = yt - 0.06 - (H - 0.06) * drawn, a0 = -half + 0.01, a1 = half - 0.01;
    out.quad([P(a0, yh, -0.045), P(a0, yt - 0.03, -0.045), P(a1, yt - 0.03, -0.045), P(a1, yh, -0.045)], n, [a0 / 0.27, (yt - yh) / 0.27, a0 / 0.27, 0.1, a1 / 0.27, 0.1, a1 / 0.27, (yt - yh) / 0.27], c, x, M.roller());
    bar(a0, a1, yh - 0.018, yh, -0.055, -0.04, dye([0.7, 0.7, 0.7]), M.metal());
    bar(-half + 0.005, half - 0.005, yt - 0.06, yt - 0.005, -0.08, -0.03, c, M.slat());
    return;
  }
  if (kind === DRESS.venetian) {
    // slats 5 cm wide every 4.5 cm, turned as the household likes, from the head rail down by `drawn`; those drawn up lie stacked under the head
    const c = dye(SLATS[Math.floor(fh(house * 5.3) * SLATS.length)]), tilt = office ? 0.35 : 0.15 + 1.1 * fh(house * 2.9 + fl), cs = Math.cos(tilt) * 0.025, sn = Math.sin(tilt) * 0.025, m = M.slat();
    const top = yt - 0.05, low = top - (H - 0.08) * drawn, wc = -0.06, nrm = [n[0] * Math.sin(tilt), Math.cos(tilt), n[2] * Math.sin(tilt)], a0 = -half + 0.012, a1 = half - 0.012;
    bar(-half + 0.005, half - 0.005, top, yt - 0.005, -0.09, -0.03, c, m);
    for (let y = top - 0.03; y > low; y -= 0.045) out.quad([P(a0, y + sn, wc - cs), P(a0, y - sn, wc + cs), P(a1, y - sn, wc + cs), P(a1, y + sn, wc - cs)], nrm, [0, 0, 0, 1, 1, 1, 1, 0], c, x, m);
    if (drawn < 0.97) bar(a0, a1, top - 0.02 - 0.12 * (1 - drawn), top, -0.085, -0.035, c, m);
    bar(a0, a1, low - 0.02, low, -0.085, -0.035, c, m);
    return;
  }
  if (kind === DRESS.sheer || kind === DRESS.curtainsSheer) {
    // a sheer over the whole opening, gathered a little, from the rod to under the sill
    const yr = room ? Math.min(yt + 0.1, room[1] - 0.05) : yt - 0.01, y0 = room ? Math.max(yb - 0.08, room[0] + 0.02) : yb + 0.01, w = room ? -0.14 : -0.04;
    pleats(out, P, n, t, room ? lo : -half + 0.01, room ? hi : half - 0.01, y0, yr, w, 0.022, fine ? 0.2 : 0.32, dye([0.86, 0.85, 0.82]), M.sheer(), x, yt);
    if (kind === DRESS.sheer) return;
  }
  // two curtains on a rod above the opening: each from its end of the rod in towards the middle, the further the less they are drawn open; to the floor or the sill
  const heavy = kind === DRESS.heavy, c = dye(DYES[Math.floor(fh(house * 4.7 + fl * 3) * DYES.length)]), m = heavy ? M.heavy() : M.drape();
  const yr = Math.min(yt + 0.14, room![1] - 0.04), toFloor = heavy || fh(house * 6.1 + fl) < 0.6, y0 = toFloor ? room![0] + 0.015 : Math.max(room![0] + 0.02, yb - 0.1);
  const open = 1 - drawn, reach = (hi - lo) / 2, each = Math.min(reach, 0.14 + (reach - 0.14) * drawn);
  bar(lo - 0.02, hi + 0.02, yr + 0.01, yr + 0.035, -0.2, -0.175, dye([0.5, 0.48, 0.45]), M.metal());
  pleats(out, P, n, t, lo, lo + each, y0, yr, -0.19, 0.03 + 0.03 * open, fine ? 0.13 : 0.2, c, m, x, yt);
  pleats(out, P, n, t, hi - each, hi, y0, yr, -0.19, 0.03 + 0.03 * open, fine ? 0.13 : 0.2, c, m, x, yt);
}

/** A gathered sheet of cloth: folds across it from a0 to a1, `deep` from front to back, `fold` apart, hanging from yr to y0 at depth w. uv in units of the linen picture. */
function pleats(out: Mesh, P: (a: number, y: number, w: number) => number[], n: number[], t: number[], a0: number, a1: number, y0: number, yr: number, w: number, deep: number, fold: number, c: number[], m: number, x: number, yt: number) {
  const q = Math.max(2, Math.round((a1 - a0) / (fold / 2))), v = out.verts;
  let along = 0;
  for (let i = 0; i <= q; i++) {
    const a = a0 + ((a1 - a0) * i) / q, d = (i % 2 ? 1 : -1) * deep * 0.5, s = i === 0 || i === q ? 0 : i % 2 ? -1 : 1;
    if (i) along += Math.hypot((a1 - a0) / q, deep);
    const nn = [n[0] + t[0] * s * 0.6, 0, n[2] + t[2] * s * 0.6], l = Math.hypot(nn[0], nn[2]);
    for (const y of [y0, yr]) out.vert(P(a, y, w + d), [nn[0] / l, 0, nn[2] / l], along / 0.27, (yt - y) / 0.27, c, x);
  }
  for (let i = 0; i < q; i++) { const p = v + i * 2; out.tri(p, p + 1, p + 3, m); out.tri(p, p + 3, p + 2, m); }
}

/** The footprint of a house in the scene's coordinates: is a point inside, and the outer wall nearest to a point (o, along t, outwards n). */
class Foot {
  rings: number[][];
  holes: number[][][];
  ys: number[][];
  constructor(b: Building | null, ox: number, oz: number) {
    const mv = (r: number[]) => r.map((v, k) => v + (k % 2 ? oz - ORIGIN[2] : ox - ORIGIN[0]));
    this.rings = b ? b.parts.map((p) => mv(p.ring)) : []; this.holes = b ? b.parts.map((p) => (p.holes ?? []).map(mv)) : []; this.ys = b ? b.parts.map((p) => [p.y0, p.y1]) : [];
  }
  /** The parts of the house a point stands in. */
  parts(x: number, z: number) { const r: number[] = []; this.rings.forEach((g, i) => { if (inRing(g, x, z) && !this.holes[i].some((h) => inRing(h, x, z))) r.push(i); }); return r; }
  inside(x: number, z: number) { return this.rings.some((r, i) => inRing(r, x, z) && !this.holes[i].some((h) => inRing(h, x, z))); }
  /** Inside, or in a crack between two parts of the house up to 3 cm wide (their shared walls do not meet exactly): inside 3 cm to both sides along x or along z. */
  solid(x: number, z: number, d = 0.03) { return this.inside(x, z) || (this.inside(x - d, z) && this.inside(x + d, z)) || (this.inside(x, z - d) && this.inside(x, z + d)); }
  nearest(x: number, z: number, skip = -1): Edge {
    let best = Infinity, e: Edge = { o: [x, z], t: [1, 0, 0], n: [0, 0, -1], k: -1 }, k = 0;
    for (const r of this.rings) for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2, k++) {
      const ax = r[j], az = r[j + 1], dx = r[i] - ax, dz = r[i + 1] - az, l = Math.hypot(dx, dz);
      if (l < 0.3 || k === skip) continue;
      const s = Math.max(0, Math.min(1, ((x - ax) * dx + (z - az) * dz) / (l * l))), d = Math.hypot(ax + dx * s - x, az + dz * s - z);
      if (d < best) {
        best = d; const tx = dx / l, tz = dz / l, mx = ax + dx / 2, mz = az + dz / 2;
        // outwards: the side of the edge that is not inside
        const out = this.inside(mx + tz * 0.05, mz - tx * 0.05) ? -1 : 1;
        e = { o: [ax, az], t: [tx, 0, tz], n: [tz * out, 0, -tx * out], k };
      }
    }
    return e;
  }
  /** How far one can go from (x, z) along -n before leaving the house (from where one first is inside), at most `most`. */
  reach(x: number, z: number, n: number[], most: number) {
    let was = false;
    for (let s = 0.1; s <= most; s += 0.2) { const q = this.inside(x - n[0] * s, z - n[2] * s); if (q) was = true; else if (was) return s - 0.15; }
    return most;
  }
}

/**
 * A room behind a wall: the wall's frame (a point o on it, along t, outwards n), from a0 to a1 along it, from depth w0 inwards as deep as look says. It never leaves the outline of its
 * house: points every 5 cm along every side (and every 2 cm on it), on it and 8 cm further out (the thickness of a wall), are tested against the footprint; it gets shallower first
 * (down to 0.6 m), then narrower, down to the panes it is for (p0..p1 along t). Nor does it stand out of the top of a lower part of the house it reaches into (a bay, a back
 * wing): its ceiling comes down to 12 cm under the lowest roof over it, as long as that is above the top of its window (win: bottom and top of the panes). Returns the floor and
 * ceiling it got, or null when nothing fits: then whoever asked puts a dark wall behind the pane instead.
 */
function room(out: Mesh, foot: Foot, o: number[], t: number[], n: number[], a0: number, a1: number, w0: number, k: Look, probe: number[][] | null, p0 = a0, p1 = a1, win = [k.y0 + 0.3, k.y1 - 0.3]): number[] | null {
  // returns floor, ceiling, from and to along the wall, and the depth of the back wall
  const P = (a: number, y: number, w: number) => [o[0] + t[0] * a + n[0] * w, y, o[1] + t[2] * a + n[2] * w];
  const fits = (b0: number, b1: number, wb: number, step: number, ...insets: number[]) => {
    const am = (b0 + b1) / 2, na = Math.max(2, Math.ceil((b1 - b0) / step)), nw = Math.max(2, Math.ceil((w0 - wb) / step));
    // an inset > 0 moves the test point into the room, < 0 out of it: sideways on the sides, backwards on the back; the front side (w0) stands behind the pane, and is only tested a
    // hair inside the room
    const test = (a: number, w: number) => insets.every((i) => { const q = P(a + Math.sign(am - a) * i, 0, w === w0 ? w - 0.002 : w === wb ? w + i : w); return foot.solid(q[0], q[2]); });
    for (let i = 0; i <= na; i++) { const a = b0 + ((b1 - b0) * i) / na; if (!test(a, w0) || !test(a, wb)) return false; }
    for (let i = 1; i < nw; i++) { const w = w0 + ((wb - w0) * i) / nw; if (!test(b0, w) || !test(b1, w)) return false; }
    return true;
  };
  /** Floor and ceiling the room can have over b0..b1 to depth wb: under the lowest top (12 cm under it, or 3 cm over the window's head and 2 cm under the top where the window
   * reaches that high) and over the highest base of the parts any of it stands in. */
  const span = (b0: number, b1: number, wb: number) => {
    let lo = k.y0, hi = k.y1;
    const na = Math.max(2, Math.ceil((b1 - b0) / 0.25)), nw = Math.max(2, Math.ceil((w0 - wb) / 0.25));
    for (let i = 0; i <= na; i++) for (let j = 0; j <= nw; j++) {
      const q = P(b0 + 0.01 + ((b1 - b0 - 0.02) * i) / na, 0, w0 - 0.01 + ((wb - w0 + 0.02) * j) / nw);
      for (const p of foot.parts(q[0], q[2])) { hi = Math.min(hi, Math.max(foot.ys[p][1] - 0.12, Math.min(win[1] + 0.03, foot.ys[p][1] - 0.02))); lo = Math.max(lo, foot.ys[p][0]); }
    }
    return [lo, hi];
  };
  const depths: number[] = [];
  for (let d = k.depth; d > 0.6 + 1e-6; d -= 0.3) depths.push(d);
  depths.push(0.6);
  let depth = 0, y0 = k.y0, y1 = k.y1;
  out: for (const s of [1, 0.75, 0.5, 0.3, 0]) {
    const b0 = a0 + (p0 - 0.05 - a0) * (1 - s), b1 = a1 + (p1 + 0.05 - a1) * (1 - s);
    if (s < 1 && b1 - b0 > a1 - a0 - 0.05) continue;
    for (const d of depths) {
      if (!fits(b0, b1, w0 - d, 0.05, 0.002, -0.04, -0.08) || !fits(b0, b1, w0 - d, 0.02, 0.001)) continue;
      const [lo, hi] = span(b0, b1, w0 - d);
      if (hi < win[1] + 0.02 || lo > win[0] - 0.01 || hi - lo < 1.8) continue;
      depth = d; a0 = b0; a1 = b1; y0 = lo; y1 = hi;
      break out;
    }
  }
  if (!depth) return null;
  roomsMade++;
  if (y1 < k.y1 - 0.01) roomsLowered++;
  const w1 = w0 - depth;
  const pc = [...k.paint.map((v) => srgb(v / 0.85)), 255], fc = [...k.floor.map((v) => srgb(v / 0.85)), 255], cc = [245, 244, 240, 255];
  // the count that has to stay at nothing: a finer test than the one above, nearer to the walls, and no part under the room lower than its ceiling
  if (probe) {
    const [lo, hi] = span(a0, a1, w1);
    if (!fits(a0, a1, w1, 0.01, 0.0005) || hi < y1 - 0.11 || lo > y0 + 1e-6) { const q = P((a0 + a1) / 2, y0, w0 - depth / 2); probe.push([q[0] + ORIGIN[0], q[2] + ORIGIN[2], w0, depth, a1 - a0, 0, y0]); }
  }
  // back, sides, floor, ceiling, all facing into the room
  out.quad([P(a0, y0, w1), P(a1, y0, w1), P(a1, y1, w1), P(a0, y1, w1)], n, [0, 0, 1, 0, 1, 1, 0, 1], pc, 0, M.roomWall());
  out.quad([P(a0, y0, w0), P(a0, y0, w1), P(a0, y1, w1), P(a0, y1, w0)], t, [0, 0, 1, 0, 1, 1, 0, 1], pc, 0, M.roomWall());
  out.quad([P(a1, y0, w1), P(a1, y0, w0), P(a1, y1, w0), P(a1, y1, w1)], [-t[0], 0, -t[2]], [0, 0, 1, 0, 1, 1, 0, 1], pc, 0, M.roomWall());
  out.quad([P(a0, y0, w0), P(a1, y0, w0), P(a1, y0, w1), P(a0, y0, w1)], [0, 1, 0], [0, 0, 1, 0, 1, 1, 0, 1], fc, 0, M.roomFloor());
  out.quad([P(a0, y1, w1), P(a1, y1, w1), P(a1, y1, w0), P(a0, y1, w0)], [0, -1, 0], [0, 0, 1, 0, 1, 1, 0, 1], cc, 0, M.roomCeiling());
  lamps(out, P, a0, a1, w0, w1, { ...k, y0, y1 });
  return [y0, y1, a0, a1, w1];
}
let roomsMade = 0, roomsLeft = 0, roomsLowered = 0;
let quadsTurned = 0;

/**
 * The lamps that part items puts in shops (pendants, groups of lamps, lit counters, fridges): a shop room with 600 lm or more of them in it gets no ceiling panels from here; with
 * less (a lit counter, a fridge) it keeps its own. By squares of 4 m, in the scene's coordinates: position and lumens.
 */
const theirLamps = new Map<string, number[][]>();
{
  const f = join(PARTS, "items/part.json");
  if (existsSync(f)) for (const l of (JSON.parse(readFileSync(f, "utf8")).lights ?? []) as { pos: number[]; lumens: number }[]) {
    if (!(l.lumens > 0)) continue;
    const key = `${Math.floor(l.pos[0] / 4)},${Math.floor(l.pos[2] / 4)}`;
    theirLamps.set(key, [...(theirLamps.get(key) ?? []), [...l.pos, l.lumens]]);
  }
}
let shopsLitByItems = 0;
function litByItems(P: (a: number, y: number, w: number) => number[], a0: number, a1: number, w0: number, w1: number, y0: number, y1: number) {
  const o = P(0, 0, 0), t = [P(1, 0, 0)[0] - o[0], P(1, 0, 0)[2] - o[2]], n = [P(0, 0, 1)[0] - o[0], P(0, 0, 1)[2] - o[2]];
  const cs = [P(a0, 0, w0), P(a1, 0, w0), P(a0, 0, w1), P(a1, 0, w1)], x0 = Math.min(...cs.map((c) => c[0])), x1 = Math.max(...cs.map((c) => c[0])), z0 = Math.min(...cs.map((c) => c[2])), z1 = Math.max(...cs.map((c) => c[2]));
  let lm = 0;
  for (let i = Math.floor(x0 / 4); i <= Math.floor(x1 / 4); i++) for (let j = Math.floor(z0 / 4); j <= Math.floor(z1 / 4); j++) for (const p of theirLamps.get(`${i},${j}`) ?? []) {
    const a = (p[0] - o[0]) * t[0] + (p[2] - o[2]) * t[1], w = (p[0] - o[0]) * n[0] + (p[2] - o[2]) * n[1];
    if (a > a0 - 0.2 && a < a1 + 0.2 && w < w0 + 0.3 && w > w1 - 0.2 && p[1] > y0 && p[1] < y1 + 0.3) lm += p[3];
  }
  return lm >= 600;
}

/**
 * The lamps of a room, when it has any: in a flat a pendant under the ceiling with its shade, on from dusk until bedtime by household; in an office panels that burn through the working
 * day and, in some, late; in a shop panels in the ceiling while it is open. The light stands in `lights`, the shade or panel glows as `lit`.
 */
function lamps(out: Mesh, P: (a: number, y: number, w: number) => number[], a0: number, a1: number, w0: number, w1: number, k: Look) {
  if (!part || k.y1 - k.y0 < 2) return;
  const h = [fh(k.key), fh(k.key * 1.37 + 5.1), fh(k.key * 0.71 + 9.3), fh(k.key * 2.3 + 1.7)], am = (a0 + a1) / 2, wm = (w0 + w1) / 2;
  const office = k.use === USE.office || k.use === USE.lobby, shop = k.use === USE.shop, hotel = k.use === USE.hotel;
  if (!office && !shop && h[0] < 0.3) return;   // nobody lives here, or they are away
  if (k.use === USE.service || k.use === USE.church) return;
  const kelvin = Math.round((office || shop ? 3500 + 500 * h[1] : 2700 + 800 * h[1] * h[1]) / 50) * 50, r2 = (v: number) => Math.round(v * 100) / 100;
  const when: [number, number] = office ? (h[2] < 0.25 ? [7.5, 22 + 1.5 * h[3]] : [7 + h[3], 17.5 + 2 * h[2]]) : shop ? [8 + 2 * h[2], Math.min(23.9, 18 + 4 * h[3])] : [Math.max(16.5, 17.2 + 1.6 * h[2] - 0.6), Math.min(23.9, 21.5 + 2.8 * h[3] + (hotel ? 0.5 : 0))];
  const why = office ? "office" : shop ? "shop" : hotel ? "hotel room" : "flat", hours = (Math.round(r2(when[0]) * 100) | (Math.round(r2(when[1]) * 100) << 16)) >>> 0;
  if (shop && litByItems(P, a0, a1, w0, w1, k.y0, k.y1)) { shopsLitByItems++; return; }
  if (office || shop) {
    // panels in the ceiling, one for every three metres or so of the room's width
    const n = Math.max(1, Math.round((a1 - a0) / 3)), m = M.panel(), y = k.y1 - 0.01, s = 0.3;
    for (let q = 0; q < n; q++) {
      const a = a0 + ((a1 - a0) * (q + 0.5)) / n, c = P(a, y, wm), t = [P(1, 0, 0)[0] - P(0, 0, 0)[0], 0, P(1, 0, 0)[2] - P(0, 0, 0)[2]];
      out.quad([P(a - s, y, wm - s), P(a + s, y, wm - s), P(a + s, y, wm + s), P(a - s, y, wm + s)], [0, -1, 0], [0, 0, 1, 0, 1, 1, 0, 1], [255, 255, 255, 255], hours, m);
      part.light({ kind: "rect", pos: [c[0], y - 0.005, c[2]].map(r2), dir: [0, -1, 0], size: [0.6, 0.6], right: t.map(r2), lumens: Math.round(2600 + 1200 * h[(q + 1) % 4]), kelvin, when: when.map(r2), why });
    }
    return;
  }
  // a pendant: a shade open at both ends, the bulb in it, 0.45 m under the ceiling
  const c = P(am + (a1 - a0) * 0.1 * (h[3] - 0.5), k.y1 - 0.45, wm), R = 0.17 + 0.06 * h[2], H = 0.2, seg = 10, m = M.shade(), tone = [255, Math.round(236 - 30 * h[1]), Math.round(205 - 50 * h[1]), 255];
  const v = out.verts;
  for (let q = 0; q <= seg; q++) {
    const an = (q / seg) * Math.PI * 2, cx = Math.cos(an), cz = Math.sin(an);
    for (const [y, rr] of [[c[1] - H * 0.5, R], [c[1] + H * 0.5, R * 0.7]] as const) out.vert([c[0] + cx * rr, y, c[2] + cz * rr], [cx, 0.3, cz].map((x, i, a) => x / Math.hypot(a[0], a[1], a[2])), q / seg, y > c[1] ? 1 : 0, tone, hours);
  }
  for (let q = 0; q < seg; q++) { const p = v + q * 2; out.tri(p, p + 2, p + 3, m); out.tri(p, p + 3, p + 1, m); }
  part.light({ kind: "point", pos: c.map(r2), radius: 0.04, lumens: Math.round(1500 + 1500 * h[3]), kelvin, when: when.map(r2), why });
}

/** The bays and turned shop panes of one house: per outer wall and floor one room behind the wall, and the bay's floor and ceiling out to its panes. */
function bayRooms(out: Mesh, foot: Foot, probe: number[][] | null) {
  const groups = new Map<string, typeof bays>();
  for (const p of bays) { const key = `${p.e.k},${Math.round(p.look.y0 * 2)},${p.shop ? Math.round(p.shop.mid * 2) : "b"}`; groups.set(key, [...(groups.get(key) ?? []), p]); }
  for (const g of groups.values()) {
    const e = g[0].e, k = { ...g[0].look, y0: Math.min(...g.map((p) => p.look.y0)), y1: Math.max(...g.map((p) => p.look.y1)) };
    const sh = g[0].shop, lo = sh ? sh.mid - sh.wide / 2 : Math.min(...g.flatMap((p) => p.a)) - 0.25, hi = sh ? sh.mid + sh.wide / 2 : Math.max(...g.flatMap((p) => p.a)) + 0.25;
    // a shop's room begins behind its deepest pane: in front of them is the recess of its door, outdoors
    const win = [Math.min(...g.map((p) => p.pane[0][1])), Math.max(...g.map((p) => p.pane[1][1]))], w0 = sh ? Math.min(0, ...g.flatMap((p) => p.d)) - 0.12 : -0.02;
    // the room for all the panes; where that does not fit (a bay round a corner, a shop's front on a cut corner), for as many of them side by side as fit, the others dark
    const order = [...g].sort((p, q) => Math.min(...p.a) - Math.min(...q.a)), A0 = (p: (typeof g)[0]) => Math.min(...p.a), A1 = (p: (typeof g)[0]) => Math.max(...p.a);
    let got: number[] | null = null, keep = order;
    const ownRoom = new Set<(typeof g)[0]>();
    for (let len = order.length; len >= 1 && !got; len--) for (let i = 0; i + len <= order.length && !got; i++) {
      const sub = order.slice(i, i + len), all = len === order.length, b0 = all ? lo : A0(sub[0]) - 0.25, b1 = all ? hi : A1(sub[len - 1]) + 0.25;
      got = room(out, foot, e.o, e.t, e.n, b0 + 0.03, b1 - 0.03, w0, k, probe, A0(sub[0]), A1(sub[len - 1]), win);
      if (got) keep = sub;
    }
    // a pane left over (the slanted one of a bay on a corner): a room of its own against the other wall it faces, else dark
    for (const p of g) {
      if (got && keep.includes(p)) continue;
      const C = [(p.pane[0][0] + p.pane[2][0]) / 2, (p.pane[0][2] + p.pane[2][2]) / 2], e2 = foot.nearest(C[0], C[1], e.k);
      const along = (q: number[]) => (q[0] - e2.o[0]) * e2.t[0] + (q[2] - e2.o[1]) * e2.t[2], a2 = [along(p.pane[0]), along(p.pane[3])].sort((u, v) => u - v);
      const own = e2.k >= 0 && e2.n[0] * p.n[0] + e2.n[2] * p.n[2] > 0.2 &&
        room(out, foot, e2.o, e2.t, e2.n, a2[0] - 0.22, a2[1] + 0.22, sh ? Math.min(0, ...[p.pane[0], p.pane[3]].map((q) => (q[0] - e2.o[0]) * e2.n[0] + (q[2] - e2.o[1]) * e2.n[2])) - 0.12 : -0.02, k, probe, a2[0], a2[1], win);
      if (own) { ownRoom.add(p); continue; }
      if (!got) { roomsLeft++; got = null; }
      dark(out, p.pane, p.n);
    }
    const ok = !!got && keep.length === g.length;
    // what hangs behind the panes of a bay: right behind the glass, one for each column of panes (a sash's upper and lower glass are one column)
    const cols = new Map<string, { ll: number[]; lr: number[]; yb: number; yt: number; n: number[]; hide: boolean; h: number }>();
    for (const p of g) {
      const key = [p.pane[0][0], p.pane[0][2], p.pane[3][0], p.pane[3][2]].map((v) => Math.round(v * 20)).join(","), was = cols.get(key);
      const hide = !(got && keep.includes(p)) && !ownRoom.has(p);
      if (was) { was.yb = Math.min(was.yb, p.pane[0][1]); was.yt = Math.max(was.yt, p.pane[1][1]); was.hide &&= hide; }
      else cols.set(key, { ll: p.pane[0], lr: p.pane[3], yb: p.pane[0][1], yt: p.pane[1][1], n: p.n, hide, h: fh(p.look.key * 0.37 + 1.3) });
    }
    for (const c of cols.values()) {
      const o = [(c.ll[0] + c.lr[0]) / 2, (c.ll[2] + c.lr[2]) / 2], l = Math.hypot(c.lr[0] - c.ll[0], c.lr[2] - c.ll[2]) || 1, t = [(c.lr[0] - c.ll[0]) / l, 0, (c.lr[2] - c.ll[2]) / l];
      const Pb = (q: number, y: number, w: number) => [o[0] + t[0] * q + c.n[0] * w, y, o[1] + t[2] * q + c.n[2] * w];
      dress(out, Pb, t, c.n, l / 2, c.yb, c.yt, null, k.use, g[0].look.house, g[0].look.storey, c.h, c.hide);
    }
    // a bay stands out a metre and a half at the most: anything further means the wall it was put against is not its own
    if (sh || !ok || g.some((p) => p.d.some((d) => d > 1.5))) continue;
    // its floor and ceiling stay within its panes' height (under the sills, over the heads): the bay's own walls and roof are round that, its room's floor and ceiling may not be
    k.y0 = Math.max(got![0], win[0] - 0.03); k.y1 = Math.min(got![1], win[1] + 0.03);
    // floor and ceiling of the bay: from the wall line out to the bottoms of its panes, a fan from the middle of the wall line
    const pts = g.flatMap((p) => [[p.a[0], p.d[0]], [p.a[1], p.d[1]]]).filter((q) => q[1] > 0.01).sort((p, q) => p[0] - q[0]);
    if (!pts.length) continue;
    const ring = [[lo, 0], ...pts, [hi, 0]], P = (q: number[], y: number) => [e.o[0] + e.t[0] * q[0] + e.n[0] * q[1], y, e.o[1] + e.t[2] * q[0] + e.n[2] * q[1]];
    const fc = [...k.floor.map((v) => srgb(v / 0.85)), 255], cc = [245, 244, 240, 255], c = [(lo + hi) / 2, 0];
    for (let q = 0; q + 1 < ring.length; q++) {
      for (const [y, nn, col, m] of [[k.y0, [0, 1, 0], fc, M.roomFloor()], [k.y1, [0, -1, 0], cc, M.roomCeiling()]] as const) {
        const v = out.verts;
        for (const p of [c, ring[q], ring[q + 1]]) out.vert(P(p, y), nn, 0, 0, col, 0);
        out.tri(v, v + 1, v + 2, m);
      }
    }
  }
  bays.length = 0;
}

// ------------------------------------------------------------------------------------------------ the city in rings

/**
 * Houses that a landmark of part `landmarks` stands in: the generated house it replaces is marked `landmark` in the tiles only for those in landmarks.json; the others (Embarcadero
 * One to Four, Sentinel, St. Francis, the Painted Ladies, …) are found here. A house goes when 85% of the corners and edge middles of its footprint lie in the outline of a landmark
 * (its points more than 3 m above its lowest). Not under Sutro Tower, whose legs straddle the real sheds at its foot, nor under the Emporium's dome, which sits on its house.
 */
function underLandmarks() {
  const gone = new Map<string, string>(), D = join(PARTS, "landmarks");
  if (!existsSync(join(D, "part.json"))) return gone;
  const j = JSON.parse(readFileSync(join(D, "part.json"), "utf8")), bin = readFileSync(join(D, "part.bin"));
  const inPoly = (r: number[][], x: number, z: number) => { let o = false; for (let i = 0, k = r.length - 1; i < r.length; k = i++) if (r[i][1] > z !== r[k][1] > z && x < ((r[k][0] - r[i][0]) * (z - r[i][1])) / (r[k][1] - r[i][1]) + r[i][0]) o = !o; return o; };
  const hull = (P: number[][]) => {
    P.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const cr = (o: number[], a: number[], b: number[]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]), lo: number[][] = [], up: number[][] = [];
    for (const p of P) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    for (let i = P.length - 1; i >= 0; i--) { const p = P[i]; while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
    return lo.slice(0, -1).concat(up.slice(0, -1));
  };
  const hulls: { name: string; h: number[][]; box: number[] }[] = [];
  for (const m of j.meshes as { name: string; verts: number; pos: number }[]) {
    if (/far land|^bay$|^bridge|sutro_tower|emporium_dome/.test(m.name)) continue;
    const f = new Float32Array(bin.buffer, bin.byteOffset + m.pos, m.verts * 3), P: number[][] = [];
    let ymin = Infinity;
    for (let i = 1; i < f.length; i += 3) ymin = Math.min(ymin, f[i]);
    for (let i = 0; i < f.length; i += 9) if (f[i + 1] > ymin + 3) P.push([f[i] + ORIGIN[0], f[i + 2] + ORIGIN[2]]);
    if (P.length < 3) continue;
    const h = hull(P);
    hulls.push({ name: m.name, h, box: [Math.min(...h.map((p) => p[0])), Math.min(...h.map((p) => p[1])), Math.max(...h.map((p) => p[0])), Math.max(...h.map((p) => p[1]))] });
  }
  for (const tile of readdirSync(join(R7, "data/buildings")).filter((f) => /^-?\d+_-?\d+\.json$/.test(f)).map((f) => f.slice(0, -5))) {
    const [ti, tj] = tile.split("_").map(Number), json = JSON.parse(readFileSync(join(R7, "data/buildings", `${tile}.json`), "utf8")) as TileJson;
    for (const b of (json.buildings ?? []) as Building[]) {
      if (b.landmark) continue;
      const pts: number[][] = [];
      for (const p of b.parts) for (let k = 0, r = p.ring; k < r.length; k += 2) { const k2 = (k + 2) % r.length; pts.push([r[k] + ti * 256, r[k + 1] + tj * 256], [(r[k] + r[k2]) / 2 + ti * 256, (r[k + 1] + r[k2 + 1]) / 2 + tj * 256]); }
      for (const L of hulls) {
        if (!pts.some((p) => p[0] >= L.box[0] && p[0] <= L.box[2] && p[1] >= L.box[1] && p[1] <= L.box[3])) continue;
        if (pts.filter((p) => inPoly(L.h, p[0], p[1])).length >= 0.85 * pts.length) gone.set(String(b.id), L.name);
      }
    }
  }
  return gone;
}
const UNDER = underLandmarks();
console.log("houses left out because a landmark stands there:", [...UNDER].map(([id, n]) => `${id} (${n})`).join(", "));

const tiles = readdirSync(join(R7, "data/buildings")).filter((f) => /^-?\d+_-?\d+\.json$/.test(f)).map((f) => f.slice(0, -5));
const dist = (b: number[]) => Math.hypot(Math.max(BLOCK[0] - b[2], 0, b[0] - BLOCK[2]), Math.max(BLOCK[1] - b[3], 0, b[1] - BLOCK[3]));
const want: { tile: string; json: TileJson; i: number; ring: "A" | "B" | "C" | "D" }[] = [];
const count = { A: 0, B: 0, C: 0, D: 0 }, t0 = Date.now();
for (const tile of tiles) {
  const json = JSON.parse(readFileSync(join(R7, "data/buildings", `${tile}.json`), "utf8")) as TileJson, [ti, tj] = tile.split("_").map(Number);
  (json.buildings ?? []).forEach((b: Building, i: number) => {
    if (b.landmark || UNDER.has(String(b.id))) return;
    const bb = [Infinity, Infinity, -Infinity, -Infinity];
    for (const p of b.parts) for (let k = 0; k < p.ring.length; k += 2) { const x = p.ring[k] + ti * 256, z = p.ring[k + 1] + tj * 256; bb[0] = Math.min(bb[0], x); bb[1] = Math.min(bb[1], z); bb[2] = Math.max(bb[2], x); bb[3] = Math.max(bb[3], z); }
    const d = dist(bb), ring = d <= RING.A ? "A" : d <= RING.B ? "B" : d <= RING.C ? "C" : "D";
    if (ring === "D") {
      const cx = (bb[0] + bb[2]) / 2 - EYE[0], cz = (bb[1] + bb[3]) / 2 - EYE[1];
      let da = Math.atan2(cx, cz) - LOOK; da = Math.atan2(Math.sin(da), Math.cos(da));
      if (Math.abs(da) > WIDE) return;
    }
    if (!ONLY.includes(ring)) return;
    want.push({ tile, json, i, ring }); count[ring]++;
  });
}
console.log("houses by ring", count, `${((Date.now() - t0) / 1000).toFixed(1)} s`);

const tally = { A: [0, 0], B: [0, 0], C: [0, 0], D: [0, 0] } as Record<string, number[]>;
const byTile = new Map<string, Mesh>(), glassTris: Record<string, number> = { A: 0, B: 0, C: 0, D: 0 };
let made = 0;
for (const { tile, json, i, ring } of want) {
  const [ti, tj] = tile.split("_").map(Number), ox = ti * 256, oz = tj * 256, near = ring === "A" || ring === "B";
  let gen: Gen[];
  try { gen = buildTile(json, ring === "D" ? 1 : 0, { ids: [i], fine: ring === "A" }) as unknown as Gen[]; } catch (e) { console.warn("house", tile, i, e); continue; }
  const key = near ? `house ${json.buildings![i].id}` : `${ring === "C" ? "near" : "far"} ${tile}`;
  const out = near ? new Mesh() : (byTile.get(key) ?? byTile.set(key, new Mesh()).get(key)!);
  const v0 = out.verts, f0 = out.idx.n / 3, seen: Shops = [], foot = new Foot(json.buildings![i], ox, oz);
  ringNow = ring;
  if (args.includes("--probe")) probe = [];
  for (const g of gen) {
    if (g.name.startsWith("cut:")) continue;
    const w0 = out.idx.n;
    if (g.name.startsWith("facade_glass")) windows(out, g, ox, oz, near, false, seen, foot, ring === "D");
    else if (g.name.startsWith("facade_panes")) windows(out, g, ox, oz, near, true, seen, foot, ring === "D");
    else solid(out, g, ox, oz);
    if (!g.name.startsWith("facade ") && g.name !== "facade") glassTris[ring] += (out.idx.n - w0) / 3;
  }
  bayRooms(out, foot, probe);
  if (probe) {
    const b = json.buildings![i], outside = probe;
    if (outside.length) console.log("rooms outside", b.id, b.style, `${outside.length}/${probe.length}`, JSON.stringify(outside.slice(0, 2).map((q) => q.map((v) => +v.toFixed(2)))));
  }
  tally[ring][0] += out.verts - v0; tally[ring][1] += out.idx.n / 3 - f0;
  if (near && part) out.write(part, key);
  if (++made % 500 === 0) console.log(made, "of", want.length, `${((Date.now() - t0) / 1000).toFixed(0)} s`, JSON.stringify(tally));
}
for (const [key, m] of byTile) if (part) m.write(part, key);
console.log("window walls whose normal points the other way than their corners (glass, shop panes):", flips);
console.log("shop rooms that ITEMS lights with lamps of their own (no panels from here):", shopsLitByItems, "of their lamps read:", [...theirLamps.values()].reduce((s, v) => s + v.length, 0));
console.log("windows dressed (none, sheer, roller, venetian, curtains, curtains and sheer, heavy):", dressed.join(", "));
console.log("rooms", roomsMade, "of them with the ceiling lowered under a lower part:", roomsLowered, "no room fits (a dark wall instead):", roomsLeft, "dark walls", darks);
console.log("vertices and triangles by ring", JSON.stringify(tally), "of them from windows", JSON.stringify(glassTris), `${((Date.now() - t0) / 1000).toFixed(0)} s`);
if (part) {
  for (const { m } of mats) part.material(m);
  part.json.meshes.forEach((_m: unknown, k: number) => part.instance(k));
  part.done();
}
