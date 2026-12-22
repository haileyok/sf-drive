/**
 * Part `houses`: every building of the city that is not a landmark, from the same generator as the game (src/buildings), written for the engine (engine/CONTRACT.md).
 *
 *   npx rolldown engine/export/houses.ts --platform=node --format=cjs --file /tmp/houses.cjs && node /tmp/houses.cjs [--only A|AB|ABC] [--dry]
 *
 * Rings by distance of a house's box from the block (x 700..960, z 2010..2260): A to 25 m at its finest (joinery), B to 120 m near forms, C to 400 m level 0, D beyond level 1,
 * D only what can be seen from Columbus towards downtown. One mesh per house in A and B, one per tile further out.
 *
 * What the game drew in its window shader is geometry here: the wall between the windows, casings, reveals, sashes and bars, the pane (`glass`) and behind it a room, a box
 * with floor, ceiling, back and sides (A and B), or a dark wall a metre behind (C and D). The light pools in front of shops are left out: the engine makes its own light.
 * No baked occlusion: the vertex colour's alpha is the wear, not shade.
 */
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { homedir } from "node:os";
import { buildTile } from "../../src/buildings/index";
import { LAYERS, METAL, FURNITURE, USE, SASH, SASH_TABLE, SASH_COLORS, BARE } from "../../src/buildings/layers";
import type { Building, TileJson } from "../../src/buildings/types";
import { ORIGIN, Part } from "./part.mjs";

const HOME = homedir(), R7 = join(HOME, "scratch-ref/sf-drive/round7"), TEX = join(HOME, "scratch-ref/sf-drive/engine/cache/houses_tex");
const BLOCK = [700, 2010, 960, 2260], RING = { A: 25, B: 120, C: 400 };
/** Where the first picture is taken from, and which way it looks: ring D is what lies in that half of the city. */
const EYE = [797, 2193], LOOK = (135 * Math.PI) / 180, WIDE = (50 * Math.PI) / 180;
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
    this.tri(a, a + 1, a + 2, mat); this.tri(a, a + 2, a + 3, mat);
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
function windows(out: Mesh, g: Gen, ox: number, oz: number, fine: boolean, own: boolean, seen: Set<string>, foot: Foot, far = false) {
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
      const look = { paint: PAINT[Math.floor(fh(seed + hh * 7) * PAINT.length)], floor: FLOOR[Math.floor(fh(seed * 2.1 + hh) * FLOOR.length)], depth: (shop ? 4.5 : 3) + 2 * hh, y0: pt(x0, ry0, 0)[1], y1: pt(x0, ry1, 0)[1] };
      if (foot.inside(C[0] - n[0] * 0.3, C[2] - n[2] * 0.3) && !own) {
        // a window in a wall: the room square to it, as wide as its cell (or the shop), as deep as the house lets it be
        const lo = together ? (x0 + x1) / 2 - off - wide / 2 : Math.max(i * cw, x0 - 1.2), hi = together ? lo + wide : Math.min((i + 1) * cw, x1 + 1.2);
        if (together) { const key = `${Math.round(pt(lo, 0, 0)[0] * 10)},${Math.round(pt(lo, 0, 0)[2] * 10)},${Math.round(wide * 10)},${Math.round(look.y0 * 10)}`; if (seen.has(key)) continue; seen.add(key); }
        const o = pt((x0 + x1) / 2, 0, -R);
        room(out, foot, [o[0], o[2]], t, n, lo - (x0 + x1) / 2 + 0.03, hi - (x0 + x1) / 2 - 0.03, -0.12, look, probe);
      } else {
        // a bay, or a shop pane at an angle: the room stands square to the outer wall nearest to it, and the bay's floor and ceiling close the space in front of that wall
        const e = foot.nearest(C[0], C[2]);
        bays.push({ e, a: [b0, b1].map((p) => (p[0] - e.o[0]) * e.t[0] + (p[2] - e.o[1]) * e.t[2]), d: [b0, b1].map((p) => (p[0] - e.o[0]) * e.n[0] + (p[2] - e.o[1]) * e.n[2]), look,
          shop: together ? { mid: (C[0] - e.o[0]) * e.t[0] + (C[2] - e.o[1]) * e.t[2] - off, wide } : null });
      }
    }
  }
}

type Edge = { o: number[]; t: number[]; n: number[]; k: number };
type Look = { paint: number[]; floor: number[]; depth: number; y0: number; y1: number };
const bays: { e: Edge; a: number[]; d: number[]; look: Look; shop: { mid: number; wide: number } | null }[] = [];

/** The footprint of a house in the scene's coordinates: is a point inside, and the outer wall nearest to a point (o, along t, outwards n). */
class Foot {
  rings: number[][];
  constructor(b: Building, ox: number, oz: number) { this.rings = b.parts.map((p) => p.ring.map((v, k) => v + (k % 2 ? oz - ORIGIN[2] : ox - ORIGIN[0]))); }
  inside(x: number, z: number) { return this.rings.some((r) => { let o = false; for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2) if (r[i + 1] > z !== r[j + 1] > z && x < ((r[j] - r[i]) * (z - r[i + 1])) / (r[j + 1] - r[i + 1]) + r[i]) o = !o; return o; }); }
  nearest(x: number, z: number): Edge {
    let best = Infinity, e: Edge = { o: [x, z], t: [1, 0, 0], n: [0, 0, -1], k: -1 }, k = 0;
    for (const r of this.rings) for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2, k++) {
      const ax = r[j], az = r[j + 1], dx = r[i] - ax, dz = r[i + 1] - az, l = Math.hypot(dx, dz);
      if (l < 0.3) continue;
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

/** A room behind a wall: the wall's frame (a point o on it, along t, outwards n), from a0 to a1 along it, from depth w0 inwards as deep as look says and the house allows. */
function room(out: Mesh, foot: Foot, o: number[], t: number[], n: number[], a0: number, a1: number, w0: number, k: Look, probe: number[][] | null) {
  const depth = Math.max(0.6, Math.min(k.depth, foot.reach(o[0] + t[0] * (a0 + a1) / 2, o[1] + t[2] * (a0 + a1) / 2, n, k.depth + 0.2) + w0));
  const w1 = w0 - depth, P = (a: number, y: number, w: number) => [o[0] + t[0] * a + n[0] * w, y, o[1] + t[2] * a + n[2] * w];
  const pc = [...k.paint.map((v) => srgb(v / 0.85)), 255], fc = [...k.floor.map((v) => srgb(v / 0.85)), 255], cc = [245, 244, 240, 255], y0 = k.y0, y1 = k.y1;
  if (probe) {
    const am = (a0 + a1) / 2, wm = w0 - depth / 2, q = P(am, y0, wm);
    const bad = [[a0, w0], [a1, w0], [a0, w1], [a1, w1]].filter(([a, w]) => { const c = P(a + (am - a) * 0.15, y0, w + (wm - w) * 0.15); return !foot.inside(c[0], c[2]); }).length;
    if (bad) probe.push([q[0] + ORIGIN[0], q[2] + ORIGIN[2], w0, depth, a1 - a0, bad, y0]);
  }
  // back, sides, floor, ceiling, all facing into the room
  out.quad([P(a0, y0, w1), P(a1, y0, w1), P(a1, y1, w1), P(a0, y1, w1)], n, [0, 0, 1, 0, 1, 1, 0, 1], pc, 0, M.roomWall());
  out.quad([P(a0, y0, w0), P(a0, y0, w1), P(a0, y1, w1), P(a0, y1, w0)], t, [0, 0, 1, 0, 1, 1, 0, 1], pc, 0, M.roomWall());
  out.quad([P(a1, y0, w1), P(a1, y0, w0), P(a1, y1, w0), P(a1, y1, w1)], [-t[0], 0, -t[2]], [0, 0, 1, 0, 1, 1, 0, 1], pc, 0, M.roomWall());
  out.quad([P(a0, y0, w0), P(a1, y0, w0), P(a1, y0, w1), P(a0, y0, w1)], [0, 1, 0], [0, 0, 1, 0, 1, 1, 0, 1], fc, 0, M.roomFloor());
  out.quad([P(a0, y1, w1), P(a1, y1, w1), P(a1, y1, w0), P(a0, y1, w0)], [0, -1, 0], [0, 0, 1, 0, 1, 1, 0, 1], cc, 0, M.roomCeiling());
}

/** The bays and turned shop panes of one house: per outer wall and floor one room behind the wall, and the bay's floor and ceiling out to its panes. */
function bayRooms(out: Mesh, foot: Foot, probe: number[][] | null) {
  const groups = new Map<string, typeof bays>();
  for (const p of bays) { const key = `${p.e.k},${Math.round(p.look.y0 * 2)},${p.shop ? Math.round(p.shop.mid * 2) : "b"}`; groups.set(key, [...(groups.get(key) ?? []), p]); }
  for (const g of groups.values()) {
    const e = g[0].e, k = { ...g[0].look, y0: Math.min(...g.map((p) => p.look.y0)), y1: Math.max(...g.map((p) => p.look.y1)) };
    const sh = g[0].shop, lo = sh ? sh.mid - sh.wide / 2 : Math.min(...g.flatMap((p) => p.a)) - 0.25, hi = sh ? sh.mid + sh.wide / 2 : Math.max(...g.flatMap((p) => p.a)) + 0.25;
    // a shop's room begins behind its deepest pane: in front of them is the recess of its door, outdoors
    room(out, foot, e.o, e.t, e.n, lo + 0.03, hi - 0.03, sh ? Math.min(0, ...g.flatMap((p) => p.d)) - 0.12 : -0.02, k, probe);
    if (sh) continue;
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

const tiles = readdirSync(join(R7, "data/buildings")).filter((f) => /^-?\d+_-?\d+\.json$/.test(f)).map((f) => f.slice(0, -5));
const dist = (b: number[]) => Math.hypot(Math.max(BLOCK[0] - b[2], 0, b[0] - BLOCK[2]), Math.max(BLOCK[1] - b[3], 0, b[1] - BLOCK[3]));
const want: { tile: string; json: TileJson; i: number; ring: "A" | "B" | "C" | "D" }[] = [];
const count = { A: 0, B: 0, C: 0, D: 0 }, t0 = Date.now();
for (const tile of tiles) {
  const json = JSON.parse(readFileSync(join(R7, "data/buildings", `${tile}.json`), "utf8")) as TileJson, [ti, tj] = tile.split("_").map(Number);
  (json.buildings ?? []).forEach((b: Building, i: number) => {
    if (b.landmark) return;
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
  const v0 = out.verts, f0 = out.idx.n / 3, seen = new Set<string>(), foot = new Foot(json.buildings![i], ox, oz);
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
console.log("vertices and triangles by ring", JSON.stringify(tally), "of them from windows", JSON.stringify(glassTris), `${((Date.now() - t0) / 1000).toFixed(0)} s`);
if (part) {
  for (const { m } of mats) part.material(m);
  part.json.meshes.forEach((_m: unknown, k: number) => part.instance(k));
  part.done();
}
