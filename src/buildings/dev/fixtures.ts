/**
 * node fixtures.js <dir with building tiles> <catalogue.json> <out.json> <shard> <shards>: what is fixed to walls and stands on roofs.
 * pipeline/items_fixtures.py runs it. Every front is built as the game builds it and looked at straight on, cell by cell of 5 cm: how far does the
 * wall stand out, is it glass. A thing goes only where all the cells behind it are one flat piece of wall. Roofs the same, from above.
 * Rows by tile: [kind, look, x, y, z, heading, scale], as in public/data/items.
 */
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import type { MeshData } from "../../core/sfm";
import { buildBuilding } from "../building";
import { type Opening, probe } from "../facade";
import { type Wall, groundAt, outline, wallLength } from "../outline";
import { rnd } from "../palette";
import { type ShopSpot, shopProbe } from "../parts";
import { Frame, Sink } from "../sink";
import type { Building, TileJson } from "../types";

interface Kind { min: number[]; max: number[]; looks: number; places: Record<string, number>; mount?: [number, number]; scale: [number, number];
  /** half the width of each look about its origin: things over shop doors come in many widths and have to fit */
  half?: number[];
  /** what a look says is true only of these kinds of shops; `own`: it bears a name, so there must be no other sign */
  fits?: Record<string, { for: number[]; own?: number }>;
  /** what is painted on walls: left, bottom, right, top of each look */
  box?: [number, number, number, number][];
  /** half width, depth and height of each look without its longest shoots */
  each?: [number, number, number][] }
type Row = [string, number, number, number, number, number, number];
const [dir, catPath, out, shard, shards, paintPath] = process.argv.slice(2);
/** `grit`: x, z, radius, how much is painted there; `walls`: side walls one sees from an alley or a lot, with the ground at both ends (pipeline/items_fixtures.py) */
const PAINT = (paintPath ? JSON.parse(readFileSync(paintPath, "utf8")) : { base: 0, grit: [], walls: {} }) as { base: number; grit: number[][]; walls: Record<string, number[][]> };
const CAT = JSON.parse(readFileSync(catPath, "utf8")) as Record<string, Kind>;
const CELL = 0.05, RCELL = 0.15, r3 = (v: number) => Math.round(v * 1000) / 1000;

/** Heights of a surface seen along its normal. */
class Face {
  readonly h: Float32Array;
  readonly glass: Uint8Array;
  readonly nu: number;
  readonly nv: number;
  constructor(readonly u0: number, readonly v0: number, lu: number, lv: number, readonly cell: number, readonly lo: number, readonly hi: number) {
    this.nu = Math.max(1, Math.ceil(lu / cell)); this.nv = Math.max(1, Math.ceil(lv / cell));
    this.h = new Float32Array(this.nu * this.nv).fill(-1e9);
    this.glass = new Uint8Array(this.nu * this.nv);
  }
  /** One triangle in (u, v, w). */
  tri(a: number[], b: number[], c: number[], glass: number): void {
    const { cell, nu, nv, h, lo, hi } = this;
    if (Math.max(a[2], b[2], c[2]) < lo || Math.min(a[2], b[2], c[2]) > hi) return;
    const au = (a[0] - this.u0) / cell - 0.5, av = (a[1] - this.v0) / cell - 0.5, bu = (b[0] - this.u0) / cell - 0.5, bv = (b[1] - this.v0) / cell - 0.5, cu = (c[0] - this.u0) / cell - 0.5, cv = (c[1] - this.v0) / cell - 0.5;
    const i0 = Math.max(0, Math.ceil(Math.min(au, bu, cu))), i1 = Math.min(nu - 1, Math.floor(Math.max(au, bu, cu))), j0 = Math.max(0, Math.ceil(Math.min(av, bv, cv))), j1 = Math.min(nv - 1, Math.floor(Math.max(av, bv, cv)));
    if (i1 < i0 || j1 < j0) return;
    const det = (bu - au) * (cv - av) - (bv - av) * (cu - au);
    if (Math.abs(det) < 1e-9) return;
    for (let j = j0; j <= j1; j++)
      for (let i = i0; i <= i1; i++) {
        const s = ((i - au) * (cv - av) - (j - av) * (cu - au)) / det, t = ((j - av) * (bu - au) - (i - au) * (bv - av)) / det;
        if (s < -1e-6 || t < -1e-6 || s + t > 1 + 1e-6) continue;
        const w = a[2] + s * (b[2] - a[2]) + t * (c[2] - a[2]), k = j * nu + i;
        if (w > h[k] && w <= hi) { h[k] = w; this.glass[k] = glass; }
      }
  }
  /** Level of the surface under a rectangle if it is flat and bare there, else NaN. door: what `take` has closed is fine. */
  flat(u0: number, u1: number, v0: number, v1: number, tol: number, door = false): number {
    const i0 = Math.floor((u0 - this.u0) / this.cell), i1 = Math.ceil((u1 - this.u0) / this.cell) - 1, j0 = Math.floor((v0 - this.v0) / this.cell), j1 = Math.ceil((v1 - this.v0) / this.cell) - 1;
    if (i0 < 0 || j0 < 0 || i1 >= this.nu || j1 >= this.nv) return NaN;
    let lo = 1e9, hi = -1e9;
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const k = j * this.nu + i, w = this.h[k];
      if ((this.glass[k] && !(door && this.glass[k] === 2)) || w < this.lo) return NaN;
      if (w < lo) lo = w; if (w > hi) hi = w;
      if (hi - lo > tol) return NaN;
    }
    return hi;
  }
  /** How far out the wall comes there, bays and mouldings and all. */
  out(u0: number, u1: number, v0: number, v1: number): number {
    let hi = -1e9;
    for (let j = Math.max(0, Math.floor((v0 - this.v0) / this.cell)); j < Math.min(this.nv, (v1 - this.v0) / this.cell); j++)
      for (let i = Math.max(0, Math.floor((u0 - this.u0) / this.cell)); i < Math.min(this.nu, (u1 - this.u0) / this.cell); i++) hi = Math.max(hi, this.h[j * this.nu + i]);
    return hi;
  }
  /** Nothing else may go here afterwards. */
  take(u0: number, u1: number, v0: number, v1: number): void {
    for (let j = Math.max(0, Math.floor((v0 - this.v0) / this.cell)); j < Math.min(this.nv, (v1 - this.v0) / this.cell); j++)
      for (let i = Math.max(0, Math.floor((u0 - this.u0) / this.cell)); i < Math.min(this.nu, (u1 - this.u0) / this.cell); i++) this.glass[j * this.nu + i] = 2;
  }
  /** Boxes of glass: one per window. */
  windows(): { u0: number; u1: number; v0: number; v1: number; w: number }[] {
    const seen = new Uint8Array(this.h.length), res = [], { nu, nv } = this;
    for (let k = 0; k < seen.length; k++) {
      if (seen[k] || this.glass[k] !== 1) continue;
      let a = nu, b = 0, c = nv, d = 0, n = 0, w = -1e9; const st = [k]; seen[k] = 1;
      while (st.length) {
        const q = st.pop()!, i = q % nu, j = (q - i) / nu; n++;
        a = Math.min(a, i); b = Math.max(b, i); c = Math.min(c, j); d = Math.max(d, j); w = Math.max(w, this.h[q]);
        for (const [e, f] of [[i + 1, j], [i - 1, j], [i, j + 1], [i, j - 1]]) { const m = f * nu + e; if (e >= 0 && f >= 0 && e < nu && f < nv && !seen[m] && this.glass[m] === 1) { seen[m] = 1; st.push(m); } }
      }
      if (n > (b - a + 1) * (d - c + 1) * 0.7) res.push({ u0: this.u0 + a * this.cell, u1: this.u0 + (b + 1) * this.cell, v0: this.v0 + c * this.cell, v1: this.v0 + (d + 1) * this.cell, w });
    }
    return res;
  }
}

/** Width and height of the openings that the looks of window_bars are made for (BARS in blender/items/recipes_vend.py). */
const BARS = [[0.92, 1.72], [1.12, 1.68], [1.92, 1.66], [0.92, 0.92]];
const BIG = ["mural_wide", "mural_tall", "mural_small"], TAGS = ["tag_marker", "tag_marker", "tag_marker", "tag_marker", "stencil", "buff_patch", "tag_spray", "buff_patch", "tag_spray", "tag_spray"];
/** The looks of a thing that suit a shop. */
const suits = (k: string, o: ShopSpot) => Array.from({ length: CAT[k].looks }, (_, i) => i).filter((i) => { const f = CAT[k].fits?.[i]; return !f || (f.for.includes(o.kind) && !(f.own && o.sign)); });
const has = (k: string) => k in CAT, HOME = new Set(["flats", "apartments", "house"]), SHOP = new Set(["mixed", "retail"]);
/** What climbs up walls, and how often. */
const CLIMB: [string, number][] = [["bougainvillea", 3], ["creeping_fig", 2.4], ["ivy_wall", 1.2], ["jasmine_wall", 1.6], ["potato_vine", 1.6], ["trumpet_vine", 1.1], ["wisteria_wall", 1], ["vine_column", 5]];
/** The garage door that garage_vine is made for: height, half its width, where its stem stands (HEAD, DOOR in blender/items/recipes_climb.py); 2 and 7 have one on both sides. */
const VINE = { head: 2.25, half: 1.32, stem: 1.49, both: [2, 7] };
/** number of the trade (SHOP_ROOMS in parts.ts) that hangs a striped pole beside its door */
const BARBER = 5;
const count: Record<string, number> = {};
/** kind, look, x, z: no work twice near itself */
const painted: [string, number, number, number][] = [];

function building(b: Building, rows: Row[], tile: string): void {
  const doors: Opening[] = [], shops: ShopSpot[] = [];
  probe.on = (o) => doors.push(o);
  shopProbe.on = (o) => shops.push(o);
  const s = new Sink(6000);
  buildBuilding(s, b, 0);
  probe.on = shopProbe.on = null;
  const mesh = s.finish();
  let key = 5000, sides = 0;
  const r = () => rnd(b.seed, key++), home = HOME.has(b.use), shop = SHOP.has(b.use);
  const put = (k: string, F: Frame, u: number, y: number, w: number, look = r(), turn = 0, size = 1): void => {
    const c = CAT[k];
    rows.push([k, Math.min(c.looks - 1, Math.floor(look * c.looks)), r3(F.x(u, w)), r3(y), r3(F.z(u, w)), r3(Math.atan2(F.nx, F.nz) + turn), r3(size)]);
    count[k] = (count[k] ?? 0) + 1;
  };
  const each = (m: MeshData, f: (a: number[], b: number[], c: number[]) => void, to: (x: number, y: number, z: number) => number[]) => {
    const P = m.attributes.position.data, I = m.index;
    for (let t = 0; t < I.length; t += 3) { const p = [0, 1, 2].map((q) => { const v = I[t + q] * 3; return to(P[v], P[v + 1], P[v + 2]); }); f(p[0], p[1], p[2]); }
  };

  for (const part of b.parts) {
    const res = /^(victorian|edwardian|marina|midcentury|modern_res|apartment_old)$/.test(b.style);
    for (const w of outline(part, res)) {
      const len = wallLength(w);
      if (w.k !== "street" && len > 3.4) side(w, len);
      if (w.k !== "street" || len < 2.4 || w.d > 16 || w.lo > -1e8 || !Number.isFinite(w.ga + w.gb)) continue;
      wall(w, len);
    }
    roof(part);
  }

  function wall(w: Wall, len: number): void {
    const F = Frame.between(w.x0, w.z0, w.x1, w.z1), g0 = Math.min(w.ga, w.gb), tall = Math.min(11, part1(b) - g0 + 0.4);
    const face = new Face(0, g0 - 0.1, len, tall, CELL, -0.6, 1.5);
    for (const m of mesh) each(m, (p, q, t) => face.tri(p, q, t, m.name === "facade_glass" ? 1 : 0), (x, y, z) => { const dx = x - F.ox, dz = z - F.oz; return [dx * F.tx + dz * F.tz, y, dx * F.nx + dz * F.nz]; });
    /** Tries a thing at u with its origin at height y; true when it found bare wall. The thing's own x runs against u. */
    const fix = (k: string, u: number, y: number, look?: number): boolean => {
      if (!has(k)) return false;
      const c = CAT[k], a = u - c.max[0] - 0.02, e = u - c.min[0] + 0.02, lo = y + c.min[1] - 0.01, hi = y + c.max[1] + 0.01;
      const at = face.flat(a, e, k === "downspout" ? lo + 0.35 : lo, hi, 0.035);
      if (Number.isNaN(at)) return false;
      put(k, F, u, y, at, look); face.take(a - 0.04, e + 0.04, lo - 0.04, hi + 0.04);
      return true;
    };
    const mount = (k: string) => { const m = CAT[k]?.mount ?? [1, 1]; return m[0] + (m[1] - m[0]) * r(); };
    const any = (k: string, p: number, a = 0.1, e = len - 0.1): boolean => {
      if (!has(k) || r() > p) return false;
      const up = mount(k);
      for (let t = 0; t < 9; t++) { const u = a + (e - a) * r(); if (fix(k, u, groundAt(w, u, len) + up)) return true; }
      return false;
    };
    // nothing on the sign boards
    for (const o of shops) {
      if (!o.sign || o.F.nx * F.nx + o.F.nz * F.nz < 0.97) continue;
      const [a, e] = [o.u0, o.u1].map((u) => (o.F.x(u, 0) - F.ox) * F.tx + (o.F.z(u, 0) - F.oz) * F.tz).sort((p, q) => p - q);
      if (a > -0.3 && e < len + 0.3 && Math.abs((o.F.x(o.u0, 0) - F.ox) * F.nx + (o.F.z(o.u0, 0) - F.oz) * F.nz) < 1.4) face.take(a + 0.15, e - 0.15, o.head, o.top);
    }
    // ---- round the doors
    const gates: number[][] = [];
    const [ti, tj] = tile.split("_").map(Number), castro = Math.hypot(ti * 256 + w.x0 + 1650, tj * 256 + w.z0 + 1850) < 620;      // more flags there
    for (const o of doors) {
      if (o.F.nx * F.nx + o.F.nz * F.nz < 0.97) continue;
      const p = [o.u0, o.u1].map((u) => { const x = o.F.x(u, 0) - F.ox, z = o.F.z(u, 0) - F.oz; return [x * F.tx + z * F.tz, x * F.nx + z * F.nz]; });
      const a = Math.min(p[0][0], p[1][0]), e = Math.max(p[0][0], p[1][0]);
      if (a < -0.3 || e > len + 0.3 || Math.abs(p[0][1]) > 1.4) continue;
      if (o.kind === "garage") { face.take(a, e, o.foot - 0.2, o.foot + 2.6); gates.push([a, e, o.foot]); }     // nothing on the door itself
      else face.take(a, e, o.y - 0.1, o.y + 2.2);
      const beside = (k: string, chance: number, first = r() < 0.5 ? -1 : 1, up = mount(k), look?: number): number => {
        if (!has(k) || r() > chance) return 0;
        const c = CAT[k], half = (c.max[0] - c.min[0]) / 2;
        for (let t = 0; t < 9; t++) for (const q of [first, -first]) if (fix(k, (q < 0 ? a - 0.1 - half - t * 0.07 : e + 0.1 + half + t * 0.07), (o.kind === "garage" ? o.foot : o.y) + up, look)) return q;
        return 0;
      };
      if (o.kind === "garage") {
        beside(has("garage_sign") && rnd(b.seed, 90300) < 0.7 ? "garage_sign" : "wall_sign", 0.34); beside("flood_light", 0.12); beside("porch_lamp", 0.16); beside("camera", 0.05); beside("house_number", 0.1); beside("exit_warning", home && b.units < 4 ? 0.02 : 0.26);
        if (has("garage_mirror") && rnd(b.seed, 90310) < 0.025) beside("garage_mirror", 1);
        continue;
      }
      const side = r() < 0.5 ? -1 : 1, lamp = r();
      if (home || r() < 0.4) {
        const q = beside("porch_lamp", home ? 0.78 : 0.3, side, undefined, lamp);
        if (q && r() < 0.24) beside("porch_lamp", 1, -q, undefined, lamp);
      }
      beside("house_number", home ? 0.93 : 0.55, -side);
      if (b.units > 3) { beside("intercom", 0.85, side); beside("letter_box", 0.2); } else if (home) { beside("doorbell", 0.85, side); if (!beside("letter_box", 0.5)) beside("mail_slot", 0.35); }
      beside("camera", 0.1); beside("key_box", 0.07); beside("wall_plaque", 0.02); beside(home && has("door_sign") ? "door_sign" : "wall_sign", home ? 0.11 : 0.12);
      if (shop) { beside("menu_case", 0.16); beside("wall_ashtray", 0.08); }
      if (home && has("house_flag") && rnd(b.seed, 90001) < (castro ? 0.13 : 0.035)) {
        const c = CAT.house_flag;
        for (let t = 0; t < 8; t++) {
          const u = t % 2 ? a - 0.25 - 0.12 * t : e + 0.25 + 0.12 * t, y = o.y + c.mount![0] + (c.mount![1] - c.mount![0]) * rnd(b.seed, 90010 + t), w0 = face.flat(u - 0.07, u + 0.07, y - 0.1, y + 0.1, 0.03);
          if (Number.isNaN(w0) || face.out(u + c.min[0] - 0.1, u + c.max[0] + 0.1, y + c.min[1], y + c.max[1]) > w0 + 0.22) continue;
          put("house_flag", F, u, y, w0, rnd(b.seed, 90002)); face.take(u - 0.12, u + 0.12, y - 0.2, y + 0.2);
          break;
        }
      }
    }
    // ---- over shop fronts
    for (const o of shops) {
      if (o.F.nx * F.nx + o.F.nz * F.nz < 0.97) continue;
      const at = (u: number) => { const x = o.F.x(u, 0) - F.ox, z = o.F.z(u, 0) - F.oz; return x * F.tx + z * F.tz; };
      const a = Math.min(at(o.u0), at(o.u1)), e = Math.max(at(o.u0), at(o.u1)), out = (o.F.x(o.u0, 0) - F.ox) * F.nx + (o.F.z(o.u0, 0) - F.oz) * F.nz, wide = e - a;
      if (a < -0.3 || e > len + 0.3 || Math.abs(out) > 1.4 || wide < 1.4) continue;
      const kinds = ["awning_slope", "awning_slope", "awning_slope", "awning_dome", "steel_canopy"].filter((k) => has(k) && CAT[k].half && !(o.sign && k === "steel_canopy"));
      if (o.awning && kinds.length && o.head - o.ground > 2.95) {
        const k = kinds[Math.floor(r() * kinds.length)], n = Math.max(1, Math.ceil((wide - 0.35) / 4.02)), room = wide / n;
        // one of the widest looks that fit, rather one that says what is sold
        const ok = suits(k, o), fits = CAT[k].half!.map((h, i) => [h * 2, i]).filter(([w, i]) => w < room + 0.12 && ok.includes(i)), most = Math.max(...fits.map(([w]) => w)), near = fits.flatMap((f) => (f[0] <= most - 0.9 ? [] : CAT[k].fits?.[f[1]] ? [f, f, f] : [f])), q = near[Math.floor(r() * near.length)];
        if (q && q[0] > room * 0.45) for (let i = 0; i < n; i++) put(k, F, a + room * (i + 0.5), o.head + 0.02, out + 0.01, (q[1] + 0.5) / CAT[k].looks);
      }
      const hang = (k: string): boolean => {
        const ok = has(k) ? suits(k, o) : [];
        if (!ok.length) return false;
        for (let t = 0; t < 8; t++) {
          const u = (r() < 0.5 ? a - 0.35 * r() : e + 0.35 * r()), y = groundAt(w, Math.min(len, Math.max(0, u)), len) + mount(k), w0 = face.flat(u - 0.12, u + 0.12, y - 0.12, y + 0.12, 0.03);
          if (Number.isNaN(w0) || w0 > 0.35) continue;
          put(k, F, u, y, w0, (ok[Math.floor(r() * ok.length)] + 0.5) / CAT[k].looks); face.take(u - 0.15, u + 0.15, y - 0.6, y + 0.3);
          return true;
        }
        return false;
      };
      if (r() < 0.36) { const t = r(); hang(t < 0.36 ? "blade_round" : t < 0.7 ? "blade_board" : t < 0.95 ? "blade_box" : "street_clock"); }
      else if (r() < 0.03) hang("green_cross");
      if (!o.sign && has("shop_letters") && r() < 0.6) {
        const ok = suits("shop_letters", o);
        for (let t = 0; t < 6 && ok.length; t++) { const u = (a + e) / 2 + (r() - 0.5) * 0.3; if (fix("shop_letters", u, groundAt(w, u, len) + mount("shop_letters"), (ok[Math.floor(r() * ok.length)] + 0.5) / CAT.shop_letters.looks)) break; }
      }
      if (has("neon_shape") && r() < 0.07) {
        const ok = suits("neon_shape", o), look = (ok[Math.floor(r() * ok.length)] + 0.5) / CAT.neon_shape.looks, up = mount("neon_shape");
        for (let t = 0; t < 9; t++) { const u = a - 0.8 + (e - a + 1.6) * r(); if (fix("neon_shape", u, groundAt(w, u, len) + up, look)) break; }
      }
    }
    // ---- pipes, meters and what installers leave
    const edge = r() < 0.5 ? 0.13 : len - 0.13;
    // these pipes are one storey high: only where the wall is no higher. The fronts of higher houses have rain pipes of their own (relief.ts)
    if (has("downspout") && r() < 0.36 && tall < 5.2) { const look = r(); for (const u of [edge, len - edge]) if (fix("downspout", u, groundAt(w, u, len), look)) break; }
    const n = Math.max(1, Math.round(len / 9));
    for (let q = 0; q < n; q++) {
      const a = (len * q) / n + 0.1, e = (len * (q + 1)) / n - 0.1;
      any("crawl_vent", home ? 0.5 : 0.12, a, e); any("gas_meter", home ? 0.16 : 0.08, a, e); any("electric_meter", 0.09, a, e); any("phone_box", 0.24, a, e);
      any("conduit_run", 0.15, a, e); any("hose_tap", 0.17, a, e); any("dryer_vent", home ? 0.2 : 0.04, a, e); any("outdoor_socket", 0.09, a, e);
      any("cable_coil", 0.16, a, e); any("sat_dish", home ? 0.05 : 0.02, a, e); any("wall_sign", 0.05, a, e);
      if (b.stories >= 4 || (!home && b.stories >= 2)) { if (any("fire_connection", 0.45, a, e)) any("sprinkler_bell", 0.7, a, e); }
      if (!home) { any("alarm_box", 0.3, a, e); any("camera", 0.28, a, e); any("flood_light", 0.2, a, e); any("vent_hood", 0.07, a, e); }
      if (home && r() < 0.14) any(["bougainvillea", "ivy_wall", "jasmine_wall", "trumpet_vine", "bougainvillea", "wisteria_wall", "creeping_fig", "potato_vine", "creeping_fig"][Math.floor(r() * 9)], 1, a, e);
      any("flag_pole", home ? 0.035 : 0.05, a, e);
      if (shop) {
        if (r() < 0.16) { const look = r(), y = 2.9 + 0.5 * r(), m = 2 + Math.floor((e - a) / 2.2); for (let t = 0; t < m; t++) { const u = a + ((e - a) * (t + 0.5)) / m; fix("barn_lamp", u, groundAt(w, u, len) + y, look); } }
        if (r() < 0.07) { const look = r(); for (const u of [a + 0.6, e - 0.6]) fix("hanging_basket", u, groundAt(w, u, len) + 2.75, look); }
        any("string_lights", 0.08, a, e);
      }
    }
    // ---- at the windows
    const boxes = home && r() < 0.11, cool = b.units > 3 ? 0.035 : 0.012, look = r();
    const garden = has("window_garden") && rnd(b.seed, 90200) < 0.62, sort = Math.floor(rnd(b.seed, 90201) * 8);      // one sort of box on a house, planted in its two ways in turn
    let hung = 0;
    for (const q of face.windows()) {
      const wide = q.u1 - q.u0, uc = (q.u0 + q.u1) / 2, y = q.v0 - groundAt(w, uc, len);
      if (wide > 0.72 && wide < 1.35 && q.v1 - q.v0 > 0.9 && y > 2.6) {
        if (has("window_ac") && r() < cool) { put("window_ac", F, uc, q.v0 + 0.3, q.w + 0.02); face.take(q.u0, q.u1, q.v0, q.v1); continue; }
        if (has("flower_box") && boxes && r() < 0.75) {
          let at = -1e9;
          const i0 = Math.floor((uc - 0.5) / CELL), i1 = Math.floor((uc + 0.5) / CELL), j0 = Math.floor((q.v0 - 0.55 - face.v0) / CELL), j1 = Math.floor((q.v0 - 0.12 - face.v0) / CELL);
          for (let j = Math.max(0, j0); j <= j1; j++) for (let i = Math.max(0, i0); i <= Math.min(face.nu - 1, i1); i++) at = Math.max(at, face.h[j * face.nu + i]);
          if (at > -0.6 && at < 1.3) { const l = Math.min(0.999, look + 0.2 * r()); if (garden) put("window_garden", F, uc, q.v0 - 0.3, at, (sort * 2 + (hung++ % 2) + 0.5) / CAT.window_garden.looks); else put("flower_box", F, uc, q.v0 - 0.3, at, l); }
        }
      }
    }
    // ---- kinds that came later draw from numbers of their own, so that everything above stays where it is
    const kept = key;
    key = 100000 + kept * 40;
    for (const o of shops) {
      if (o.F.nx * F.nx + o.F.nz * F.nz < 0.97) continue;
      const at = (u: number) => { const x = o.F.x(u, 0) - F.ox, z = o.F.z(u, 0) - F.oz; return x * F.tx + z * F.tz; };
      const a = Math.max(0.1, Math.min(at(o.u0), at(o.u1)) - 0.8), e = Math.min(len - 0.1, Math.max(at(o.u0), at(o.u1)) + 0.8);
      if (e - a < 1.6) continue;
      any("open_sign", 0.3, a, e);
      if (r() < 0.92 && o.kind === BARBER) { const m = mount("barber_pole"); for (let t = 0; t < 24; t++) { const u = a + (e - a) * r(); if (fix("barber_pole", u, groundAt(w, u, len) + m)) break; } }
    }
    any("poster_layers", home ? 0.004 : shop ? 0.05 : 0.09);
    if (home) { any("wind_chime", 0.02); any("trellis", 0.025); any("vine_fence", 0.02); }
    if (home && has("window_bars") && r() < 0.05 + 0.24 * Math.min(1, grit(w))) {
      const style = Math.floor(r() * 3), open: { u0: number; u1: number; v0: number; v1: number }[] = [];
      for (const q of face.windows()) {                                     // the two sashes of a window are one opening
        const o = open.find((p) => Math.abs(p.u0 - q.u0) < 0.08 && Math.abs(p.u1 - q.u1) < 0.08 && Math.max(p.v0, q.v0) - Math.min(p.v1, q.v1) < 0.22);
        if (o) { o.v0 = Math.min(o.v0, q.v0); o.v1 = Math.max(o.v1, q.v1); } else open.push({ ...q });
      }
      for (const q of open) {
        const uc = (q.u0 + q.u1) / 2, y = q.v0 - groundAt(w, uc, len), wide = q.u1 - q.u0, high = q.v1 - q.v0;
        if (y < 0.25 || y > 2.1) continue;
        const fits = BARS.map(([W, H], i) => ({ i, k: Math.max(wide / W, high / H), off: Math.abs(Math.log(wide / W / (high / H))) })).filter((f) => f.off < 0.2 && f.k > 0.84 && f.k < 1.16).sort((a, b) => a.off - b.off)[0];
        if (!fits) continue;
        let at = -1e9;                                                      // the wall and the frame round the opening
        for (let i = Math.max(0, Math.floor((q.u0 - 0.1) / CELL)); i <= Math.min(face.nu - 1, (q.u1 + 0.1) / CELL); i++) for (let j = Math.max(0, Math.floor((q.v0 + 0.05 - face.v0) / CELL)); j <= Math.min(face.nv - 1, (q.v1 - 0.05 - face.v0) / CELL); j++) at = Math.max(at, face.h[j * face.nu + i]);
        if (at > -0.6 && at < 1.4) put("window_bars", F, uc, (q.v0 + q.v1) / 2 - (BARS[fits.i][1] * fits.k) / 2, at - 0.03, (style * 4 + fits.i + 0.5) / CAT.window_bars.looks, 0, fits.k);
      }
    }
    if (has("rail_towel")) escapes(F);
    // paint: tags on whatever is bare, bigger things on garage doors
    const g = grit(w), P = painter(F, face);
    if (r() < g * (home ? 0.1 : 0.7)) {
      const m = 1 + Math.floor(((len / 7) * r() + r() * 1.6) * (home ? 0.4 : 1));
      for (let t = 0; t < m; t++) P(TAGS[Math.floor(r() ** (home ? 1.6 : 1) * TAGS.length)], (u) => groundAt(w, u, len), 0.2, len - 0.2);
    }
    for (const o of gates) if (r() < g * (home ? 0.09 : 0.45)) P(["tag_spray", "throwup", "buff_patch", "tag_marker", "tag_spray", "stencil"][Math.floor(r() * 6)], () => o[2], o[0] + 0.15, o[1] - 0.15, true);
    const many = g > 1.5 ? Math.ceil(len / 3) : home ? 0 : 1;               // alleys that are known for it are full of them
    for (let t = 0; t < many; t++) if (r() < 0.03 + 0.12 * Math.min(1, g) + (g > 1.5 ? 0.6 : 0)) for (const k of r() < 0.5 ? BIG : [...BIG].reverse()) if (P(k, (u) => groundAt(w, u, len), 0.1, len - 0.1)) break;
    // plants up the front, where nobody has painted
    key = 200000 + kept * 40;
    if (home) for (const o of gates) if (r() < 0.22) over(F, face, o[0], o[1], o[2], len);
    for (let t = 0; t < n; t++) if (r() < (home ? 0.11 : 0.012)) climb(F, face, (u) => groundAt(w, Math.min(len, Math.max(0, u)), len), (len * t) / n + 0.05, (len * (t + 1)) / n - 0.05);
    key = kept;
  }

  /** Something that climbs up bare wall between two places. Bricks, boards and mouldings are nothing to it, windows are. */
  function climb(F: Frame, face: Face, ground: (u: number) => number, a: number, e: number): boolean {
    const kinds = CLIMB.filter(([k]) => CAT[k]?.each), all = kinds.reduce((q, [, p]) => q + p, 0);
    for (let t = 0; t < 26 && all; t++) {
      let p = r() * all;
      const k = (kinds.find(([, q]) => (p -= q) <= 0) ?? kinds[0])[0], c = CAT[k], q = Math.floor(r() * c.looks), size = c.scale[0] + (c.scale[1] - c.scale[0]) * r(), hw = c.each![q][0] * size, hh = c.each![q][2] * size, room = e - a - 2 * hw;
      if (room < 0) continue;
      const u = a + hw + room * r(), y = Math.min(ground(u - hw * 0.4), ground(u + hw * 0.4)) - 0.02;
      const at = face.flat(u - hw * 0.94, u + hw * 0.94, y + 0.4, y + hh * 0.96, 0.13);
      if (Number.isNaN(at) || face.out(u - hw * 0.5, u + hw * 0.5, y + 0.06, y + 0.4) > at + 0.12) continue;
      put(k, F, u, y, at - 0.01, (q + 0.5) / c.looks, 0, size); face.take(u - hw, u + hw, y, y + hh);
      return true;
    }
    return false;
  }

  /** A plant up one side of a garage door (a, e: its sides, foot: its sill) and along above it. */
  function over(F: Frame, face: Face, a: number, e: number, foot: number, len: number): boolean {
    const c = CAT.garage_vine, uc = (a + e) / 2;
    if (!c?.each) return false;
    let head = NaN;                                                         // where the wall comes forward again above the door
    for (let v = foot + 1.7; v < foot + 3.1 && Number.isNaN(head); v += CELL) { const q: number[] = []; for (let u = a + 0.2; u < e - 0.2; u += 0.1) q.push(face.out(u, u + 0.06, v, v + 0.04)); if (q.sort((x, y) => x - y)[q.length >> 1] > -0.06) head = v - foot; }
    const size = Math.max((e - a) / 2 / VINE.half, head / VINE.head);
    if (!(size > 0.8 && size < 1.25)) return false;
    const y = foot + head - VINE.head * size, first = Math.floor(r() * c.looks), low = Math.max(foot + 2.62, foot + head + 0.03), top = foot + head + 0.5;
    const band = Math.max(face.flat(a, e, foot + head + 0.05, Math.min(top, low), 0.3, true), top > low ? face.flat(a, e, low, top, 0.3) : -9);
    if (Number.isNaN(band)) return false;
    for (let t = 0; t < c.looks; t++) {
      const q = (first + t) % c.looks, both = VINE.both.includes(q), s = q % 2 ? -1 : 1, hw = c.each[q][0] * size;
      if (uc - hw < -0.1 || uc + hw > len + 0.1) return false;
      const strip = (m: number) => { const u = uc + m * VINE.stem * size; return face.flat(u - 0.15, u + 0.15, foot + 0.3, foot + head, 0.1); };
      const at = both ? Math.max(strip(-1), strip(1)) : strip(s);
      if (Number.isNaN(at) || (both && Math.abs(strip(-1) - strip(1)) > 0.08)) continue;
      put("garage_vine", F, uc, y, Math.max(at, band - 0.14), (q + 0.5) / c.looks, 0, size); face.take(uc - hw, uc + hw, foot, foot + head + 0.8);
      return true;
    }
    return false;
  }

  /** A wall grown over by creeping fig, as wide and as high as it has got. */
  function overgrown(F: Frame, face: Face, ground: (u: number) => number, a: number, e: number): void {
    const c = CAT.creeping_fig, wide = Math.min(e - a, 4 + 7 * r()), u0 = a + (e - a - wide) * r(), high = 2.2 + 3.2 * r(), lean = (r() - 0.5) * 1.6;
    if (!c?.each || wide < 3) return;
    for (let j = 0, i = 0; j * 1.55 < high; j++) for (let u = u0 + 1 + 0.4 * r(); u < u0 + wide - 0.8; u += 1.35 + 0.4 * r(), i++) {
      const q = [0, 1, 2, 0, 1][Math.floor(r() * 5)], size = c.scale[0] + (c.scale[1] - c.scale[0]) * r(), hw = c.each[q][0] * size, hh = c.each[q][2] * size;
      if (j * 1.55 > high * (1 - 0.6 * Math.abs((u - u0) / wide - 0.5 + 0.2 * lean)) + 0.5 * r()) continue;
      const y = ground(u) - 0.03 + j * 1.55 + (j ? 0.2 * (r() - 0.5) : 0), at = face.flat(u - hw * 0.85, u + hw * 0.85, y + (j ? 0.05 : 0.3), y + hh * 0.9, 0.13);
      if (!Number.isNaN(at)) put("creeping_fig", F, u, y, at - 0.004 * (i % 3), (q + 0.5) / c.looks, 0, size);
    }
  }

  /** What people keep on their fire escapes: pots and chairs where nothing is in the way, washing, planters, lamps and banners on the rail. */
  function escapes(F: Frame): void {
    const to = (x: number, y: number, z: number): number[] => { const dx = x - F.ox, dz = z - F.oz; return [dx * F.tx + dz * F.tz, y, dx * F.nx + dz * F.nz]; };
    const decks: { u0: number; u1: number; y: number }[] = [];
    for (const m of mesh) each(m, (p, q, t) => {                            // the front edge of a deck stands 1 m before the wall and is 6 cm high (fireEscape in parts.ts)
      if (Math.abs(p[2] - 1) + Math.abs(q[2] - 1) + Math.abs(t[2] - 1) > 0.012) return;
      const y0 = Math.min(p[1], q[1], t[1]), y = Math.max(p[1], q[1], t[1]), u0 = Math.min(p[0], q[0], t[0]), u1 = Math.max(p[0], q[0], t[0]);
      if (u1 - u0 > 1.7 && y - y0 > 0.05 && y - y0 < 0.07 && !decks.some((o) => Math.abs(o.y - y) < 0.03 && Math.abs(o.u0 - u0) < 0.2)) decks.push({ u0, u1, y });
    }, to);
    if (!decks.length) return;
    decks.sort((p, q) => p.y - q.y);
    const [ti, tj] = tile.split("_").map(Number), X = ti * 256 + F.ox, Z = tj * 256 + F.oz, china = X > 640 && X < 980 && Z > 1300 && Z < 2080, C = 0.05, nw = 20;
    const POTS = ["geranium_pot", "geranium_pot", "fern_pot", "succulent_bowl", "cactus_pot", "herb_crate", "herb_crate", "jade_pot", "jade_pot", "rosemary_pot", "lavender_pot", "tomato_pot", "snake_plant", "dead_plant", "dead_plant", "dead_plant", "terracotta_stack", "watering_can", "bucket", "milk_crate", "grass_pot", "ivy_pot", "monobloc_chair", "folding_chair", "sleeping_cat", "cooler_box", "storage_tubs", "broom"].filter(has);
    for (const d of decks) {
      const all = r(), nu = Math.ceil((d.u1 - d.u0) / C), full = new Uint8Array(nu * nw);
      if (all > (china ? 0.75 : 0.5)) continue;
      const mark = (u: number, y: number, w: number): void => { const i = Math.floor((u - d.u0) / C), j = Math.floor(w / C); if (y > d.y + 0.03 && y < d.y + 0.75 && i >= 0 && i < nu && j >= 0 && j < nw) full[j * nu + i] = 1; };
      for (const m of mesh) each(m, (p, q, t) => {
        if (Math.min(p[1], q[1], t[1]) > d.y + 0.75 || Math.max(p[1], q[1], t[1]) < d.y + 0.03 || Math.max(p[2], q[2], t[2]) < 0 || Math.max(p[0], q[0], t[0]) < d.u0 || Math.min(p[0], q[0], t[0]) > d.u1) return;
        const e = Math.max(Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]), Math.hypot(t[0] - p[0], t[1] - p[1], t[2] - p[2])), n = Math.min(120, Math.ceil(e / 0.04));
        for (let i = 0; i <= n; i++) for (let j = 0; j <= n - i; j++) { const a = i / n, c = j / n; mark(p[0] + (q[0] - p[0]) * a + (t[0] - p[0]) * c, p[1] + (q[1] - p[1]) * a + (t[1] - p[1]) * c, p[2] + (q[2] - p[2]) * a + (t[2] - p[2]) * c); }
      }, to);
      // on the rail
      const at: [number, number][] = [];
      for (const [k, chance] of [["rail_towel", china ? 0.6 : 0.34], ["rail_towel", china ? 0.4 : 0.1], ["rail_box", 0.26], ["rail_lights", 0.09], ["rail_banner", 0.06]] as const) {
        if (!has(k) || r() > chance) continue;
        const look = Math.floor(r() * CAT[k].looks), half = CAT[k].half?.[look] ?? CAT[k].max[0];
        for (let t = 0; t < 6; t++) {
          const lo = d.u0 + half + 0.08, hi = d.u1 - half - 0.08, u = lo + (hi - lo) * r();
          if (hi < lo || at.some(([p, h]) => Math.abs(p - u) < h + half + 0.05)) continue;
          at.push([u, half]); put(k, F, u, d.y + 0.915, 0.97, (look + 0.5) / CAT[k].looks);
          break;
        }
      }
      // on the deck
      const pots = r() < 0.62 ? 1 + Math.floor(3.4 * r()) : 0, same = POTS[Math.floor(r() * POTS.length)];
      for (let n = 0; n < pots; n++) {
        const k = r() < 0.4 ? same : POTS[Math.floor(r() * POTS.length)], c = CAT[k], hu = Math.max(c.max[0], -c.min[0]), hw = Math.max(c.max[2], -c.min[2]);
        if (hw > 0.4 || hu > 0.5) continue;
        for (let t = 0; t < 14; t++) {
          const u = d.u0 + hu + 0.04 + (d.u1 - d.u0 - 2 * hu - 0.08) * r(), w = r() < 0.6 ? 0.92 - hw - 0.03 * r() : 0.06 + hw + (0.84 - 2 * hw) * r();
          const i0 = Math.floor((u - hu - d.u0) / C), i1 = Math.floor((u + hu - d.u0) / C), j0 = Math.floor((w - hw) / C), j1 = Math.floor((w + hw) / C);
          let free = i0 >= 0 && i1 < nu && j0 >= 0 && j1 < nw - 1;
          for (let j = j0; free && j <= j1; j++) for (let i = i0; i <= i1; i++) if (full[j * nu + i]) { free = false; break; }
          if (!free) continue;
          for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) full[j * nu + i] = 1;
          put(k, F, u, d.y - 0.004, w, undefined, (r() - 0.5) * 0.7);
          break;
        }
      }
    }
  }

  /** How much is painted on walls here, 0..1. */
  function grit(w: Wall): number {
    const [i, j] = tile.split("_").map(Number), x = i * 256 + w.x0, z = j * 256 + w.z0;
    let g = PAINT.base;
    for (const [gx, gz, R, a] of PAINT.grit) { const t = Math.min(1, Math.max(0, 1.5 - Math.hypot(x - gx, z - gz) / R / 0.8)); g += (a - g) * t; }
    return g;
  }

  /** Puts a work on bare wall between two places if there is room for the look that comes up, or for another one. */
  function painter(F: Frame, face: Face) {
    return (k: string, ground: (u: number) => number, a: number, e: number, door = false): boolean => {
      const c = CAT[k];
      if (!c?.box) return false;
      for (let t = 0; t < 14; t++) {
        const q = Math.floor(r() * c.looks), [x0, y0, x1, y1] = c.box[q], m = c.mount ?? [1, 1], room = e - a - (x1 - x0), up = m[0] + (m[1] - m[0]) * r();
        if (room < 0) continue;
        const X = F.x(e - room / 2, 0) + 256 * Number(tile.split("_")[0]), Z = F.z(e - room / 2, 0) + 256 * Number(tile.split("_")[1]), far = k.startsWith("mural") || k === "piece" ? 160 : 45;
        if (t < 12 && painted.some((p) => p[0] === k && p[1] === q && Math.hypot(p[2] - X, p[3] - Z) < far)) continue;
        const u = a + x1 + room * r(), foot = Math.max(ground(u - x1), ground(u - x0)), y = Math.max(ground(u) + up, foot + 0.06 - y0);
        const at = face.flat(u - x1 - 0.03, u - x0 + 0.03, y + y0 - 0.02, y + y1 + 0.03, door ? 0.05 : 0.03, door);
        if (Number.isNaN(at)) continue;
        put(k, F, u, y, at, (q + 0.5) / c.looks);
        painted.push([k, q, X, Z]);
        face.take(u - x1 - 0.06, u - x0 + 0.06, y + y0 - 0.05, y + y1 + 0.05);
        return true;
      }
      return false;
    };
  }

  /** A bare wall beside an alley or a parking lot: murals, pieces, tags. */
  function side(w: Wall, len: number): void {
    const F = Frame.between(w.x0, w.z0, w.x1, w.z1), mx = (w.x0 + w.x1) / 2, mz = (w.z0 + w.z1) / 2;
    const s = PAINT.walls[tile]?.find(([x0, z0, x1, z1]) => { const l = Math.hypot(x1 - x0, z1 - z0), tx = (x1 - x0) / l, tz = (z1 - z0) / l, d = (mx - x0) * tx + (mz - z0) * tz;
      return d > 0 && d < l && Math.abs((mx - x0) * tz - (mz - z0) * tx) < 0.5 && Math.abs(F.tx * tx + F.tz * tz) > 0.99; });
    if (!s) return;
    const kept = key;
    key = 300000 + kept * 40 + 700 * ++sides;
    const [x0, z0, x1, z1, ya, yb] = s, l = Math.hypot(x1 - x0, z1 - z0), run = (u: number) => { const d = ((F.x(u, 0) - x0) * (x1 - x0) + (F.z(u, 0) - z0) * (z1 - z0)) / l / l; return ya + (yb - ya) * Math.min(1, Math.max(0, d)); };
    const to = (x: number, y: number, z: number): number[] => { const dx = x - F.ox, dz = z - F.oz; return [dx * F.tx + dz * F.tz, y, dx * F.nx + dz * F.nz]; };
    const look = (face: Face): void => { for (const m of mesh) each(m, (p, q, t) => face.tri(p, q, t, m.name === "facade_glass" ? 1 : 0), to); };
    // a sheet of vinyl, tied up where one sees it from the street or a lot; not on somebody's own house
    let sheet: number[] | null = null;
    const B = CAT.wall_banner, once = 290000 + 40 * sides, any = (i: number) => rnd(b.seed, once + i);
    if (B && b.use !== "house" && len > 5 && any(0) < 0.3) {
      const g0 = Math.min(ya, yb), face = new Face(0, g0 + 3.2, len, 5.4, CELL, -0.6, 1.5), m = B.mount ?? [3.6, 6.5];
      look(face);
      for (let t = 0; t < 10 && !sheet; t++) {
        const q = Math.floor(any(1 + 3 * t) * B.looks), half = B.half?.[q] ?? B.max[0], room = len - 2 * half - 0.4;
        if (room < 0) continue;
        const u = half + 0.2 + room * any(2 + 3 * t), y = run(u) + m[0] + (m[1] - m[0]) * any(3 + 3 * t) ** 1.6, X = F.x(u, 0) + 256 * Number(tile.split("_")[0]), Z = F.z(u, 0) + 256 * Number(tile.split("_")[1]);
        if (painted.some((p) => p[0] === "wall_banner" && Math.hypot(p[2] - X, p[3] - Z) < (p[1] === q ? 400 : 60))) continue;
        const at = face.flat(u - half - 0.05, u + half + 0.05, y - 0.08, y + B.max[1] + 0.05, 0.03);
        if (Number.isNaN(at)) continue;
        put("wall_banner", F, u, y, at, (q + 0.5) / B.looks);
        painted.push(["wall_banner", q, X, Z]);
        sheet = [u - half - 0.1, u + half + 0.1, y - 0.1, y + B.max[1] + 0.1];
      }
    }
    const g = grit(w), n = Math.max(1, Math.round(len / 10)), before = rows.length;
    if (r() < 0.12 + 0.6 * g) {
      const g0 = Math.min(ya, yb), face = new Face(0, g0 - 0.1, len, Math.min(8, part1(b) - g0 + 0.2), CELL, -0.6, 1.5);
      look(face);
      if (sheet) face.take(sheet[0], sheet[1], sheet[2], sheet[3]);
      const P = painter(F, face);
      for (let t = 0; t < (g > 1.5 ? Math.ceil(len / 2.5) : 1); t++) if (r() < 0.45 * Math.max(1, g)) for (const k of r() < 0.6 ? BIG : [BIG[1], BIG[0], BIG[2]]) if (P(k, run, 0.2, len - 0.2)) break;
      if (r() < 0.5) P(r() < 0.35 ? "piece" : "throwup", run, 0.15, len - 0.15);
      for (let t = 0; t < n * 2; t++) if (r() < 0.25 + 0.5 * g) P(r() < 0.25 ? "throwup" : TAGS[Math.floor(r() * TAGS.length)], run, 0.15, len - 0.15);
    }
    // and what grows there
    key = 2000000 + kept * 40 + 700 * sides;
    const wild = r();
    if (!sheet && g < 1.5 && wild < (home ? 0.17 : 0.1)) {
      const face = new Face(0, Math.min(ya, yb) - 0.1, len, Math.min(8, part1(b) - Math.min(ya, yb) + 0.2), CELL, -0.6, 1.5);
      look(face);
      if (rows.length === before) { if (wild < 0.05) overgrown(F, face, run, 0.1, len - 0.1); else for (let t = 0; t < n; t++) if (r() < 0.6) climb(F, face, run, (len * t) / n + 0.05, (len * (t + 1)) / n - 0.05); }
    }
    key = kept;
  }

  function roof(part: Building["parts"][number]): void {
    if ((part.roof && part.roof.type !== "flat") || b.style === "church" || b.style === "shed") return;
    const R = part.ring, y = part.y1;
    let a = 0, x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9, best = 0, dir = 0;
    for (let i = 0; i < R.length; i += 2) {
      const j = (i + 2) % R.length, l = Math.hypot(R[j] - R[i], R[j + 1] - R[i + 1]);
      a += R[i] * R[j + 1] - R[j] * R[i + 1];
      if (l > best) { best = l; dir = Math.atan2(R[j] - R[i], R[j + 1] - R[i + 1]); }
      x0 = Math.min(x0, R[i]); x1 = Math.max(x1, R[i]); z0 = Math.min(z0, R[i + 1]); z1 = Math.max(z1, R[i + 1]);
    }
    const area = Math.abs(a) / 2;
    if (area < 30 || (x1 - x0) * (z1 - z0) > 90000) return;
    // seen from above, turned so that the longest wall is one of the axes
    const c = Math.cos(dir), t = Math.sin(dir), to = (x: number, z: number) => [x * t + z * c, x * c - z * t];
    let u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
    for (let i = 0; i < R.length; i += 2) { const [u, v] = to(R[i], R[i + 1]); u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v); }
    const face = new Face(u0, v0, u1 - u0, v1 - v0, RCELL, y - 0.3, y + 8);
    for (const m of mesh) each(m, (p, q, w) => face.tri(p, q, w, 0), (x, h, z) => { const [u, v] = to(x, z); return [u, v, h]; });
    const kinds = Object.entries(CAT).filter(([k, q]) => q.places.roof > 0 && !q.mount && !/planter|_pot|stack/.test(k)), used: Record<string, number> = {};
    const want = Math.min(26, Math.round((area / (home ? 34 : 48)) * (0.5 + r()) + 0.6));
    for (let i = 0; i < want; i++) {
      let sum = 0;
      const weight = (k: string, q: Kind) => {
        if (y - b.base < 7 && /cell_antenna|radio_mast|big_dish|water_tank|cooling_tower/.test(k)) return 0; // the roof of a kiosk or a pavilion doesn't bear these
        const big = /air_handler|roof_duct|water_tank|cell_antenna|exhaust_fan/.test(k), small = /chimney|flue|turbine|tv_antenna|skylight|roof_vent|solar/.test(k);
        return ((q.places.roof * (home ? (big ? 0.04 : small ? 1.5 : 0.8) : big ? 1 : 0.6)) * (k === "water_tank" ? 0.12 : k === "roof_hatch" ? 0.4 : 1)) / (1 + 1.5 * (used[k] ?? 0));
      };
      for (const [k, q] of kinds) sum += weight(k, q);
      let p = r() * sum;
      const [k, q] = kinds.find(([n, m]) => (p -= weight(n, m)) <= 0) ?? kinds[0];
      const turn = Math.floor(r() * 4), wx = q.max[0] - q.min[0], wz = q.max[2] - q.min[2], [wu, wv] = turn % 2 ? [wx, wz] : [wz, wx];
      for (let n = 0; n < 6; n++) {
        const u = u0 + 0.4 + wu / 2 + (u1 - u0 - 0.8 - wu) * r(), v = v0 + 0.4 + wv / 2 + (v1 - v0 - 0.8 - wv) * r();
        if (Number.isNaN(face.flat(u - wu / 2 - 0.1, u + wu / 2 + 0.1, v - wv / 2 - 0.1, v + wv / 2 + 0.1, 0.06))) continue;
        const h = face.flat(u - 0.1, u + 0.1, v - 0.1, v + 0.1, 0.06);
        if (Math.abs(h - y) > 0.25) continue;
        face.take(u - wu / 2 - 0.3, u + wu / 2 + 0.3, v - wv / 2 - 0.3, v + wv / 2 + 0.3);
        used[k] = (used[k] ?? 0) + 1;
        rows.push([k, Math.floor(r() * q.looks), r3(u * t + v * c), r3(h), r3(u * c - v * t), r3(dir + (turn * Math.PI) / 2), 1]);
        count[k] = (count[k] ?? 0) + 1;
        break;
      }
    }
  }
}

const part1 = (b: Building) => Math.max(...b.parts.map((p) => p.y1));
const res: Record<string, Row[]> = {}, files = readdirSync(dir).filter((n) => n.endsWith(".json")).sort().filter((_, i) => i % Number(shards) === Number(shard));
let bad = 0;
for (const f of files) {
  const rows: Row[] = (res[f.slice(0, -5)] = []);
  for (const b of (JSON.parse(readFileSync(`${dir}/${f}`, "utf8")) as TileJson).buildings) {
    if (b.landmark) continue;
    try { building(b, rows, f.slice(0, -5)); } catch (e) { if (!bad++) console.error(b.id, e); }
  }
}
writeFileSync(out, JSON.stringify(res));
console.log(shard, Object.values(res).reduce((a, q) => a + q.length, 0), "things,", bad, "failed", process.env.VERBOSE ? JSON.stringify(count) : "");
