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
  half?: number[] }
type Row = [string, number, number, number, number, number, number];
const [dir, catPath, out, shard, shards] = process.argv.slice(2);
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
  /** Level of the surface under a rectangle if it is flat and bare there, else NaN. */
  flat(u0: number, u1: number, v0: number, v1: number, tol: number): number {
    const i0 = Math.floor((u0 - this.u0) / this.cell), i1 = Math.ceil((u1 - this.u0) / this.cell) - 1, j0 = Math.floor((v0 - this.v0) / this.cell), j1 = Math.ceil((v1 - this.v0) / this.cell) - 1;
    if (i0 < 0 || j0 < 0 || i1 >= this.nu || j1 >= this.nv) return NaN;
    let lo = 1e9, hi = -1e9;
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const k = j * this.nu + i, w = this.h[k];
      if (this.glass[k] || w < this.lo) return NaN;
      if (w < lo) lo = w; if (w > hi) hi = w;
      if (hi - lo > tol) return NaN;
    }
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

const has = (k: string) => k in CAT, HOME = new Set(["flats", "apartments", "house"]), SHOP = new Set(["mixed", "retail"]);
const count: Record<string, number> = {};

function building(b: Building, rows: Row[]): void {
  const doors: Opening[] = [], shops: ShopSpot[] = [];
  probe.on = (o) => doors.push(o);
  shopProbe.on = (o) => shops.push(o);
  const s = new Sink(6000);
  buildBuilding(s, b, 0);
  probe.on = shopProbe.on = null;
  const mesh = s.finish();
  let key = 5000;
  const r = () => rnd(b.seed, key++), home = HOME.has(b.use), shop = SHOP.has(b.use);
  const put = (k: string, F: Frame, u: number, y: number, w: number, look = r(), turn = 0): void => {
    const c = CAT[k];
    rows.push([k, Math.min(c.looks - 1, Math.floor(look * c.looks)), r3(F.x(u, w)), r3(y), r3(F.z(u, w)), r3(Math.atan2(F.nx, F.nz) + turn), 1]);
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
    // ---- round the doors
    for (const o of doors) {
      if (o.F.nx * F.nx + o.F.nz * F.nz < 0.97) continue;
      const p = [o.u0, o.u1].map((u) => { const x = o.F.x(u, 0) - F.ox, z = o.F.z(u, 0) - F.oz; return [x * F.tx + z * F.tz, x * F.nx + z * F.nz]; });
      const a = Math.min(p[0][0], p[1][0]), e = Math.max(p[0][0], p[1][0]);
      if (a < -0.3 || e > len + 0.3 || Math.abs(p[0][1]) > 1.4) continue;
      if (o.kind === "garage") face.take(a, e, o.foot - 0.2, o.foot + 2.6);     // nothing on the door itself
      else face.take(a, e, o.y - 0.1, o.y + 2.2);
      const beside = (k: string, chance: number, first = r() < 0.5 ? -1 : 1, up = mount(k), look?: number): number => {
        if (!has(k) || r() > chance) return 0;
        const c = CAT[k], half = (c.max[0] - c.min[0]) / 2;
        for (let t = 0; t < 9; t++) for (const q of [first, -first]) if (fix(k, (q < 0 ? a - 0.1 - half - t * 0.07 : e + 0.1 + half + t * 0.07), (o.kind === "garage" ? o.foot : o.y) + up, look)) return q;
        return 0;
      };
      if (o.kind === "garage") {
        beside("wall_sign", 0.34); beside("flood_light", 0.12); beside("porch_lamp", 0.16); beside("camera", 0.05); beside("house_number", 0.1);
        continue;
      }
      const side = r() < 0.5 ? -1 : 1, lamp = r();
      if (home || r() < 0.4) {
        const q = beside("porch_lamp", home ? 0.78 : 0.3, side, undefined, lamp);
        if (q && r() < 0.24) beside("porch_lamp", 1, -q, undefined, lamp);
      }
      beside("house_number", home ? 0.93 : 0.55, -side);
      if (b.units > 3) { beside("intercom", 0.85, side); beside("letter_box", 0.2); } else if (home) { beside("doorbell", 0.85, side); if (!beside("letter_box", 0.5)) beside("mail_slot", 0.35); }
      beside("camera", 0.1); beside("key_box", 0.07); beside("wall_plaque", 0.02); beside("wall_sign", home ? 0.05 : 0.12);
      if (shop) { beside("menu_case", 0.16); beside("wall_ashtray", 0.08); }
    }
    // ---- over shop fronts
    for (const o of shops) {
      if (o.F.nx * F.nx + o.F.nz * F.nz < 0.97) continue;
      const at = (u: number) => { const x = o.F.x(u, 0) - F.ox, z = o.F.z(u, 0) - F.oz; return x * F.tx + z * F.tz; };
      const a = Math.min(at(o.u0), at(o.u1)), e = Math.max(at(o.u0), at(o.u1)), out = (o.F.x(o.u0, 0) - F.ox) * F.nx + (o.F.z(o.u0, 0) - F.oz) * F.nz, wide = e - a;
      if (a < -0.3 || e > len + 0.3 || Math.abs(out) > 1.4 || wide < 1.4) continue;
      const kinds = ["awning_slope", "awning_slope", "awning_slope", "awning_dome", "steel_canopy"].filter((k) => has(k) && CAT[k].half);
      if (o.awning && kinds.length && o.head - o.ground > 2.95) {
        const k = kinds[Math.floor(r() * kinds.length)], n = Math.max(1, Math.ceil((wide - 0.35) / 4.02)), room = wide / n;
        // the widest look that fits, now and then one a size smaller
        const fits = CAT[k].half!.map((h, i) => [h * 2, i]).filter(([w]) => w < room + 0.12).sort((p, q) => q[0] - p[0]), q = fits[Math.min(fits.length - 1, r() < 0.3 ? 1 : 0)];
        if (q && q[0] > room * 0.45) for (let i = 0; i < n; i++) put(k, F, a + room * (i + 0.5), o.head + 0.02, out + 0.01, (q[1] + 0.5) / CAT[k].looks);
      }
      const hang = (k: string): boolean => {
        if (!has(k)) return false;
        for (let t = 0; t < 8; t++) {
          const u = (r() < 0.5 ? a - 0.35 * r() : e + 0.35 * r()), y = groundAt(w, Math.min(len, Math.max(0, u)), len) + mount(k), w0 = face.flat(u - 0.12, u + 0.12, y - 0.12, y + 0.12, 0.03);
          if (Number.isNaN(w0) || w0 > 0.35) continue;
          put(k, F, u, y, w0); face.take(u - 0.15, u + 0.15, y - 0.6, y + 0.3);
          return true;
        }
        return false;
      };
      if (r() < 0.36) { const t = r(); hang(t < 0.36 ? "blade_round" : t < 0.7 ? "blade_board" : t < 0.95 ? "blade_box" : "street_clock"); }
      else if (r() < 0.03) hang("green_cross");
      if (!o.sign && has("shop_letters") && r() < 0.6) {
        for (let t = 0; t < 6; t++) { const u = (a + e) / 2 + (r() - 0.5) * 0.3; if (fix("shop_letters", u, groundAt(w, u, len) + mount("shop_letters"))) break; }
      }
      if (r() < 0.05) any("neon_shape", 1, a - 0.8, e + 0.8);
    }
    // ---- pipes, meters and what installers leave
    const edge = r() < 0.5 ? 0.13 : len - 0.13;
    if (has("downspout") && r() < (res() ? 0.42 : 0.3)) { const look = r(); for (const u of [edge, len - edge]) if (fix("downspout", u, groundAt(w, u, len), look)) break; }
    const n = Math.max(1, Math.round(len / 9));
    for (let q = 0; q < n; q++) {
      const a = (len * q) / n + 0.1, e = (len * (q + 1)) / n - 0.1;
      any("crawl_vent", home ? 0.5 : 0.12, a, e); any("gas_meter", home ? 0.16 : 0.08, a, e); any("electric_meter", 0.09, a, e); any("phone_box", 0.24, a, e);
      any("conduit_run", 0.15, a, e); any("hose_tap", 0.17, a, e); any("dryer_vent", home ? 0.2 : 0.04, a, e); any("outdoor_socket", 0.09, a, e);
      any("cable_coil", 0.16, a, e); any("sat_dish", home ? 0.05 : 0.02, a, e); any("wall_sign", 0.05, a, e);
      if (b.stories >= 4 || (!home && b.stories >= 2)) { if (any("fire_connection", 0.45, a, e)) any("sprinkler_bell", 0.7, a, e); }
      if (!home) { any("alarm_box", 0.3, a, e); any("camera", 0.28, a, e); any("flood_light", 0.2, a, e); any("vent_hood", 0.07, a, e); }
      if (home && r() < 0.14) any(["bougainvillea", "ivy_wall", "jasmine_wall"][Math.floor(r() * 3)], 1, a, e);
      any("flag_pole", home ? 0.035 : 0.05, a, e);
      if (shop) {
        if (r() < 0.16) { const look = r(), y = 2.9 + 0.5 * r(), m = 2 + Math.floor((e - a) / 2.2); for (let t = 0; t < m; t++) { const u = a + ((e - a) * (t + 0.5)) / m; fix("barn_lamp", u, groundAt(w, u, len) + y, look); } }
        if (r() < 0.07) { const look = r(); for (const u of [a + 0.6, e - 0.6]) fix("hanging_basket", u, groundAt(w, u, len) + 2.75, look); }
        any("string_lights", 0.08, a, e);
      }
    }
    // ---- at the windows
    const boxes = home && r() < 0.11, cool = b.units > 3 ? 0.035 : 0.012, look = r();
    for (const q of face.windows()) {
      const wide = q.u1 - q.u0, uc = (q.u0 + q.u1) / 2, y = q.v0 - groundAt(w, uc, len);
      if (wide > 0.72 && wide < 1.35 && q.v1 - q.v0 > 0.9 && y > 2.6) {
        if (has("window_ac") && r() < cool) { put("window_ac", F, uc, q.v0 + 0.3, q.w + 0.02); face.take(q.u0, q.u1, q.v0, q.v1); continue; }
        if (has("flower_box") && boxes && r() < 0.75) {
          let at = -1e9;
          const i0 = Math.floor((uc - 0.5) / CELL), i1 = Math.floor((uc + 0.5) / CELL), j0 = Math.floor((q.v0 - 0.55 - face.v0) / CELL), j1 = Math.floor((q.v0 - 0.12 - face.v0) / CELL);
          for (let j = Math.max(0, j0); j <= j1; j++) for (let i = Math.max(0, i0); i <= Math.min(face.nu - 1, i1); i++) at = Math.max(at, face.h[j * face.nu + i]);
          if (at > -0.6 && at < 1.3) put("flower_box", F, uc, q.v0 - 0.3, at, Math.min(0.999, look + 0.2 * r()));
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
      if (r() < 0.035) { const m = mount("barber_pole"); for (let t = 0; t < 9; t++) { const u = a + (e - a) * r(); if (fix("barber_pole", u, groundAt(w, u, len) + m)) break; } }
    }
    any("poster_layers", home ? 0.004 : shop ? 0.05 : 0.09);
    if (home) { any("wind_chime", 0.02); any("trellis", 0.025); any("vine_fence", 0.02); }
    key = kept;
  }

  function res(): boolean {
    return home;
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
    try { building(b, rows); } catch (e) { if (!bad++) console.error(b.id, e); }
  }
}
writeFileSync(out, JSON.stringify(res));
console.log(shard, Object.values(res).reduce((a, q) => a + q.length, 0), "things,", bad, "failed", JSON.stringify(count));
