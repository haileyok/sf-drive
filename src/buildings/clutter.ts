/** What stands on flat roofs: stair heads, lift rooms, vents, skylights, water tanks, air handling, solar panels. */
import type { Ctx } from "./building";
import { L, SASH, USE } from "./layers";
import { F_BACK, F_FRONT, F_LEFT, F_RIGHT, F_TOP, Frame, type Mat } from "./sink";
import type { Style } from "./types";

const FIVE = F_FRONT | F_TOP | F_LEFT | F_RIGHT | F_BACK;

export function inside(ring: number[], x: number, z: number): boolean {
  let c = false;
  for (let i = 0, j = ring.length - 2; i < ring.length; j = i, i += 2) {
    const az = ring[i + 1], bz = ring[j + 1];
    if (az > z !== bz > z && x < ((ring[j] - ring[i]) * (z - az)) / (bz - az) + ring[i]) c = !c;
  }
  return c;
}

const METAL: Mat = { layer: L.trim, r: 150, g: 153, b: 154, wear: 0.5 }, DARK: Mat = { layer: L.trim, r: 70, g: 72, b: 74, wear: 0.5 };

export function clutter(x: Ctx, ring: number[], y: number, area: number): void {
  const { s, b, c, r, lod } = x, st: Style = b.style, hi = lod === 0;
  // axis: the longest wall
  let bl = -1, ax = 1, az = 0, cx = 0, cz = 0;
  const n = ring.length / 2;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n, dx = ring[j * 2] - ring[i * 2], dz = ring[j * 2 + 1] - ring[i * 2 + 1], l = Math.hypot(dx, dz);
    if (l > bl) { bl = l; ax = dx / l; az = dz / l; }
    cx += ring[i * 2] / n; cz += ring[i * 2 + 1] / n;
  }
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
  for (let i = 0; i < n; i++) { const dx = ring[i * 2] - cx, dz = ring[i * 2 + 1] - cz, u = dx * ax + dz * az, v = dx * az - dz * ax; u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v); }
  /** Frame whose (0, 0) is the middle of an object of size w x d that fits on the roof; tries a few places. */
  const spot = (key: number, w: number, d: number, m = 0.7): Frame | null => {
    for (let t = 0; t < 4; t++) {
      const u = u0 + m + w / 2 + (u1 - u0 - 2 * m - w) * r(key + t * 2), v = v0 + m + d / 2 + (v1 - v0 - 2 * m - d) * r(key + t * 2 + 1);
      if (!(u1 - u0 > w + 2 * m) || !(v1 - v0 > d + 2 * m)) return null;
      const X = cx + ax * u + az * v, Z = cz + az * u - ax * v;
      let ok = true;
      for (const [p, q] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) { const pu = p * (w / 2 + 0.3), pv = q * (d / 2 + 0.3); if (!inside(ring, X + ax * pu + az * pv, Z + az * pu - ax * pv)) ok = false; }
      if (ok) return new Frame(X, Z, ax, az, 1);
    }
    return null;
  };
  const box = (F: Frame, w: number, d: number, h: number, m: Mat, at = y) => { s.use(m); s.box(F, -w / 2, w / 2, at - 0.02, at + h, -d / 2, d / 2, FIVE); };
  const res = st === "victorian" || st === "edwardian" || st === "marina" || st === "midcentury" || st === "modern_res";
  const body: Mat = { ...c.body, wear: 0.5 };
  if (st === "shed" || st === "church") return;
  // stair head
  if ((res ? r(600) < 0.22 : true) && area > 70) {
    const w = 2.4, d = 3.2 + (res ? 0 : 1.2 * r(601)), F = spot(610, w, d);
    if (F) { box(F, w, d, 2.35, body); s.use(DARK); if (hi) s.front(F, -0.45, 0.45, y, y + 2.05, d / 2 + 0.012); }
  }
  if (!res && b.stories >= 4 && area > 130) {
    // lift machine room, on tall towers a whole mechanical storey
    const big = b.stories > 9, w = big ? Math.min(14, (u1 - u0) * 0.45) : 3.6, d = big ? Math.min(12, (v1 - v0) * 0.45) : 3.2, F = spot(630, w, d);
    if (F) {
      const h = big ? 4.6 : 3.1;
      box(F, w, d, h, big && r(631) < 0.5 ? { layer: L.corr, r: 150, g: 152, b: 152, wear: 0.4 } : body);
      if (hi && big) { s.use(DARK); for (let i = 0; i < 3; i++) s.front(F, -w * 0.4 + i * w * 0.28, -w * 0.4 + i * w * 0.28 + w * 0.2, y + 1.2, y + h - 0.8, d / 2 + 0.02); }
    }
  }
  if ((st === "apartment_old" || st === "commercial_old" || st === "warehouse") && area > 200 && r(640) < 0.3) {
    // wooden water tank on legs
    const F = spot(642, 3.2, 3.2);
    if (F) {
      s.use(DARK);
      for (const [p, q] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) s.bar(F.x(p * 1.1, q * 1.1), y, F.z(p * 1.1, q * 1.1), F.x(p * 0.95, q * 0.95), y + 2.2, F.z(p * 0.95, q * 0.95), 0.14);
      box(F, 2.6, 2.6, 0.15, DARK, y + 2.2);
      s.layer = L.slat; s.r = 190; s.g = 172; s.b = 150; s.wear = 0.8;
      s.shaft(F.x(0, 0), F.z(0, 0), 1.35, 1.3, y + 2.35, y + 4.9, hi ? 16 : 8);
      s.use(DARK);
      s.shaft(F.x(0, 0), F.z(0, 0), 1.5, 0.05, y + 4.9, y + 5.7, hi ? 16 : 8);
    }
  }
  if (lod > 1) return;
  if (!res && area > 160) {
    const m = Math.min(7, 1 + Math.floor((area / 260) * (0.6 + r(650))));
    for (let i = 0; i < m; i++) {
      const w = 1.3 + 2.2 * r(652 + i * 11), d = 1.1 + 1.1 * r(653 + i * 11), F = spot(655 + i * 11, w, d);
      if (!F) continue;
      const h = 0.9 + 0.9 * r(654 + i * 11);
      box(F, w, d, h, METAL, y + 0.25);
      if (hi) { s.use(DARK); s.front(F, -w * 0.42, w * 0.42, y + 0.4, y + 0.1 + h, d / 2 + 0.015); s.shaft(F.x(-w * 0.2, 0), F.z(-w * 0.2, 0), d * 0.32, d * 0.32, y + 0.25 + h, y + 0.4 + h, 12, true); }
      if (hi && r(656 + i * 11) < 0.5) { s.use(METAL); s.bar(F.x(w / 2, 0), y + 0.6, F.z(w / 2, 0), F.x(w / 2 + 2.4, 0), y + 0.6, F.z(w / 2 + 2.4, 0), 0.4); }
    }
  }
  if (!hi) return;
  const vents = res ? 2 + Math.floor(r(700) * 3) : Math.min(9, 2 + Math.floor(area / 110));
  for (let i = 0; i < vents; i++) {
    const F = spot(710 + i * 9, 0.4, 0.4, 0.5);
    if (!F) continue;
    const t = r(711 + i * 9);
    if (t < 0.6) { s.use(METAL); s.shaft(F.x(0, 0), F.z(0, 0), 0.06, 0.06, y, y + 0.4 + 0.5 * t, 7, true); }
    else if (t < 0.85) { s.use(METAL); s.shaft(F.x(0, 0), F.z(0, 0), 0.1, 0.1, y, y + 0.8, 8); s.shaft(F.x(0, 0), F.z(0, 0), 0.17, 0.05, y + 0.8, y + 0.95, 8, true); }
    else { s.layer = L.brickred; s.r = 225; s.g = 212; s.b = 205; s.wear = 0.7; s.box(F, -0.35, 0.35, y, y + 1.5, -0.3, 0.3, FIVE); s.use(DARK); s.box(F, -0.4, 0.4, y + 1.5, y + 1.6, -0.35, 0.35, FIVE); }
  }
  if (r(760) < (res ? 0.4 : 0.55)) {
    const w = 1.2, d = 1.8, F = spot(762, w, d);
    if (F) {
      s.use(METAL);
      s.box(F, -w / 2, w / 2, y, y + 0.28, -d / 2, d / 2, FIVE & ~F_TOP);
      s.layer = L.trim; s.r = 196; s.g = 206; s.b = 208; s.wear = 0.3;
      s.flat(F, -w / 2, w / 2, -d / 2, d / 2, y + 0.28, true);
    }
  }
  if (res && r(780) < 0.2 && area > 60) {
    // solar panels, tilted south
    const F0 = spot(782, 5.2, 3.6);
    if (F0) {
      const F = new Frame(F0.ox, F0.oz, 1, 0, 1); // +w = south
      s.layer = L.trim; s.r = 22; s.g = 26; s.b = 40; s.wear = 0;
      for (let j = 0; j < 2; j++) for (let i = 0; i < 4; i++) {
        const a = -2.2 + i * 1.08, e = a + 1.02, w0 = 1.5 - j * 1.75, w1 = w0 - 1.6;
        s.quad(F.x(a, w0), y + 0.2, F.z(a, w0), F.x(a, w1), y + 0.5, F.z(a, w1), F.x(e, w1), y + 0.5, F.z(e, w1), F.x(e, w0), y + 0.2, F.z(e, w0));
      }
    }
  }
  void SASH; void USE;
}
