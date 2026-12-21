import { DEEP_ROOMS, FURNITURE, LOOKS, SHOP_KINDS } from "./layers";
import type { Frame, Sink } from "./sink";

/*
 * What stands and hangs in the shops one looks into from close by, as geometry (assets/facades/furniture.bin, made by blender/facades/furniture.py and pack_rooms.py): some
 * thousand corners for each of the 19 rooms, with the light of the day and of the lamps in them. The panes show the bare room behind it (`F_SHELL`, window.ts).
 */

interface Group { v: number; nv: number; i: number; ni: number; lo: [number, number, number]; hi: [number, number, number] }
interface Room { W: number; H: number; D: number; groups: Group[]; pos: Int16Array; nor: Int8Array; tint: Uint8Array; light: Uint8Array; index: Uint16Array }

let rooms: Room[] | null = null, coming: Promise<void> | null = null;

/** Has the file come, once. Shops made before it is there, or if it never comes, are bare but for what stands in their windows. */
export function furnish(url: string): Promise<void> {
  return (coming ??= (async () => {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: ${r.status}`);
    rooms = parse(await r.arrayBuffer());
  })().catch((e) => { console.warn("no furniture:", e); }));
}

export function parse(buf: ArrayBuffer): Room[] {
  const n = new DataView(buf).getUint32(0, true), list = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))) as { box: number[]; n: number; m: number; groups: number[][] }[];
  let at = 4 + n;
  const next = (bytes: number) => { const a = at; at += (bytes + 3) & ~3; return a; };
  const out = list.map((h) => ({
    W: h.box[0], H: h.box[1], D: h.box[2], groups: h.groups.map((g) => ({ v: g[0], nv: g[1], i: g[2], ni: g[3], lo: [g[4], g[6], g[8]], hi: [g[5], g[7], g[9]] }) as Group),
    pos: new Int16Array(buf, next(h.n * 6), h.n * 3), nor: new Int8Array(buf, next(h.n * 3), h.n * 3), tint: new Uint8Array(buf, next(h.n * 3), h.n * 3), light: new Uint8Array(buf, next(h.n * 2), h.n * 2), index: new Uint16Array(buf, next(h.m * 2), h.m),
  }));
  if (out.length !== DEEP_ROOMS) throw new Error(`furniture for ${out.length} rooms`);
  return out;
}

/** Which of the 19 rooms a shop has, from the byte of its light: as in the shader (`F_LOOKS`). */
export function roomOf(byte: number): number {
  const k = Math.min(SHOP_KINDS - 1, Math.floor(byte / 23)), what = Math.max(0, Math.min(3, Math.floor((byte - k * 23 - 3) * 0.2))), look = what ? LOOKS[k]?.[what - 1] : undefined;
  return look === undefined ? k : 11 + look;
}

/** How deep a room is, whatever its picture says (`RD`, window.ts). */
const DEEP = 6;

/**
 * Puts the furniture of a shop behind its front: `u` is the middle of the front, w and h how wide and high the room is, `door` the stretch where the recess before the door comes in,
 * `inn` how far. What is small keeps its size in a wide or high room and stands farther from the next thing, for the rest the room is stretched like its picture.
 * False when there is none.
 */
export function furniture(s: Sink, F: Frame, byte: number, u: number, floor: number, w: number, h: number, door: [number, number] | null, inn: number): boolean {
  const R = rooms?.[roomOf(byte)];
  if (!R) return false;
  // as the shader mirrors the picture
  const y = Math.fround(byte) * 0.754878, flip = y - Math.floor(y) > 0.5 ? 1 : -1, sx = w / R.W, sy = h / R.H, sz = DEEP / R.D, B = s.solid, { tx, tz, nx, nz } = F, half = R.W / 2;
  for (const g of R.groups) {
    const { lo, hi } = g, wide = hi[0] - lo[0], tall = hi[2] - lo[2];
    // from where it is measured, and how much it grows itself. What touches a wall stays there, what hangs keeps its distance from the ceiling
    const ax = lo[0] < 0.15 - half ? -half : hi[0] > half - 0.15 ? half : (lo[0] + hi[0]) / 2, fx = sx > 1 && wide < 2.3 ? 1 : sx, hangs = hi[2] > R.H - 0.15, stands = lo[2] < 0.3, az = hangs ? R.H : stands ? 0 : (lo[2] + hi[2]) / 2, fz = sy > 1 && !(hangs && stands) && tall < 2.6 ? 1 : sy;
    const at = (x: number) => ax * sx + (x - ax) * fx;
    if (door) {
      const a = u + flip * at(lo[0]), b = u + flip * at(hi[0]);
      if (Math.max(a, b) > door[0] && Math.min(a, b) < door[1] && lo[1] * sz < inn) continue;
    }
    B.room(g.nv, g.ni);
    B.sort(0);
    const first = B.n, { pos, nor, uv, tint, dat, idx } = B, P = R.pos, N = R.nor, C = R.tint, L = R.light;
    for (let q = g.v, e = q + g.nv, i = first; q < e; q++, i++) {
      const q3 = q * 3, i3 = i * 3, i4 = i * 4, x = u + flip * (ax * sx + (P[q3] * 0.001 - ax) * fx), d = -P[q3 + 1] * 0.001 * sz, a = N[q3] * flip, b = -N[q3 + 1];
      pos[i3] = F.ox + tx * x + nx * d; pos[i3 + 1] = floor + az * sy + (P[q3 + 2] * 0.001 - az) * fz; pos[i3 + 2] = F.oz + tz * x + nz * d;
      nor[i4] = tx * a + nx * b; nor[i4 + 1] = N[q3 + 2]; nor[i4 + 2] = tz * a + nz * b;
      uv[i * 2] = uv[i * 2 + 1] = 0;
      tint[i4] = C[q3]; tint[i4 + 1] = C[q3 + 1]; tint[i4 + 2] = C[q3 + 2]; tint[i4 + 3] = 255;
      dat[i4] = FURNITURE; dat[i4 + 1] = byte; dat[i4 + 2] = L[q * 2]; dat[i4 + 3] = L[q * 2 + 1];
    }
    B.n += g.nv;
    let m = B.m;
    const I = R.index, o = first - g.v, b = flip > 0 ? 1 : 2, c = 3 - b;
    for (let q = g.i, e = q + g.ni; q < e; q += 3) { idx[m] = I[q] + o; idx[m + 1] = I[q + b] + o; idx[m + 2] = I[q + c] + o; m += 3; }
    B.m = m;
  }
  return true;
}
