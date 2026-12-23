/** Places where one can stand, for tools/mark.mjs: numbers x, y, z, - (scene coordinates) drawn by chance from the ground's cells that are road, kerb or walk, or lie within 12 m of one. */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { readGroundPak } from '../src/groundpak.ts';
/** The ground of a tile: 1024 x 1024 cells of 25 cm, heights (no number: a building) and kinds. */
export function tileGround(parts: string, i: number, j: number): { h: Float32Array; k: Uint8Array } | null {
  const at = [parts, join(parts, '../parts_plain')].map((d) => join(d, `ground@${i}_${j}`)); const pak = at.map((d) => join(d, 'ground.pak')).find((f) => existsSync(f)); if (pak) return readGroundPak(new Uint8Array(gunzipSync(readFileSync(pak))));
  const f = at.map((d) => join(d, 'ground.bin')).find((q) => existsSync(q)); if (!f) return null; const b = readFileSync(f), n = 1024 * 1024; return { h: new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + n * 4)), k: new Uint8Array(b.buffer.slice(b.byteOffset + n * 4, b.byteOffset + n * 5)) };
}
export function eyes(parts: string, tiles: [number, number][], count: number, margin = 24): Float32Array {
  const places: number[] = [], all = new Set<string>(); for (const [i, j] of tiles) for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) all.add(`${i + a},${j + b}`);
  for (const t of all) {
    const [i, j] = t.split(',').map(Number), g = tileGround(parts, i, j); if (!g) continue; const x0 = i * 256 - 128, z0 = j * 256 - 128, own = tiles.some(([a, b]) => a === i && b === j);
    // how far to a street, in cells, by two sweeps
    const d = new Uint8Array(1024 * 1024).fill(255); for (let k = 0; k < d.length; k++) if (g.k[k] >= 1 && g.k[k] <= 3) d[k] = 0; for (const [from, to, s] of [[0, d.length, -1], [d.length - 1, -1, 1]]) for (let k = from; k !== to; k -= s) { const c = k & 1023, r = k >> 10; let m = d[k]; if (s < 0 ? c > 0 : c < 1023) m = Math.min(m, d[k + s] + 1); if (s < 0 ? r > 0 : r < 1023) m = Math.min(m, d[k + s * 1024] + 1); d[k] = Math.min(255, m); }
    for (let k = 0; k < d.length; k++) { if (d[k] > 48 || g.k[k] >= 4 || Number.isNaN(g.h[k])) continue; const x = x0 + ((k & 1023) + 0.5) * 0.25, z = z0 + ((k >> 10) + 0.5) * 0.25; if (own || tiles.some(([a, b]) => Math.abs(x - a * 256) < 128 + margin && Math.abs(z - b * 256) < 128 + margin)) places.push(x, g.h[k], z); }
  }
  const o = new Float32Array(count * 4), n = places.length / 3; if (!n) throw new Error('nowhere to stand'); let s = 12345; for (let k = 0; k < count; k++) { s = (Math.imul(s, 1103515245) + 12345) >>> 0; const q = Math.floor((s / 4294967296) * n) * 3; o[k * 4] = places[q]; o[k * 4 + 1] = places[q + 1]; o[k * 4 + 2] = places[q + 2]; } return o;
}
