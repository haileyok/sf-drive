/**
 * The street lamps of a whole city for whoever sees it from afar at night: beyond some 400 m no lamp is asked by itself any more (src/burning.ts), so a map says how much light their streets get,
 * and every lamp becomes a point of light (src/glow.ts).   node engine/tools/glow.ts <city>       after tools/top.ts; reads the tiles' lamps and grounds, writes ship/<city>/glow.bin(.gz)
 * glow.bin: how many points, pixels of the map a side | points, 12 bytes each: x, z (i16, 1/3 m), y (u16, 1/10 m), share that also goes up and aside (u8), -, colour (3 u8, brightest 255), strength (u8: candela = 2 ^ (it / 12)) |
 * the map, 4 bytes a pixel: light (red, green, blue: the root of its share of 64 lux), height of the ground (1.2 m a step; 0: no light at all here)
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs'; import { join } from 'node:path'; import { homedir } from 'node:os'; import { gunzipSync, gzipSync } from 'node:zlib';
import { LAMP } from '../src/lamp.ts'; import { readGroundPak } from '../src/groundpak.ts'; import { GLOW } from '../src/glowmap.ts';
const [city] = process.argv.slice(2), BASE = process.env.SF_ENGINE ?? join(homedir(), 'scratch-ref/sf-drive/engine'), SHIP = join(BASE, 'ship', city), { side: N, cell, x0, z0, most } = GLOW, HOUR = 21.5;
const map = new Float32Array(N * N * 3), high = new Float32Array(N * N), street = new Uint8Array(N * N), points: number[][] = [], tiles = (JSON.parse(readFileSync(join(SHIP, 'cells.json'), 'utf8')) as { tiles: [number, string][] }).tiles.map(([, n]) => n);
// the ground: how high, and where streets are
const per = 256 / cell; for (let i = -17; i <= 5; i++) for (let j = -21; j <= 1; j++) {
  const f = ['parts', 'parts_plain'].map((d) => join(BASE, d, `ground@${i}_${j}`, 'ground.pak')).find((p) => existsSync(p)); if (!f) continue; const g = readGroundPak(new Uint8Array(gunzipSync(readFileSync(f)))), k = g.n / per, a = (i + 17) * per, b = (j + 21) * per;
  for (let v = 0; v < per; v++) for (let u = 0; u < per; u++) { let h = 0, n = 0, s = 0; for (let y = 0; y < k; y += 4) for (let x = 0; x < k; x += 4) { const o = (v * k + y) * g.n + u * k + x, w = g.k[o]; if (w === 255) continue; n++; h += g.h[o]; if (w >= 1 && w <= 3) s++; } const o = (b + v) * N + a + u; high[o] = n ? h / n : NaN; street[o] = s * 4 > n && n > 0 ? 1 : 0; }
}
for (let pass = 0; pass < 6; pass++) { const was = high.slice(); for (let v = 0; v < N; v++) for (let u = 0; u < N; u++) { const o = v * N + u; if (!Number.isNaN(was[o])) continue; let h = 0, n = 0; for (const q of [u ? o - 1 : -1, u + 1 < N ? o + 1 : -1, v ? o - N : -1, v + 1 < N ? o + N : -1]) if (q >= 0 && !Number.isNaN(was[q])) { h += was[q]; n++; } if (n) high[o] = h / n; } }
const near = (u: number, v: number) => { for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) if (street[Math.min(N - 1, Math.max(0, v + b)) * N + Math.min(N - 1, Math.max(0, u + a))]) return true; return false; };
let lamps = 0; for (const t of tiles) {
  const f = join(SHIP, 'tiles', `${t}.lamps.bin.gz`); if (!existsSync(f)) continue; const b = gunzipSync(readFileSync(f)), F = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  for (let o = 0; o + LAMP <= F.length; o += LAMP) {
    const from = F[o + 16], to = F[o + 17]; if (F[o + 18] || !(from < 0 || from === to || (from < to ? HOUR >= from && HOUR < to : HOUR >= from || HOUR < to)) || (from === to && from >= 0 && F[o + 19] < 1)) continue; lamps++;
    const x = F[o], y = F[o + 1], z = F[o + 2], kind = F[o + 3], d = [F[o + 4], F[o + 5], F[o + 6]], c = [F[o + 8], F[o + 9], F[o + 10]].map((q) => (kind === 2 ? q * 4 * Math.hypot(F[o + 12], F[o + 13], F[o + 14]) * F[o + 15] : q)), cin = F[o + 11], cout = F[o + 15], strong = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; if (!(strong > 5)) continue;
    /* under the hill, in a tunnel: nobody sees it from afar */ if (y < high[Math.min(N - 1, Math.max(0, Math.floor((z - z0) / cell))) * N + Math.min(N - 1, Math.max(0, Math.floor((x - x0) / cell)))] - 1.2) continue;
    const U = (x - x0) / cell, V = (z - z0) / cell, R = Math.min(6, Math.ceil(Math.sqrt(strong / 0.4) / cell));
    for (let v = Math.max(0, Math.floor(V - R)); v <= Math.min(N - 1, V + R); v++) for (let u = Math.max(0, Math.floor(U - R)); u <= Math.min(N - 1, U + R); u++) {
      const o2 = v * N + u, g = high[o2]; if (Number.isNaN(g)) continue; const dx = x0 + (u + 0.5) * cell - x, dz = z0 + (v + 0.5) * cell - z, up = Math.max(2.5, Math.min(14, y - g)), d2 = dx * dx + dz * dz + up * up, D = Math.sqrt(d2), w = [dx / D, -up / D, dz / D], q = w[0] * d[0] + w[1] * d[1] + w[2] * d[2];
      let k = up / D / d2; if (kind === 1) { const s = Math.min(1, Math.max(0, (q - cout) / Math.max(1e-4, cin - cout))); k *= s * s * (3 - 2 * s); } else if (kind === 2) k *= Math.max(0, q); if (!near(u, v)) k *= 0.25; for (let e = 0; e < 3; e++) map[o2 * 3 + e] += c[e] * k;
    }
    // the point: what goes down into the street mostly doesn't get to a hill; some of it does, from the lamp's glass
    if (strong > 40) { const m = Math.max(...c, 1e-6); points.push([Math.round(x * 3), Math.round(z * 3), Math.round(Math.max(0, y) * 10), Math.round((kind === 1 ? 0.06 : kind === 2 ? 0.3 : 1) * 255), ...c.map((q) => Math.round((q / m) * 255)), Math.min(255, Math.max(1, Math.round(Math.log2(m) * 12)))]); }
  }
}
// the street lamps of the city beyond the map (export/beyond.py): points only
{ const f = join(BASE, 'parts/beyond@far/lamps.json'); let n = 0; if (existsSync(f)) for (const [x, y, z, cd, kelvin] of JSON.parse(readFileSync(f, 'utf8')) as number[][]) { if (Math.abs(x) > 10900 || Math.abs(z) > 10900) continue; const c = kelvin < 3300 ? [1, 0.6, 0.27] : [1, 0.82, 0.6]; points.push([Math.round(x * 3), Math.round(z * 3), Math.round(Math.max(0, y) * 10), 26, ...c.map((q) => Math.round(q * 255)), Math.min(255, Math.max(1, Math.round(Math.log2(cd) * 12)))]); n++; } console.log(`${n} lamps beyond the map`); }
const head = new Uint32Array([points.length, N]), pts = new ArrayBuffer(points.length * 12), I = new Int16Array(pts), W = new Uint16Array(pts), B = new Uint8Array(pts), px = new Uint8Array(N * N * 4); let lit = 0, sum = 0;
points.sort((a, b) => a[1] - b[1] || a[0] - b[0]).forEach((p, i) => { I[i * 6] = p[0]; I[i * 6 + 1] = p[1]; W[i * 6 + 2] = p[2]; B[i * 12 + 6] = p[3]; B.set(p.slice(4, 8), i * 12 + 8); });
for (let o = 0; o < N * N; o++) { for (let e = 0; e < 3; e++) px[o * 4 + e] = Math.min(255, Math.round(Math.sqrt(map[o * 3 + e] / most) * 255)); const y = map[o * 3 + 1]; if (y > 0.05) { lit++; sum += y; } px[o * 4 + 3] = Number.isNaN(high[o]) ? 0 : Math.min(255, Math.max(1, Math.round(high[o] / 1.2))); }
const out = Buffer.concat([new Uint8Array(head.buffer), new Uint8Array(pts), px]), z = gzipSync(out, { level: 9 }); writeFileSync(join(SHIP, 'glow.bin'), out); writeFileSync(join(SHIP, 'glow.bin.gz'), z); console.log(`${tiles.length} tiles, ${lamps} lamps, ${points.length} points; ${((lit / N / N) * 100).toFixed(1)} % of the map lit, ${(sum / Math.max(1, lit)).toFixed(1)} lux there; ${(z.length / 1e6).toFixed(2)} MB`);
