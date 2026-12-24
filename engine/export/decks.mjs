/**
 * Heights of what runs on decks (freeways, their ramps, a street on a bridge): the decks of the ground tiles (deck.pak, the upper one where two cross, and
 * deck2.pak, the lower one), as candidates along a lane, and the ones that keep it smoothest. For export/traffic.mjs (part traffic's lanes); world
 * coordinates in, world heights out.
 */
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { readGroundPak } from '../src/groundpak.ts';
import { ORIGIN, FINE_PARTS, PLAIN_PARTS } from './part.mjs';

const tileOf = (x) => Math.floor((x + 128) / 256);
const cache = new Map(), grounds = new Map();
/** Is the tile on the map: has it a ground part, fine or plain? */
export function onMap(key) {
  if (!grounds.has(key)) grounds.set(key, [...new Set([FINE_PARTS, PLAIN_PARTS])].some((d) => existsSync(join(d, `ground@${key}`, 'part.json'))));
  return grounds.get(key);
}
/** The key of the tile that world (x, z) lies in. */
export const keyAt = (x, z) => `${tileOf(x - ORIGIN[0])}_${tileOf(z - ORIGIN[2])}`;
/** A ground tile's `deck` or `deck2` (readGroundPak: x0, z0 scene), the fine one's where there is a fine tile, else the plain one's; null where none. */
export function pakOf(key, what) {
  const k = `${key} ${what}`;
  if (cache.has(k)) return cache.get(k);
  let g = null;
  for (const dir of [...new Set([FINE_PARTS, PLAIN_PARTS])]) {
    const pj = join(dir, `ground@${key}`, 'part.json');
    if (!existsSync(pj)) continue;
    const j = JSON.parse(readFileSync(pj, 'utf8'))[what], f = j ? join(dir, `ground@${key}`, j.file) : '';
    g = j && existsSync(f) ? readGroundPak(new Uint8Array(gunzipSync(readFileSync(f)))) : null;
    break;
  }
  cache.set(k, g);
  return g;
}

/** The heights of the deck cells within `R` cells (of 0.25 m) of world (x, z): the nearest one (cost 0), the lowest and the highest where they differ from it by more than a metre (0.3). */
function within(g, x, z, R) {
  const u = Math.floor((x - ORIGIN[0] - g.x0) / g.cell), v = Math.floor((z - ORIGIN[2] - g.z0) / g.cell);
  let near = Infinity, h0 = NaN, lo = Infinity, hi = -Infinity;
  for (let b = Math.max(0, v - R); b <= Math.min(g.n - 1, v + R); b++) for (let a = Math.max(0, u - R); a <= Math.min(g.n - 1, u + R); a++) {
    const o = b * g.n + a, h = g.h[o];
    if (g.k[o] === 255 || h !== h) continue;
    const d = (a - u) * (a - u) + (b - v) * (b - v);
    if (d < near) { near = d; h0 = h; }
    lo = Math.min(lo, h); hi = Math.max(hi, h);
  }
  if (h0 !== h0) return [];
  const out = [[h0, 0]];
  for (const h of [lo, hi]) if (out.every(([k]) => Math.abs(k - h) > 1)) out.push([h, 0.3]);
  return out;
}

/** Candidates [height, cost] at world (x, z): on the decks within `R` cells (at `deck` more), then the ground (`ground`, world height or null) at `off` where
 *  a deck is there, `bare` where none is; off the map none (a bridge that goes on beyond it keeps the height it had). */
export function candidates(x, z, ground, R = 12, off = 2, bare = 0, deck = 0) {
  const key = keyAt(x, z), c = [];
  if (!onMap(key)) return c;
  for (const what of ['deck', 'deck2']) { const g = pakOf(key, what); if (g) for (const [h, k] of within(g, x, z, R)) c.push([h, k + deck]); }
  if (ground !== null && ground === ground) c.push([ground, c.length ? off : bare]);
  return c;
}

/** Along a lane, `cands[i]` the candidates a metre apart: the heights that keep it smoothest (a step of up to 1 in 8 costs nothing).
 *  A step steeper than that costs STEEP times what it climbs beyond. Up to GAP of the points (a metre apart) may be left out at SKIP each, so that a gap in a deck (where only the ground under it is known) is bridged, not
 *  dived into; where nothing is known (off the map) the heights go on as they were. */
const GAP = 150, SKIP = 0.8, STEEP = 4;
export function smoothest(cands) {
  const n = cands.length, idx = cands.map((c, i) => (c.length ? i : -1)).filter((i) => i >= 0), y = new Array(n).fill(NaN);
  if (!idx.length) return y;
  // best[q][a]: the least cost of a way that ends on candidate a of the q-th known point; from[q][a]: the point and candidate before it
  const best = [], from = [];
  for (let q = 0; q < idx.length; q++) {
    const i = idx[q], B = cands[i], bq = [], fq = [];
    for (const [h, c] of B) {
      let b = c + SKIP * q, f = null;
      for (let r = q - 1; r >= 0 && q - r - 1 <= GAP; r--) {
        const j = idx[r], A = cands[j], free = 0.125 * (i - j), skip = SKIP * (q - r - 1);
        for (let a = 0; a < A.length; a++) { const t = best[r][a] + STEEP * Math.max(0, Math.abs(h - A[a][0]) - free) + skip + c; if (t < b) { b = t; f = [r, a]; } }
      }
      bq.push(b); fq.push(f);
    }
    best.push(bq); from.push(fq);
  }
  let end = null, least = Infinity;
  for (let q = idx.length - 1; q >= 0 && idx.length - 1 - q <= GAP; q--) for (let a = 0; a < best[q].length; a++) { const t = best[q][a] + SKIP * (idx.length - 1 - q); if (t < least) { least = t; end = [q, a]; } }
  const kept = [];
  for (let e = end; e; e = from[e[0]][e[1]]) { y[idx[e[0]]] = cands[idx[e[0]]][e[1]][0]; kept.unshift(idx[e[0]]); }
  // between the known ones; the ends as the nearest known
  for (let i = 0; i < y.length; i++) {
    if (y[i] === y[i]) continue;
    let a = -1, b = -1; for (const k2 of kept) { if (k2 < i) a = k2; else { b = k2; break; } }
    y[i] = a >= 0 && b >= 0 ? y[a] + ((y[b] - y[a]) * (i - a)) / (b - a) : y[a >= 0 ? a : b];
  }
  // a cell under a sign isn't the road: no point higher or lower than both its neighbours by more than a metre
  for (let i = 1; i < y.length - 1; i++) { const lo = Math.min(y[i - 1], y[i + 1]), hi = Math.max(y[i - 1], y[i + 1]); if (y[i] > hi + 1 || y[i] < lo - 1) y[i] = (y[i - 1] + y[i + 1]) / 2; }
  return y;
}
