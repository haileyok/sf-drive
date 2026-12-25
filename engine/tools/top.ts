/**
 * What a city of tiles (tools/tile.ts) has in common: the cells above the tiles (2 km), the land beyond the map, what moves, and the short list with which the page begins (city.json). Quick; to be run again
 * whenever a tile is new.   node engine/tools/top.ts <city>       reads scene/<city>.tiles, scene/<city>@far and scene/<city>@movers (tools/pack.ts), if they are there
 */
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';
import { LAMP, lampNumbers, type LightJson } from '../src/lamp.ts';
import { BASE, Coarser, FIRST, Kinds, LEVELS, TILE, TOP, joined, loadLump, placed, readWords, units, welded, type Lump, type Unit } from './lumps.ts';

const [city] = process.argv.slice(2), WORLD = join(BASE, 'scene', `${city}.world`), TILES = join(BASE, 'scene', `${city}.tiles`), SHIP = join(BASE, 'ship', city), /* tiles a side in one cell of the farthest level; eight made pieces of 1.7 M triangles that found no room on the card after a while, and two let a cell give way quarter by quarter, as all others do */ GROUP = 2, WEST = -17, SOUTH = -21, BLOCK = [WEST * 256 - 128, SOUTH * 256 - 128, 5 * 256 + 128, 1 * 256 + 128];
const t0 = performance.now(), say = (s: string) => console.log(`${((performance.now() - t0) / 1000).toFixed(1).padStart(6)} s  ${s}`); mkdirSync(join(SHIP, 'packs'), { recursive: true });
const world = JSON.parse(readFileSync(join(WORLD, 'world.json'), 'utf8')) as { families: string[]; materials: string[]; classes: number[]; layers: number[] }, K = new Kinds({ ...world, words: readWords(join(WORLD, 'mats.bin')) }), coarser = new Coarser(K), mats = join(WORLD, 'mats.bin');
interface TileInfo { tile: [number, number]; mark: string; fine: boolean; unit: (string | number)[] | null; bytes: number; triangles: number[] }
const tiles = readdirSync(TILES).filter((d) => existsSync(join(TILES, d, 'tile.json'))).map((d) => JSON.parse(readFileSync(join(TILES, d, 'tile.json'), 'utf8')) as TileInfo).sort((a, b) => a.tile[0] - b.tile[0] || a.tile[1] - b.tile[1]);

const cells: (number | number[])[][] = [], table: number[][] = [], names: string[] = [], packs: number[] = [], pack = (n: string, bytes: number) => { let k = names.indexOf(n); if (k < 0) { k = names.push(n) - 1; packs.push(bytes); } return k; };
/** Units of ours in one pack; gives their numbers. */
const keep = (list: Unit[]): number[] => { if (!list.length) return []; const out: number[] = []; let from = 0; while (from < list.length) { let to = from, n = 0; while (to < list.length && (to === from || n + list[to].z.length < 1.5e6)) n += list[to++].z.length; const b = Buffer.concat(list.slice(from, to).map((u) => u.z)), name = `p-${createHash('sha256').update(b).digest('hex').slice(0, 12)}`, f = join(SHIP, 'packs', `${name}.bin`); if (!existsSync(f)) { writeFileSync(`${f}.new`, b); renameSync(`${f}.new`, f); } const p = pack(name, b.length); let at = 0; for (const u of list.slice(from, to)) { out.push(table.push([p, at, u.z.length, ...u.n, ...u.box]) - 1); at += u.z.length; } from = to; } return out; };

// --- the tiles, each one cell here; what is in it comes when one is near
const listed: [number, string][] = [], number = new Map<TileInfo, number>();
for (const t of tiles) { const [i, j] = t.tile, x = i * 256 - 128, z = j * 256 - 128; let u = -1; if (t.unit) { const [n, b, ...r] = t.unit as [string, number, ...number[]]; u = table.push([pack(n, b), ...r]) - 1; } number.set(t, cells.length); listed.push([cells.length, `${i}_${j}.${t.mark}`]); cells.push([TILE, x, z, x + 256, z + 256, u, 0, 0, []]); }
// --- above them
const groups = new Map<string, TileInfo[]>(); for (const t of tiles) { const k = `${Math.floor((t.tile[0] - WEST) / GROUP)},${Math.floor((t.tile[1] - SOUTH) / GROUP)}`; (groups.get(k) ?? groups.set(k, []).get(k)!).push(t); }
const over: { lump: Lump; box: number[]; kids: number[] }[] = [];
for (const [k, l] of groups) { const [a, b] = k.split(',').map(Number), S = GROUP * 256, x = BLOCK[0] + a * S, z = BLOCK[1] + b * S, lumps = l.map((t) => join(TILES, t.tile.join('_'), 'top.lump')).filter((f) => existsSync(f)).map(loadLump).filter((q) => q.mats.length); if (!lumps.length) continue; over.push({ lump: welded(joined(lumps)), box: [x, z, x + S, z + S], kids: l.map((t) => number.get(t)!) }); }
say(`${tiles.length} tiles (${tiles.filter((t) => t.fine).length} fine), ${over.length} cells above them with ${(over.reduce((a, o) => a + o.lump.mats.length, 0) / 1e6).toFixed(2)} M triangles`);
{ const u = keep(await units(over.map((o) => ({ lump: o.lump, level: TOP })), mats, join(BASE, 'scene', `${city}.top`))); over.forEach((o, i) => cells.push([TOP, ...o.box, u[i], 0, 0, o.kids])); }

type SceneFile = { meshes: string[]; lights?: LightJson[]; moving?: { name: string; mesh: number }[]; movers?: string[] };
const sceneOf = (n: string) => { const dir = join(BASE, 'scene', n), T = readWords(join(dir, 'tris.bin')), V = readWords(join(dir, 'verts.bin')), M = readWords(join(dir, 'meshes.bin')); const some = (l: ArrayLike<number>): Lump => { const idx = new Uint32Array(l.length * 3), m = new Uint32Array(l.length), num = new Map<number, number>(); for (let i = 0; i < l.length; i++) { for (let c = 0; c < 3; c++) { const v = T[l[i] * 4 + c]; let n = num.get(v); if (n === undefined) num.set(v, (n = num.size)); idx[i * 3 + c] = n; } m[i] = T[l[i] * 4 + 3]; } const v = new Uint32Array(num.size * 8); let q = 0; for (const k of num.keys()) v.set(V.subarray(k * 8, k * 8 + 8), q++ * 8); return { v, idx, mats: m }; };
  return { dir, T, V, M, P: readWords(join(dir, 'place.bin')), j: JSON.parse(readFileSync(join(dir, 'scene.json'), 'utf8')) as SceneFile, some, lump: (first: number, count: number) => some(Uint32Array.from({ length: count }, (_, i) => first + i)) }; };
// --- the land and the city beyond the map: squares of 2 km that give way to their quarters where the map's edge is near, down to 256 m; each as coarse as the nearest place on the map allows, for nobody ever
// comes nearer. So of the edges far from one only the coarse squares are asked for
let farLights: LightJson[] = []; const farFile = join(BASE, 'scene', `${city}@far`, 'scene.json'), farKept = join(BASE, 'scene', `${city}.far.json`), farMark = existsSync(farFile) ? `6 ${statSync(farFile).mtimeMs}` : '', kept = existsSync(farKept) ? (JSON.parse(readFileSync(farKept, 'utf8')) as { mark: string; lights: LightJson[]; squares: { level: number; box: number[]; kids: number[]; unit: (string | number)[] }[] }) : null, farFrom = cells.length;
if (kept && kept.mark === farMark) { farLights = kept.lights; for (const q of kept.squares) { const [n, b, ...r] = q.unit as [string, number, ...number[]]; cells.push([q.level, ...q.box, table.push([pack(n, b), ...r]) - 1, 0, 0, q.kids.map((k) => k + farFrom)]); } say(`${kept.squares.length} squares beyond the map, as before`); }
else if (existsSync(farFile)) {
  interface Square { level: number; x: number; z: number; S: number; tris: number[]; lumps: Lump[]; kids: Square[]; made?: Lump; at: number }
  const s = sceneOf(`${city}@far`), F = new Float32Array(s.V.buffer), PF = new Float32Array(s.P.buffer), roots = new Map<string, Square>(), gap = (x: number, z: number, S: number) => Math.hypot(Math.max(0, x - BLOCK[2], BLOCK[0] - x - S), Math.max(0, z - BLOCK[3], BLOCK[1] - z - S));
  const square = (x: number, z: number, S: number, level: number): Square => ({ level, x, z, S, tris: [], lumps: [], kids: [], at: -1 }); farLights = s.j.lights ?? [];
  /** the smallest square a place lies in */
  const at = (x: number, z: number): Square => {
    const a = Math.floor(x / 2048), b = Math.floor(z / 2048), k = `${a},${b}`; let q = roots.get(k); if (!q) roots.set(k, (q = square(a * 2048, b * 2048, 2048, TOP)));
    while (q.level > FIRST && gap(q.x, q.z, q.S) < LEVELS[q.level].from) { const h: number = q.S / 2, X: number = q.x + (x >= q.x + h ? h : 0), Z: number = q.z + (z >= q.z + h ? h : 0); let e: Square | undefined = q.kids.find((g) => g.x === X && g.z === Z); if (!e) q.kids.push((e = square(X, Z, h, q.level - 1))); q = e; } return q;
  };
  const still = s.j.meshes[0] === 'still' ? s.M[1] : 0; for (let i = 0; i < still; i++) { const [a, b, c] = [0, 1, 2].map((e) => s.T[i * 4 + e] * 8); at((F[a] + F[b] + F[c]) / 3, (F[a + 2] + F[b + 2] + F[c + 2]) / 3).tris.push(i); }
  const kinds = new Map<number, Lump>(); for (let i = still ? 1 : 0; i < s.P.length / 16; i++) { const o = i * 16, m = s.P[o + 12]; let l = kinds.get(m); if (!l) kinds.set(m, (l = s.lump(s.M[m * 2], s.M[m * 2 + 1]))); at(PF[o + 3], PF[o + 11]).lumps.push(placed(l, PF.subarray(o, o + 12), s.P[o + 14])); }
  const make = async (q: Square): Promise<Lump> => {
    // (a square of the coarsest level that lies further off than that level begins is coarser still: nobody sees it from less)
    const o = q.level === TOP ? { scale: 1 / Math.min(8, Math.max(1, (gap(q.x, q.z, q.S) / LEVELS[TOP].from) * 1.3)) } : {};
    if (q.kids.length) q.made = await coarser.make(welded(joined((await Promise.all(q.kids.map(make))).filter((l) => l.mats.length))), q.level, o);
    else { let l = joined([...(q.tris.length ? [s.some(q.tris)] : []), ...q.lumps]); for (let k = 1; k <= q.level; k++) l = await coarser.make(l, k, k === q.level ? o : {}); q.made = l; }
    return q.made;
  };
  await Promise.all([...roots.values()].map(make)); const list: Square[] = [], put = (q: Square) => { q.kids = q.kids.filter((k) => k.made!.mats.length); q.kids.forEach(put); q.at = list.push(q) - 1; }; for (const q of roots.values()) if (q.made!.mats.length) put(q);
  const u = keep(await units(list.map((q) => ({ lump: q.made!, level: q.level })), mats, join(BASE, 'scene', `${city}.far`))), box = (q: Square) => [q.x, q.z, q.x + q.S, q.z + q.S]; list.forEach((q, i) => cells.push([q.level, ...box(q), u[i], 0, 0, q.kids.map((k) => k.at + farFrom)]));
  writeFileSync(farKept, JSON.stringify({ mark: farMark, lights: farLights, squares: list.map((q, i) => { const t = table[u[i]]; return { level: q.level, box: box(q), kids: q.kids.map((k) => k.at), unit: [names[t[0]], packs[t[0]], ...t.slice(1)] }; }) })); const by = [3, 4, 5, 6].map((l) => list.filter((q) => q.level === l)); say(`${list.length} squares beyond the map; by level ${by.map((l) => `${l.length} with ${(l.reduce((a, q) => a + q.made!.mats.length, 0) / 1e6).toFixed(2)} M`).join(', ')} triangles`);
}
// --- what moves: three levels, always at hand
const kinds: number[][] = [], moving: { name: string; kind: number }[] = [], tiers: Record<string, number[]> = {}, BENDS = /^walkers\/.* (body|tail)$/; let movers: string[] = [];
if (existsSync(join(BASE, 'scene', `${city}@movers`, 'scene.json'))) {
  const s = sceneOf(`${city}@movers`); movers = s.j.movers ?? []; const list: { lump: Lump; level: number; bent: boolean; k: number }[] = [];
  await Promise.all((s.j.moving ?? []).map(async (g, k) => { const bent = BENDS.test(g.name); let l = s.lump(s.M[g.mesh * 2], s.M[g.mesh * 2 + 1]); moving[k] = { name: g.name, kind: k }; kinds[k] = [-1, -1, -1]; for (let q = 0; q < 3; q++) { if (q) l = await coarser.make(l, q, { bends: bent }); if (l.mats.length) list.push({ lump: l, level: q, bent, k }); } }));
  list.sort((a, b) => b.level - a.level || a.k - b.k); const made = await units(list.map(({ lump, level, bent }) => ({ lump, level, bent })), mats, join(BASE, 'scene', `${city}.moves`)), u = keep(made); list.forEach((e, i) => { kinds[e.k][e.level] = u[i]; if (e.bent) tiers[u[i]] = made[i].tiers; });
  for (const f of readdirSync(s.dir)) if (movers.some((m) => f.startsWith(`moves_${m}.`)) && !f.endsWith('.gz')) { copyFileSync(join(s.dir, f), join(SHIP, f)); writeFileSync(join(SHIP, `${f}.gz`), gzipSync(readFileSync(join(s.dir, f)), { level: 9 })); } say(`${moving.length} shapes that move`);
}
coarser.end();
const lamps = new Float32Array(farLights.length * LAMP); farLights.forEach((l, i) => lampNumbers(l, lamps, i * LAMP)); writeFileSync(join(SHIP, 'lamps.bin'), new Uint8Array(lamps.buffer)); writeFileSync(join(SHIP, 'lamps.bin.gz'), gzipSync(new Uint8Array(lamps.buffer)));
// how much is there at once at most: so much room the card needs. One fine tile and what lies round it, as measured over the first nine
const text = JSON.stringify({ levels: LEVELS, first: FIRST, cells, units: table, packs, names, kinds, moving, ...(Object.keys(tiers).length ? { tiers } : {}), tiles: listed, most: [41e6, 32e6, 3.4e6], block: BLOCK });
writeFileSync(join(SHIP, 'cells.json'), text); writeFileSync(join(SHIP, 'cells.json.gz'), gzipSync(text, { level: 9 })); writeFileSync(join(SHIP, 'movers.json'), JSON.stringify(movers));
/** What colour each material has on the whole (tools/matmeans.mjs), into the last free number of its 32, so that a page needn't work it out (wgsl/means.wgsl); a new one's is that of another by its name. And
 *  which are bark (wgsl/lib.wgsl: surface_bark). */
function means(b: Buffer) { world.materials.forEach((q, i) => { if (/^ground.*\/pothole$/.test(q)) for (let k = 0; k < 3; k++) b.writeFloatLE(b.readFloatLE(i * 128 + 32 + k * 4) * 0.4, i * 128 + 32 + k * 4); /* the old concrete at the bottom of an open one is dirty: clean, it looked like spilt milk */ if (/\/(blind|venetian|curtain) far( |$)/.test(q) && !b.readUInt32LE(i * 128)) { for (let k = 0; k < 3; k++) b.writeFloatLE(b.readFloatLE(i * 128 + 32 + k * 4) * 0.3, i * 128 + 32 + k * 4); b.writeFloatLE(0, i * 128 + 52); b.writeFloatLE(1, i * 128 + 84); } /* laid on the wall, they hang behind a pane all the same: darker, and the street mirrored in it */ if (/ bark$/.test(q) && !b.readUInt32LE(i * 128)) b.writeUInt32LE(b.readUInt32LE(i * 128 + 4) | 64, i * 128 + 4); }); const f = join(WORLD, 'matmeans.bin'); if (!existsSync(f)) return; const w = readWords(f), n = world.materials, by = new Map<string, number>(); n.forEach((q, i) => { if (w[i]) by.set(q, w[i]); }); for (let i = 0; i < b.length / 128; i++) b.writeUInt32LE(w[i] || (by.get(n[i]) ?? 0), i * 128 + 76); }
for (const f of ['mats', 'recs', 'texrefs']) { const b = readFileSync(join(WORLD, `${f}.bin`)); if (f === 'mats') means(b); writeFileSync(join(SHIP, `${f}.bin`), b); if (f === 'mats') writeFileSync(join(SHIP, `${f}.bin.gz`), gzipSync(b, { level: 9 })); }
say(`${cells.length} cells, ${names.length} packs in the short list; the tiles have ${(tiles.reduce((a, t) => a + t.bytes, 0) / 1e9).toFixed(2)} GB`);
