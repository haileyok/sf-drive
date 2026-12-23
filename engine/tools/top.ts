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

const [city] = process.argv.slice(2), WORLD = join(BASE, 'scene', `${city}.world`), TILES = join(BASE, 'scene', `${city}.tiles`), SHIP = join(BASE, 'ship', city), /* tiles a side in one cell of the farthest level; eight made pieces of 1.7 M triangles that found no room on the card after a while */ GROUP = 4, WEST = -17, SOUTH = -21, BLOCK = [WEST * 256 - 128, SOUTH * 256 - 128, 5 * 256 + 128, 1 * 256 + 128];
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
// --- the land beyond the map: squares of 128 m to 2 km, each as coarse as the nearest place on the map allows; nobody ever comes nearer
let farLights: LightJson[] = []; const farFile = join(BASE, 'scene', `${city}@far`, 'scene.json'), farKept = join(BASE, 'scene', `${city}.far.json`), farMark = existsSync(farFile) ? `${statSync(farFile).mtimeMs}` : '', kept = existsSync(farKept) ? (JSON.parse(readFileSync(farKept, 'utf8')) as { mark: string; lights: LightJson[]; squares: { level: number; box: number[]; unit: (string | number)[] }[] }) : null;
if (kept && kept.mark === farMark) { farLights = kept.lights; for (const q of kept.squares) { const [n, b, ...r] = q.unit as [string, number, ...number[]]; cells.push([q.level, ...q.box, table.push([pack(n, b), ...r]) - 1, 0, 0, []]); } say(`${kept.squares.length} squares beyond the map, as before`); }
else if (existsSync(join(BASE, 'scene', `${city}@far`, 'scene.json'))) {
  const s = sceneOf(`${city}@far`), F = new Float32Array(s.V.buffer), PF = new Float32Array(s.P.buffer), squares = new Map<string, { x: number; z: number; S: number; tris: number[]; lumps: Lump[] }>(), away = (x: number, z: number) => Math.hypot(Math.max(0, x - BLOCK[2], BLOCK[0] - x), Math.max(0, z - BLOCK[3], BLOCK[1] - z)), at = (x: number, z: number) => { const d = away(x, z), S = d < 300 ? 128 : d < 1500 ? 512 : 2048, a = Math.floor(x / S), b = Math.floor(z / S), k = `${S} ${a},${b}`; let q = squares.get(k); if (!q) squares.set(k, (q = { x: a * S, z: b * S, S, tris: [], lumps: [] })); return q; }; farLights = s.j.lights ?? [];
  const still = s.j.meshes[0] === 'still' ? s.M[1] : 0; for (let i = 0; i < still; i++) { const [a, b, c] = [0, 1, 2].map((e) => s.T[i * 4 + e] * 8); at((F[a] + F[b] + F[c]) / 3, (F[a + 2] + F[b + 2] + F[c + 2]) / 3).tris.push(i); }
  const kinds = new Map<number, Lump>(); for (let i = still ? 1 : 0; i < s.P.length / 16; i++) { const o = i * 16, m = s.P[o + 12]; let l = kinds.get(m); if (!l) kinds.set(m, (l = s.lump(s.M[m * 2], s.M[m * 2 + 1]))); at(PF[o + 3], PF[o + 11]).lumps.push(placed(l, PF.subarray(o, o + 12), s.P[o + 14])); }
  const list = await Promise.all([...squares.values()].map(async (q) => { let l = joined([...(q.tris.length ? [s.some(q.tris)] : []), ...q.lumps]); const gap = Math.hypot(Math.max(0, q.x - BLOCK[2], BLOCK[0] - q.x - q.S), Math.max(0, q.z - BLOCK[3], BLOCK[1] - q.z - q.S)); let level = FIRST; while (level < TOP && LEVELS[level + 1].from <= gap) level++; for (let k = 1; k <= level; k++) l = await coarser.make(l, k); return { q, l, level }; }));
  const some = list.filter((e) => e.l.mats.length), u = keep(await units(some.map((e) => ({ lump: e.l, level: e.level })), mats, join(BASE, 'scene', `${city}.far`))); some.forEach((e, i) => cells.push([e.level, e.q.x, e.q.z, e.q.x + e.q.S, e.q.z + e.q.S, u[i], 0, 0, []])); writeFileSync(farKept, JSON.stringify({ mark: farMark, lights: farLights, squares: some.map((e, i) => { const t = table[u[i]]; return { level: e.level, box: [e.q.x, e.q.z, e.q.x + e.q.S, e.q.z + e.q.S], unit: [names[t[0]], packs[t[0]], ...t.slice(1)] }; }) })); say(`${some.length} squares beyond the map`);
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
function means(b: Buffer) { world.materials.forEach((q, i) => { if (/ bark$/.test(q) && !b.readUInt32LE(i * 128)) b.writeUInt32LE(b.readUInt32LE(i * 128 + 4) | 64, i * 128 + 4); }); const f = join(WORLD, 'matmeans.bin'); if (!existsSync(f)) return; const w = readWords(f), n = world.materials, by = new Map<string, number>(); n.forEach((q, i) => { if (w[i]) by.set(q, w[i]); }); for (let i = 0; i < b.length / 128; i++) b.writeUInt32LE(w[i] || (by.get(n[i]) ?? 0), i * 128 + 76); }
for (const f of ['mats', 'recs', 'texrefs']) { const b = readFileSync(join(WORLD, `${f}.bin`)); if (f === 'mats') means(b); writeFileSync(join(SHIP, `${f}.bin`), b); if (f === 'mats') writeFileSync(join(SHIP, `${f}.bin.gz`), gzipSync(b, { level: 9 })); }
say(`${cells.length} cells, ${names.length} packs in the short list; the tiles have ${(tiles.reduce((a, t) => a + t.bytes, 0) / 1e9).toFixed(2)} GB`);
