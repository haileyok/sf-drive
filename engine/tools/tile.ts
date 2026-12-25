/**
 * One tile of the city (256 m) for a page that loads what is near finely and what is far coarsely (src/stream.ts): its cells with their levels of detail, its things, its lamps. Knows nothing of other tiles.
 *   node engine/tools/tile.ts <city> <i,j> <scene>       reads scene/<scene> (tools/pack.ts --world, for a fine tile after cull.ts) and scene/<city>.world (tools/world.ts);
 *                                                        writes ship/<city>/{tiles,packs}/ and what tools/top.ts needs into scene/<city>.tiles/<i>_<j>/
 * Cells go from 32 m (level 0) to the whole tile (level 5). What stands around many times (cars, trees, lamp posts) stays a thing of its own with levels of its own, made once for the whole city and kept in
 * cache/kinds by what is in it; from 40 m on, small things are built into the cells.
 */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';
import { LAMP, lampNumbers, type LightJson } from '../src/lamp.ts';
import { BASE, Coarser, Kinds, LEVELS, PAINTED, Painter, TILE, TOP, joined, loadLump, none, oct, placed, readWords, saveLump, tolAt, units, unoct, welded, type Lump, type Unit } from './lumps.ts';

const [city, tile, scene] = process.argv.slice(2); if (!scene) { console.log('node engine/tools/tile.ts <city> <i,j> <scene>'); process.exit(2); }
const [ti, tj] = tile.split(',').map(Number), id = `${ti}_${tj}`, WORLD = join(BASE, 'scene', `${city}.world`), DIR = join(BASE, 'scene', scene), SHIP = join(BASE, 'ship', city), WORK = join(BASE, 'scene', `${city}.tiles`, id), CACHE = join(BASE, 'cache/kinds'), X0 = ti * 256 - 128, Z0 = tj * 256 - 128, X1 = X0 + 256, Z1 = Z0 + 256;
const t0 = performance.now(), say = (s: string) => console.log(`${id.padStart(7)} ${((performance.now() - t0) / 1000).toFixed(1).padStart(6)} s  ${s}`);
for (const d of [join(SHIP, 'tiles'), join(SHIP, 'packs'), WORK, CACHE]) mkdirSync(d, { recursive: true });
const world = JSON.parse(readFileSync(join(WORLD, 'world.json'), 'utf8')) as { families: string[]; materials: string[] }, info = JSON.parse(readFileSync(join(DIR, 'scene.json'), 'utf8')) as { meshes: string[]; lights?: LightJson[]; fine?: boolean };
const K = new Kinds({ ...world, words: readWords(join(WORLD, 'mats.bin')) }), coarser = new Coarser(K), painter = new Painter(K, existsSync(join(WORLD, 'matmeans.bin')) ? readWords(join(WORLD, 'matmeans.bin')) : new Uint32Array(0)), stamp = (...b: (Uint8Array | string)[]) => { const h = createHash('sha256'); for (const x of b) h.update(x); return h.digest('hex').slice(0, 12); }, bytesOf = (a: ArrayBufferView) => new Uint8Array(a.buffer as ArrayBuffer, a.byteOffset, a.byteLength);

const T0 = readWords(join(DIR, 'tris.bin')), V0 = readWords(join(DIR, 'verts.bin')), M = readWords(join(DIR, 'meshes.bin')), P = readWords(join(DIR, 'place.bin')), PF = new Float32Array(P.buffer), still = info.meshes[0] === 'still' ? M[1] : 0;
const T = new Uint32Array(T0.length + Math.max(1.6e6, still * 1.2)), V = new Uint32Array(V0.length + Math.max(3.2e6, still * 3)), Vf = new Float32Array(V.buffer); T.set(T0); V.set(V0); let nT = T0.length / 4, nV = V0.length / 8;
/** Some of the scene's triangles with only their own corners. */
function lumpOf(which: ArrayLike<number>): Lump {
  const idx = new Uint32Array(which.length * 3), mats = new Uint32Array(which.length), num = new Map<number, number>(); for (let k = 0; k < which.length; k++) { const o = which[k] * 4; for (let c = 0; c < 3; c++) { const v = T[o + c]; let n = num.get(v); if (n === undefined) num.set(v, (n = num.size)); idx[k * 3 + c] = n; } mats[k] = T[o + 3]; }
  const v = new Uint32Array(num.size * 8); let i = 0; for (const k of num.keys()) v.set(V.subarray(k * 8, k * 8 + 8), i++ * 8); return { v, idx, mats };
}

// --- the cells: what lies in which. What hangs over the tile's border stays in the cell at the border.
interface Cell { level: number; x: number; z: number; tris: number[]; things: number[]; kids: Cell[]; map: Map<string, Cell>; /** what stands still in it at its level; and with it the things that are built in, as it is drawn */ base: Lump; lump: Lump; /** things that stand by themselves here */ stay: number[]; unit: number }
const cell = (level: number, x: number, z: number): Cell => ({ level, x, z, tris: [], things: [], kids: [], map: new Map(), base: none(), lump: none(), stay: [], unit: -1 }), root = cell(TILE, 0, 0), box = (c: Cell) => { if (c.level === TILE) return [X0, Z0, X1, Z1]; const s = LEVELS[c.level].size; return [c.x * s, c.z * s, (c.x + 1) * s, (c.z + 1) * s]; };
const find = (px: number, pz: number): Cell => { const x = Math.min(X1 - 1e-3, Math.max(X0, px)), z = Math.min(Z1 - 1e-3, Math.max(Z0, pz)); let c = root; for (let l = TILE - 1; l >= 0; l--) { const s = LEVELS[l].size, a = Math.floor(x / s), b = Math.floor(z / s), key = `${a},${b}`; let k = c.map.get(key); if (!k) c.map.set(key, (k = cell(l, a, b))); c = k; } return c; };
// Triangles that reach over a border between two cells are cut there, so that cells don't overlap and a ray goes from one to the next. Both sides of an edge get the same new corner.
const cuts = new Map<string, number>();
const middle = (a: number, b: number, axis: 0 | 2, line: number, x: number) => {
  if (a > b) [a, b] = [b, a]; const key = `${a} ${b} ${axis}${line} ${x}`, had = cuts.get(key); if (had !== undefined) return had; const o = a * 8, q = b * 8, n = nV++, d = n * 8, t = (line - Vf[o + axis]) / (Vf[q + axis] - Vf[o + axis]); for (const k of [0, 1, 2, 4, 5]) Vf[d + k] = Vf[o + k] + (Vf[q + k] - Vf[o + k]) * t; Vf[d + axis] = line;
  const e = oct(V[o + 3] | 0), f = oct(V[q + 3] | 0), l = Math.hypot(e[0], e[1], e[2]), m = Math.hypot(f[0], f[1], f[2]); V[d + 3] = unoct(...([0, 1, 2].map((c) => (e[c] / l) * (1 - t) + (f[c] / m) * t) as [number, number, number])); let w = 0; for (let c = 0; c < 32; c += 8) w |= Math.round(((V[o + 6] >>> c) & 255) * (1 - t) + ((V[q + 6] >>> c) & 255) * t) << c; V[d + 6] = w >>> 0; V[d + 7] = x; cuts.set(key, n); return n;
};
function give(p: number[], mat: number, whole: number) {
  let x = 0, z = 0; for (const v of p) { x += Vf[v * 8] / p.length; z += Vf[v * 8 + 2] / p.length; } const c = find(x, z), b = box(c);
  for (const [axis, line, low] of [[0, b[0], true], [0, b[2], false], [2, b[1], true], [2, b[3], false]] as [0 | 2, number, boolean][]) {
    if (line === (axis ? (low ? Z0 : Z1) : low ? X0 : X1) || !p.some((v) => (low ? Vf[v * 8 + axis] < line - 1e-3 : Vf[v * 8 + axis] > line + 1e-3))) continue; const near: number[] = [], far: number[] = [], word = V[p[0] * 8 + 7];
    p.forEach((v, i) => { const w = p[(i + 1) % p.length], dv = Vf[v * 8 + axis] - line, dw = Vf[w * 8 + axis] - line; if (dv <= 1e-3) near.push(v); if (dv >= -1e-3) far.push(v); if ((dv < -1e-3 && dw > 1e-3) || (dv > 1e-3 && dw < -1e-3)) { const m = middle(v, w, axis, line, word); near.push(m); far.push(m); } });
    if (near.length < 3 || far.length < 3) continue; give(near, mat, -1); give(far, mat, -1); return;                    // a corner that hangs over by a hair isn't worth a cut
  }
  if (whole >= 0) { c.tris.push(whole); return; } for (let i = 1; i + 1 < p.length; i++) { const o = nT * 4; if (o + 4 > T.length || (nV + 8) * 8 > V.length) throw new Error('more cuts than there is room for'); T[o] = p[0]; T[o + 1] = p[i]; T[o + 2] = p[i + 1]; T[o + 3] = mat; c.tris.push(nT++); }
}
for (let i = 0; i < still; i++) give([T[i * 4], T[i * 4 + 1], T[i * 4 + 2]], T[i * 4 + 3], i); cuts.clear();

// --- the things. A kind is made once for the whole city, by what is in it and how large it stands there (in steps of a fifth)
interface Kind { hash: string; dir: string; mesh: number; uses: number; scale: number; /** metres across */ size: number; shapes: Lump[]; made: { bytes: number; n: number[]; box: number[]; at: number; pack: string }[]; wordy: boolean; units: number[] }
/** how large a shape is */ const across = (l: Lump) => { const f = new Float32Array(l.v.buffer, l.v.byteOffset, l.v.length), lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (let i = 0; i < f.length; i += 8) for (let c = 0; c < 3; c++) { if (f[i + c] < lo[c]) lo[c] = f[i + c]; if (f[i + c] > hi[c]) hi[c] = f[i + c]; } return Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]); };
/** How many triangles a thing may have at a level: by how many of the steps one can still see there it is long. Below two of them it isn't there at all. */
/** `leafy`: plants, whose leaves can be fewer and larger */ const may = (l: number, size: number, leafy: boolean) => { if (l < 2) return 0; const r = size / tolAt(l); return r < 2 ? -1 : Math.max(8, Math.round(r * r * (leafy ? 0.1 : 0.35))); };
const kinds: Kind[] = [], kindOf = new Map<number, number>(), things: { k: number; at: Float32Array; x: number; tint: number }[] = [], scaleOf = (o: number) => Math.hypot(PF[o], PF[o + 4], PF[o + 8]), largest = new Map<number, number>();
for (let i = still ? 1 : 0; i < P.length / 16; i++) { const m = P[i * 16 + 12]; largest.set(m, Math.max(largest.get(m) ?? 0, scaleOf(i * 16))); }
for (let i = still ? 1 : 0; i < P.length / 16; i++) {
  const o = i * 16, m = P[o + 12]; let k = kindOf.get(m);
  if (k === undefined) { const l = lumpOf(Uint32Array.from({ length: M[m * 2 + 1] }, (_, q) => M[m * 2] + q)), scale = 1.2 ** Math.ceil(Math.log(Math.max(0.01, largest.get(m)!)) / Math.log(1.2) - 0.02), hash = stamp(l.mats.some((m) => K.mid[m] === 2 || K.mid[m] === 5) ? 'kind 11' : 'kind 10', bytesOf(l.v), bytesOf(l.idx), bytesOf(l.mats), scale.toFixed(4)); k = kinds.findIndex((q) => q.hash === hash); if (k < 0) { k = kinds.length; kinds.push({ hash, dir: join(CACHE, hash), mesh: m, uses: 0, scale, size: across(l), shapes: [l], made: [], wordy: K.wordy(l), units: [] }); } kindOf.set(m, k); }
  kinds[k].uses++; find(PF[o + 3], PF[o + 11]).things.push(things.length); things.push({ k, at: PF.slice(o, o + 12), x: P[o + 13], tint: P[o + 14] });
}
say(`${(still / 1e6).toFixed(2)} M triangles that stand still, ${things.length} things of ${kinds.length} kinds`);
const LAST = TILE, fresh = kinds.filter((k) => !existsSync(join(k.dir, 'kind.json')));      // things as things up to level 4, their shapes for building in up to 5
await Promise.all(fresh.map(async (k) => { const m = k.shapes[0].mats; let green = 0; for (const q of m) if (K.mid[q] === 2 || K.mid[q] === 5) green++; const leafy = green > m.length * 0.4; for (let l = 1; l <= LAST; l++) { const most = may(l, k.size * k.scale, leafy); k.shapes.push(most < 0 ? none() : await coarser.make(k.shapes[l - 1], l, { scale: k.scale, most })); } }));
if (fresh.length) {
  const list = fresh.flatMap((k) => k.shapes.slice(0, TILE).map((lump, level) => ({ k, lump, level }))).filter((u) => u.lump.mats.length), made = await units(list.map(({ lump, level }) => ({ lump, level })), join(WORLD, 'mats.bin'), join(WORK, 'kinds'));
  for (const k of fresh) {
    const tmp = `${k.dir}.${process.pid}`; mkdirSync(tmp, { recursive: true }); const parts: Buffer[] = []; let at = 0; k.made = Array.from({ length: TILE }, () => ({ bytes: 0, n: [0, 0, 0], box: [], at: 0, pack: '' })); list.forEach((u, i) => { if (u.k !== k) return; const m: Unit = made[i]; k.made[u.level] = { bytes: m.z.length, n: m.n, box: m.box, at, pack: '' }; parts.push(m.z); at += m.z.length; });
    k.shapes.forEach((s, l) => { if (l >= 2) saveLump(join(tmp, `${l}.lump`), s); }); writeFileSync(join(tmp, 'units.bin'), Buffer.concat(parts)); writeFileSync(join(tmp, 'kind.json'), JSON.stringify({ made: k.made })); try { renameSync(tmp, k.dir); } catch { rmSync(tmp, { recursive: true, force: true }); }      // another tile was quicker
  }
}
for (const k of kinds) { if (!fresh.includes(k)) { k.made = (JSON.parse(readFileSync(join(k.dir, 'kind.json'), 'utf8')) as { made: Kind['made'] }).made; for (let l = 1; l <= LAST; l++) k.shapes.push(l < 2 ? none() : loadLump(join(k.dir, `${l}.lump`))); } k.shapes[0] = none(); k.shapes[1] = none(); }
say(`${fresh.length} kinds made anew`);

// --- the levels, from the finest up
/** the most triangles a whole tile has from 400 m on, and from 1200 m on */ const FAR = [90000, 9000];
// towers are seen from the hills and across the bay: a tile that has some gets more
{ const h: number[] = []; for (let i = 0; i < V0.length / 8; i += 7) h.push(Vf[i * 8 + 1]); h.sort((a, b) => a - b); const up = h.length ? h[Math.floor(h.length * 0.995)] - h[Math.floor(h.length * 0.1)] : 0; if (up > 70) { FAR[0] = 150000; FAR[1] = 30000; say(`towers, ${up.toFixed(0)} m high`); } }
const all: Cell[] = [], walk = (c: Cell) => { c.kids = [...c.map.values()]; for (const k of c.kids) walk(k); all.push(c); }; walk(root);
for (let l = 0; l <= TILE; l++) await Promise.all(all.filter((c) => c.level === l).map(async (c) => {
  if (c.kids.length) c.things = c.kids.flatMap((k) => k.things); const built: Lump[] = [];
  // things too small or too plain to stand by themselves from here on are built in, each in its own shape for this level, for grown into the ground they would never get coarser; from 400 m on all are
  for (const i of c.things) { const t = things[i], k = kinds[t.k], nt = l < 2 ? k.made[l].n[1] : k.shapes[l].mats.length; if (!nt) continue; if (l >= PAINTED || (l >= 2 && !(k.wordy && t.x !== 0) && nt <= (k.uses > 2 ? 1200 : 30000))) built.push(placed(k.shapes[l], t.at, t.tint)); else c.stay.push(i); }
  const under = c.kids.length ? joined(c.kids.map((k) => k.base)) : c.tris.length ? lumpOf(c.tris) : none(); c.tris = []; const o = { lock: LEVELS[l].size, off: (l === TILE ? [X0, Z0] : [0, 0]) as [number, number] };
  // far off all is one material with its colours in the corners, things and all, and grows together
  if (l >= PAINTED) { const l_ = [under, ...built].filter((q) => q.mats.length); c.lump = l_.length ? await coarser.make(welded(painter.paint(joined(l_))), l, { ...o, paint: 2.5, most: FAR[0] }) : none(); return; }
  c.base = l === 0 ? under : await coarser.make(c.kids.length > 1 ? welded(under) : under, l, o); const l_ = [c.base, ...built].filter((q) => q.mats.length); c.lump = l_.length ? joined(l_) : none();
}));
const top6 = await coarser.make(root.lump, TOP, { lock: 256, off: [X0, Z0], paint: 2.5, most: FAR[1] }); coarser.end(); say(`M triangles by level: ${LEVELS.slice(0, TILE + 1).map((_, l) => (all.filter((c) => c.level === l).reduce((a, c) => a + c.lump.mats.length, 0) / 1e6).toFixed(2)).join(', ')}`);
saveLump(join(WORK, 'top.lump'), top6);
const cells = all.filter((c) => c.lump.mats.length), made = await units(cells.map((c) => ({ lump: c.lump, level: c.level })), join(WORLD, 'mats.bin'), join(WORK, 'cells'));

// --- packs: what is used together lies together. The finest two levels of a kind lie in a pack of its own, for many tiles have it; its others, which are small, with this tile's
const packs: { parts: Buffer[]; size: number }[] = [], lanes = new Map<string, number>(), table: number[][] = [], names: string[] = [], put = (lane: string, z: Buffer, most: number) => { let p = lanes.get(lane); if (p === undefined || packs[p].size + z.length > most) { p = packs.length; packs.push({ parts: [], size: 0 }); lanes.set(lane, p); } const at = packs[p].size; packs[p].parts.push(z); packs[p].size += z.length; return [p, at]; };
cells.forEach((c, i) => { const u = made[i], big = u.z.length > 200e3, [p, at] = put(big ? `cell ${i}` : `cells ${c.level}`, u.z, 1e6); c.unit = table.length; table.push([p, at, u.z.length, ...u.n, ...u.box]); });
const stands = Array.from({ length: TILE }, () => new Set<number>()); for (const c of all) if (c.level < TILE) for (const i of c.stay) stands[c.level].add(things[i].k);
kinds.forEach((k, q) => {
  const z = readFileSync(join(k.dir, 'units.bin')), fine = k.made[0].bytes + k.made[1].bytes; let own = -1; k.units = k.made.map((m, l) => {
    if (!m.n[1]) return -1; if (!stands[l].has(q) && !stands.slice(0, l).some((s) => s.has(q))) return -2; let p: number, at: number;
    if (l < 2) { if (own < 0) { own = packs.length; packs.push({ parts: [z.subarray(0, fine)], size: fine }); } p = own; at = m.at; } else [p, at] = put(`things ${l}`, z.subarray(m.at, m.at + m.bytes), 1e6); table.push([p, at, m.bytes, ...m.n, ...m.box]); return table.length - 1;
  });
});
const files = packs.map((p) => { const b = Buffer.concat(p.parts), n = `p-${stamp(b)}`, f = join(SHIP, 'packs', `${n}.bin`); names.push(n); if (!existsSync(f)) { writeFileSync(`${f}.${process.pid}`, b); renameSync(`${f}.${process.pid}`, f); } return b.length; });

// --- the description
const list: (number | number[])[][] = [], put2: number[] = [], number = new Map<Cell, number>();
for (const c of all) { number.set(c, list.length); const first = put2.length / 16; if (c.level < TILE) for (const i of c.stay) { const t = things[i]; put2.push(...new Uint32Array(t.at.buffer), t.k, t.x, t.tint, 0); } list.push([c.level, ...box(c), c.unit, first, put2.length / 16 - first, c.kids.map((k) => number.get(k)!)]); }
const lamps = info.lights ?? [], lampBin = new Float32Array(lamps.length * LAMP); lamps.map((l) => ({ l, k: Math.floor(l.pos[2] / 32) * 4096 + Math.floor(l.pos[0] / 32) })).sort((a, b) => a.k - b.k).forEach(({ l }, i) => lampNumbers(l, lampBin, i * LAMP));
const thingBin = new Uint8Array(Uint32Array.from(put2).buffer), text = JSON.stringify({ tile: [ti, tj], cells: list, units: table, packs: files, names, kinds: kinds.map((k) => ({ hash: k.hash, units: k.units })), lamps: lamps.length }), mark = stamp(text, thingBin, bytesOf(lampBin));
for (const [n, b] of [['json', Buffer.from(text)], ['things.bin', thingBin], ['lamps.bin', bytesOf(lampBin)]] as const) writeFileSync(join(SHIP, 'tiles', `${id}.${mark}.${n}.gz`), gzipSync(b, { level: 9 }));
const top = root.unit < 0 ? null : table[root.unit]; writeFileSync(join(WORK, 'tile.json'), JSON.stringify({ tile: [ti, tj], mark, fine: !!info.fine, unit: top && [names[top[0]], files[top[0]], ...top.slice(1)], names, bytes: files.reduce((a, b) => a + b, 0), triangles: LEVELS.slice(0, TILE + 1).map((_, l) => all.filter((c) => c.level === l).reduce((a, c) => a + (c.unit < 0 ? 0 : table[c.unit][4]), 0)) })); 
say(`${cells.length} cells, ${packs.length} packs, ${(files.reduce((a, b) => a + b, 0) / 1e6).toFixed(1)} MB; ${mark}`);
