/**
 * One list of materials and pictures for a whole city of tiles, so that what several tiles use is there once.   node engine/tools/world.ts <city> <part> [<part> ...]
 * Writes scene/<city>.world: world.json (families, pictures, materials, and for every part which of its materials is which here), mats.bin, texrefs.bin, recs.bin, and src/ with links to
 * the pictures, for the parts go on changing while others work on them. pack.ts --world reads it.
 */
import { readFileSync, writeFileSync, mkdirSync, rmSync, renameSync, existsSync, openSync, readSync, closeSync, linkSync, statSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { join, dirname } from 'node:path';
import { homedir } from 'node:os';
import { FLAG, sizeOf, type Mat, type PartFile } from './part.ts';

const BASE = process.env.SF_ENGINE ?? join(homedir(), 'scratch-ref/sf-drive/engine'), PARTS = process.env.SF_PARTS ?? join(BASE, 'parts'), [city, ...names] = process.argv.slice(2), out = join(BASE, 'scene', `${city}.world`), tmp = `${out}.new`, NONE = 0xffffffff;
rmSync(tmp, { recursive: true, force: true }); mkdirSync(tmp, { recursive: true });
const CLASSES = [4096, 2048, 1024, 512, 256], perClass = CLASSES.map(() => 0), hashes = new Map<string, string>(), f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer), F = (v: number) => { f32[0] = v; return u32[0]; };
/** what is in a file; files that several parts share are links, so the inode often says it */
const inodes = new Map<string, string>(), content = (f: string) => { let h = hashes.get(f); if (!h) { const s = statSync(f), id = `${s.dev}:${s.ino}`; h = inodes.get(id); if (!h) { h = createHash('sha1').update(readFileSync(f)).digest('hex').slice(0, 20); inodes.set(id, h); } hashes.set(f, h); } return h; };
interface Pic { class: number; layer: number; use: string; from: object }
const pics = new Map<string, Pic>(), families = ['pbr'], mats: number[] = [], matNames: string[] = [], known = new Map<string, number>(), texrefs: number[] = [], lists = new Map<string, number>(), recs: Uint32Array[] = [], recAt = new Map<string, number>(), map: Record<string, number[]> = {}; let nrec = 0;
function picture(dir: string, n: string, from: string | object | undefined, use: string): number {
  if (!from) return NONE; const files = typeof from === 'string' ? [from] : Object.values(from).filter((v) => v && typeof v !== 'boolean').map((v) => (Array.isArray(v) ? v[0] : v) as string), at = (f: string) => `${n}/${f}`;
  const key = `${use}|${typeof from === 'string' ? content(join(dir, from)) : JSON.stringify(Object.entries(from).map(([k, v]) => [k, typeof v === 'string' ? content(join(dir, v)) : Array.isArray(v) ? [content(join(dir, v[0] as string)), v[1]] : v]))}`; let t = pics.get(key);
  if (!t) {
    const size = Math.max(...files.map((f) => sizeOf(join(dir, f)))); let c = CLASSES.length - 1; while (c > 0 && CLASSES[c] < size * 0.76) c--;
    for (const f of files) { const l = join(tmp, 'src', at(f)); if (!existsSync(l)) { mkdirSync(dirname(l), { recursive: true }); linkSync(join(dir, f), l); } }
    t = { class: c, layer: perClass[c]++, use, from: typeof from === 'string' ? { file: at(from) } : Object.fromEntries(Object.entries(from).map(([k, v]) => [k, Array.isArray(v) ? [at(v[0] as string), v[1]] : typeof v === 'string' ? at(v) : v])) }; pics.set(key, t);
  }
  return ((t.class << 16) | t.layer) >>> 0;
}
for (const n of names) {
  const dir = join(PARTS, n), json = JSON.parse(readFileSync(join(dir, 'part.json'), 'utf8')) as PartFile; let list = 0, rec = 0;
  if (json.textures?.length) { const refs = json.textures.map((t) => picture(dir, n, t.file, t.use)), key = refs.join(); const had = lists.get(key); if (had === undefined) { lists.set(key, (list = texrefs.length)); texrefs.push(...refs); } else list = had; }
  if (json.records?.count) { const b = Buffer.alloc(json.records.count * 16), h = openSync(join(dir, json.bin), 'r'); readSync(h, b, 0, b.length, json.records.offset); closeSync(h); const key = createHash('sha1').update(b).digest('hex'), had = recAt.get(key); if (had === undefined) { recAt.set(key, (rec = nrec)); recs.push(new Uint32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length))); nrec += json.records.count; } else rec = had; }
  map[n] = json.materials.map((m: Mat) => {
    const fam = m.family ?? 'pbr'; let f = families.indexOf(fam); if (f < 0) f = families.push(fam) - 1; let fl = 0; for (const g of m.flags ?? []) { if (!FLAG[g]) throw new Error(`${n}/${m.name}: flag ${g}?`); fl |= FLAG[g]; }
    const b = m.base ?? [1, 1, 1], e = m.emit ?? [0, 0, 0], q = m.p ?? [], w = [f, fl, picture(dir, n, m.color, fl & 1 ? 'cutout' : 'color'), picture(dir, n, m.detail, 'detail'), picture(dir, n, m.height, 'linear'), picture(dir, n, m.emissive, 'color'), list, rec,
      F(b[0]), F(b[1]), F(b[2]), F(m.rough ?? 1), F(m.metal ?? (m.detail ? 1 : 0)), F(m.bump ?? 1), ...(m.when === 'night' ? [F(-1), F(-1)] : Array.isArray(m.when) ? [F(m.when[0]), F(m.when[1])] : [F(0), F(0)]), F(e[0]), F(e[1]), F(e[2]), 0, ...Array.from({ length: 12 }, (_, i) => F(q[i] ?? 0))];
    const label = `${n.split('@')[0]}/${m.name}`, key = `${label}|${w.join()}`; let k = known.get(key); if (k === undefined) { k = matNames.push(label) - 1; mats.push(...w); known.set(key, k); } return k;
  });
}
const rec = new Uint32Array(Math.max(4, nrec * 4)); { let at = 0; for (const r of recs) { rec.set(r, at); at += r.length; } } const save = (f: string, a: Uint32Array) => writeFileSync(join(tmp, f), new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
save('mats.bin', Uint32Array.from(mats)); save('texrefs.bin', Uint32Array.from(texrefs.length ? texrefs : [NONE])); save('recs.bin', rec);
const info = { families, classes: CLASSES, layers: perClass, pictures: [...pics.values()], materials: matNames, map }; writeFileSync(join(tmp, 'world.json'), JSON.stringify(info)); writeFileSync(join(tmp, 'scene.json'), JSON.stringify(info));
execFileSync(join(homedir(), 'scratch-ref/sf-drive/venv/bin/python'), ['-I', join(import.meta.dirname, 'textures.py'), tmp, join(tmp, 'src'), BASE], { stdio: 'inherit' });      // packed pictures, for the scenes that tools/mark.mjs looks at
if (existsSync(out)) { rmSync(`${out}.old`, { recursive: true, force: true }); renameSync(out, `${out}.old`); } renameSync(tmp, out);
console.log(`${names.length} parts, ${matNames.length} materials of ${Object.values(map).reduce((a, m) => a + m.length, 0)}, ${pics.size} pictures (${perClass.map((n, i) => `${n} of ${CLASSES[i]}`).join(', ')}), ${texrefs.length} in lists`);
