/** The pictures of a city of tiles and its page's description (scene.json), from its list of materials; quick when little is new.   node engine/tools/publish.ts <city>       after tools/top.ts */
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';
const BASE = process.env.SF_ENGINE ?? join(homedir(), 'scratch-ref/sf-drive/engine'), [city] = process.argv.slice(2), world = join(BASE, 'scene', `${city}.world`), ship = join(BASE, 'ship', city); mkdirSync(join(ship, 'pic'), { recursive: true });
execFileSync(join(homedir(), 'scratch-ref/sf-drive/venv/bin/python'), ['-I', join(import.meta.dirname, 'ship_pictures.py'), world, join(world, 'src'), BASE, ship, '72', 'sizes'], { stdio: 'inherit' });
const w = JSON.parse(readFileSync(join(world, 'world.json'), 'utf8')) as { families: string[]; classes: number[]; layers: number[]; materials: string[] }, movers = JSON.parse(readFileSync(join(ship, 'movers.json'), 'utf8')) as string[];
const text = JSON.stringify({ families: w.families, classes: w.classes, layers: w.layers, materials: w.materials, movers, cells: true, pics: JSON.parse(readFileSync(join(ship, 'pictures.json'), 'utf8')) }); rmSync(join(ship, 'pictures.json')); writeFileSync(join(ship, 'scene.json'), text); writeFileSync(join(ship, 'scene.json.gz'), gzipSync(text, { level: 9 })); console.log(`${w.materials.length} materials, scene.json ${(text.length / 1e6).toFixed(1)} MB`);
// the ground and walls of every tile for whoever walks and drives (export/walk_tile.mjs, src/where.ts): one small file a tile, packed, fine where there is one, else plain; and a list of them
{ const out = join(ship, 'walk'), have: [number, number, number][] = []; mkdirSync(out, { recursive: true });
  for (const d of [join(BASE, 'parts'), join(BASE, 'parts_plain')]) if (existsSync(d)) for (const f of readdirSync(d)) { const m = /^walk@(-?\d+)_(-?\d+)$/.exec(f), i = Number(m?.[1]), j = Number(m?.[2]), from = join(d, f, 'walk.bin'); if (!m || have.some((t) => t[0] === i && t[1] === j) || !existsSync(from)) continue; const to = join(out, `${i}_${j}.bin.gz`), s = statSync(from); have.push([i, j, s.size]); if (existsSync(to) && statSync(to).mtimeMs > s.mtimeMs) continue; const b = readFileSync(from); writeFileSync(join(out, `${i}_${j}.bin`), b); writeFileSync(to, gzipSync(b, { level: 9 })); }
  writeFileSync(join(out, 'index.json'), JSON.stringify({ tiles: have })); console.log(`${have.length} tiles to walk and drive on`); }
