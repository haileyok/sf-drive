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
// the ground and walls of every tile for whoever walks and drives (export/walk_tile.mjs, src/where.ts) and the crowd's lines (src/moves/walkers.ts): small files a tile, packed, fine where there is one, else
// plain; and a list of each, with the city's counts for the crowd from any of them
{ const lists: Record<string, [number, number, number][]> = { walk: [], crowd: [] }; let all: Record<string, unknown> = {}; for (const k in lists) mkdirSync(join(ship, k), { recursive: true });
  for (const d of [join(BASE, 'parts'), join(BASE, 'parts_plain')]) if (existsSync(d)) for (const f of readdirSync(d)) { const m = /^walk@(-?\d+)_(-?\d+)$/.exec(f), i = Number(m?.[1]), j = Number(m?.[2]); if (!m) continue; for (const k in lists) {
    const from = join(d, f, `${k}.bin`), to = join(ship, k, `${i}_${j}.bin.gz`); if (lists[k].some((t) => t[0] === i && t[1] === j) || !existsSync(from)) continue; const s = statSync(from); lists[k].push([i, j, s.size]); const old = existsSync(to) && statSync(to).mtimeMs > s.mtimeMs; if (old && (k !== 'crowd' || Object.keys(all).length)) continue;
    const b = readFileSync(from); if (k === 'crowd') { const h = JSON.parse(b.subarray(4, 4 + b.readUInt32LE(0)).toString('utf8')); if (!Object.keys(all).length) all = { ...h.all, start: h.start, clear: h.clear }; } if (!old) writeFileSync(to, gzipSync(b, { level: 9 })); } }
  writeFileSync(join(ship, 'walk/index.json'), JSON.stringify({ tiles: lists.walk })); writeFileSync(join(ship, 'crowd/index.json'), JSON.stringify({ ...all, tiles: lists.crowd })); console.log(`${lists.walk.length} tiles to walk and drive on, ${lists.crowd.length} with a crowd`); }
