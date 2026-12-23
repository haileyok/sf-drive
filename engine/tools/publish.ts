/** The pictures of a city of tiles and its page's description (scene.json), from its list of materials; quick when little is new.   node engine/tools/publish.ts <city>       after tools/top.ts */
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';
const BASE = process.env.SF_ENGINE ?? join(homedir(), 'scratch-ref/sf-drive/engine'), [city] = process.argv.slice(2), world = join(BASE, 'scene', `${city}.world`), ship = join(BASE, 'ship', city); mkdirSync(join(ship, 'pic'), { recursive: true });
execFileSync(join(homedir(), 'scratch-ref/sf-drive/venv/bin/python'), ['-I', join(import.meta.dirname, 'ship_pictures.py'), world, join(world, 'src'), BASE, ship, '72', 'sizes'], { stdio: 'inherit' });
const w = JSON.parse(readFileSync(join(world, 'world.json'), 'utf8')) as { families: string[]; classes: number[]; layers: number[]; materials: string[] }, movers = JSON.parse(readFileSync(join(ship, 'movers.json'), 'utf8')) as string[];
const text = JSON.stringify({ families: w.families, classes: w.classes, layers: w.layers, materials: w.materials, movers, cells: true, pics: JSON.parse(readFileSync(join(ship, 'pictures.json'), 'utf8')) }); rmSync(join(ship, 'pictures.json')); writeFileSync(join(ship, 'scene.json'), text); writeFileSync(join(ship, 'scene.json.gz'), gzipSync(text, { level: 9 })); console.log(`${w.materials.length} materials, scene.json ${(text.length / 1e6).toFixed(1)} MB`);
