/** Has tools/map.mjs do steps again for some tiles.   node engine/tools/redo.mjs <city> <plain|fine> <step,step> "i,j i,j ..."   (the tile itself is always built again) */
import { readFileSync, writeFileSync, existsSync } from 'node:fs'; import { join } from 'node:path'; import { homedir } from 'node:os';
const [city, finish, steps, tiles] = process.argv.slice(2), dir = join(process.env.SF_ENGINE ?? join(homedir(), 'scratch-ref/sf-drive/engine'), 'scene', `${city}.state`, finish); let n = 0;
for (const t of tiles.trim().split(/\s+/)) { const f = join(dir, `${t.replace(',', '_')}.json`); if (!existsSync(f)) continue; const q = JSON.parse(readFileSync(f, 'utf8')); for (const s of [...steps.split(','), 'tile']) { delete q.done[s]; delete q.failed[s]; } writeFileSync(f, JSON.stringify(q)); n++; }
console.log(`${n} tiles to be done again`);
