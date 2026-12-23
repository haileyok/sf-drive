/**
 * Which walk@i_j parts are older than a part they are made from (export/walk_tile.mjs reads the tile's ground, houses, items, props, trees and landmarks, and its
 * neighbours' near the borders): node engine/tools/walk_stale.mjs [plain|fine] prints them as SF_TILES="i,j ...", to be made again after the others are done.
 * A walk part made before its neighbour's ground takes the round's heights there, and the two disagree on their border (tools/where_test.ts borders).
 */
import { readdirSync, statSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';

const FINISH = process.argv[2] ?? 'plain', root = join(homedir(), 'scratch-ref/sf-drive/engine', FINISH === 'fine' ? 'parts' : 'parts_plain');
const KINDS = ['ground', 'houses', 'items', 'props', 'trees', 'landmarks'];
const time = (d) => { const f = join(root, d, 'part.json'); return existsSync(f) ? statSync(f).mtimeMs : 0; };
const stale = [];
for (const d of readdirSync(root)) {
  const m = /^walk@(-?\d+)_(-?\d+)$/.exec(d); if (!m) continue;
  const i = +m[1], j = +m[2], made = time(d);
  let newer = '';
  for (let dj = -1; dj <= 1 && !newer; dj++) for (let di = -1; di <= 1 && !newer; di++) for (const k of KINDS) if (time(`${k}@${i + di}_${j + dj}`) > made) { newer = `${k}@${i + di}_${j + dj}`; break; }
  if (newer) stale.push([i, j, newer]);
}
for (const [i, j, why] of stale) console.error(`walk@${i}_${j}: ${why} is newer`);
console.log(`SF_TILES="${stale.map(([i, j]) => `${i},${j}`).join(' ')}"`);
