/** The part `walkers` (engine/CONTRACT.md) out of what walkers.py staged: node engine/export/walkers.mjs [stage folder]
 * Every mesh moves (`moving`): per person `<name> body`, bent by the card from the bones in its corner words, and `<name> head`, rigid on the head
 * bone. moves.json and moves.bin go beside it (moves_walkers.json and moves_walkers.bin in the scene) for src/moves/walkers.ts and the card, and walks.bin
 * of walkers_net.mjs (moves_walkers.walks.bin), where the crowd walks. */
import { readFileSync, copyFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { Part } from './part.mjs';

const STAGE = process.argv[2] ?? join(homedir(), 'scratch-ref/sf-drive/work/walkers/stage');
const j = JSON.parse(readFileSync(join(STAGE, 'stage.json'), 'utf8')), bin = readFileSync(join(STAGE, j.bin));
const at = (T, offset, count) => new T(bin.buffer.slice(bin.byteOffset + offset, bin.byteOffset + offset + count * T.BYTES_PER_ELEMENT));
// as people.mjs has the kinds of surface
const KIND = { skin: { flags: [] }, hair: { flags: ['cutout'] }, strands: { flags: [] }, cloth: { flags: [] }, shoes: { flags: [] }, eyes: { flags: [] }, lashes: { flags: [] }, metal: { flags: [] } };

const part = new Part('walkers');
// further pictures of the families (cloth: the threads, a tile), once each
const extra = new Map();
const texture = (f) => { if (!extra.has(f)) extra.set(f, part.texture(part.picture(join(STAGE, f)), 'detail')); return extra.get(f); };
for (const m of j.meshes) {
  const ids = m.materials.map((q) => {
    const pics = {};
    if (q.color) pics.color = part.picture(join(STAGE, q.color));
    if (q.detail) pics.detail = part.picture(join(STAGE, q.detail));
    return part.material({ name: q.name, family: q.family ?? 'pbr', ...KIND[q.kind], ...pics, base: q.base ?? [1, 1, 1], rough: q.rough ?? 1, metal: q.metal ?? 1, bump: 1,
      ...(q.p ? { p: q.weave ? q.p.map((v, i) => (i === 5 ? texture(q.weave) : v)) : q.p } : {}), ...(q.flags ? { flags: q.flags } : {}) });
  });
  const local = at(Uint16Array, m.mats, m.tris);
  part.mesh({
    name: m.name,
    pos: at(Float32Array, m.pos, m.verts * 3),
    nrm: at(Float32Array, m.nrm, m.verts * 3),
    uv: at(Float32Array, m.uv, m.verts * 2),
    x: m.x !== undefined ? at(Uint32Array, m.x, m.verts) : undefined,
    col: m.col !== undefined ? at(Uint8Array, m.col, m.verts * 4) : undefined,
    idx: at(Uint32Array, m.idx, m.tris * 3),
    ...(ids.length === 1 ? { mat: ids[0] } : { mats: Uint16Array.from(local, (i) => ids[i]) }),
  });
}
part.json.moving = j.moving;
part.json.data = 'moves.json';
part.json.files = ['moves.bin'];
copyFileSync(join(STAGE, 'moves.json'), join(part.dir, 'moves.json'));
copyFileSync(join(STAGE, 'moves.bin'), join(part.dir, 'moves.bin'));
// where the crowd walks (walkers_net.mjs): moves_walkers.walks.bin in the scene
if (existsSync(join(STAGE, 'walks.bin'))) { copyFileSync(join(STAGE, 'walks.bin'), join(part.dir, 'moves.walks.bin')); part.json.files.push('moves.walks.bin'); }
else console.log(`no ${join(STAGE, 'walks.bin')}: the crowd has nowhere to walk (run walkers_net.mjs)`);
part.done();
