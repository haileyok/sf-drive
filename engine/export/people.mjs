/** The part `people` (engine/CONTRACT.md) out of what people.py staged: node engine/export/people.mjs [stage folder]
 *  Each person one mesh in their own frame (posed and scaled, soles on y = 0), placed by one instance; pictures and materials of their own. */
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { Part, PARTS } from './part.mjs';
import { addCoupe } from './people_coupe.mjs';

const STAGE = process.argv[2] ?? join(homedir(), 'scratch-ref/sf-drive/work/player/engine/stage');
const stage = JSON.parse(readFileSync(join(STAGE, 'stage.json'), 'utf8'));
const bin = readFileSync(join(STAGE, 'people.bin'));
const at = (T, offset, count) => new T(bin.buffer.slice(bin.byteOffset + offset, bin.byteOffset + offset + count * T.BYTES_PER_ELEMENT));

// what each kind of surface is, before the families of their own (skin, hair, cloth) come
const KIND = {
  skin: { flags: [] },
  hair: { flags: ['cutout'] },          // the picture's alpha says how much hair is there: thin ends, the hairline
  cloth: { flags: [] },
  shoes: { flags: [] },
  eyes: { flags: [] },
  lashes: { flags: [] },                // her lashes are ribbons cut out already
  metal: { flags: [] },
};

const part = new Part('people');
for (const m of stage.meshes) {
  const ids = m.materials.map((q) => {
    const color = part.picture(join(STAGE, q.color)), detail = part.picture(join(STAGE, q.detail));
    return part.material({ name: q.name, family: 'pbr', ...KIND[q.kind], color, detail, base: q.base ?? [1, 1, 1], rough: q.rough ?? 1, metal: q.metal ?? 1, bump: 1 });
  });
  const local = at(Uint16Array, m.mats, m.tris), mats = Uint16Array.from(local, (i) => ids[i]);
  const mesh = part.mesh({
    name: m.name,
    pos: at(Float32Array, m.pos, m.verts * 3),
    nrm: at(Float32Array, m.nrm, m.verts * 3),
    uv: at(Float32Array, m.uv, m.verts * 2),
    idx: at(Uint32Array, m.idx, m.tris * 3),
    mats,
  });
  part.instance(mesh, m.m);
}
// the coupe at the kerb beside her (people_coupe.py placed it)
const coupeAt = join(STAGE, 'coupe.json'), coupe = existsSync(coupeAt) ? JSON.parse(readFileSync(coupeAt, 'utf8')) : null;
if (coupe) console.log(`coupe: ${await addCoupe(part, coupe)} triangles`);
part.done();
// who stands where and why (people.py), and where the coupe is, beside the part for whoever places a camera
const sceneAt = join(STAGE, 'scene.json');
if (existsSync(sceneAt)) {
  const scene = JSON.parse(readFileSync(sceneAt, 'utf8'));
  if (coupe) scene.coupe = coupe;
  writeFileSync(join(PARTS, 'people', 'scene.json'), JSON.stringify(scene, null, 1));
}
