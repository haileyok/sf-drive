/** The part `people` (engine/CONTRACT.md) out of what people.py staged: node engine/export/people.mjs [stage folder]
 *  Each person one mesh in their own frame (posed and scaled, soles on y = 0), placed by one instance; pictures and materials of their own. */
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { Part, PARTS } from './part.mjs';
import { addCoupe } from './people_coupe.mjs';

const STAGE = process.argv[2] ?? join(homedir(), 'scratch-ref/sf-drive/work/player/engine/stage');
// the crowd (stage.json, people.bin), and people staged by themselves (her.json: the player; cafe.json: the woman at the café table), all from
// people.py. One staged by herself takes the place of the crowd's meshes she names in `replaces`
const stages = [];
const own = ['her.json', 'cafe.json'].filter((f) => existsSync(join(STAGE, f))).map((f) => JSON.parse(readFileSync(join(STAGE, f), 'utf8')));
const gone = new Set(own.flatMap((j) => j.replaces ?? []));
if (existsSync(join(STAGE, 'her.json'))) gone.add('the player');            // a crowd staged before she had a stage of her own carries her too
if (existsSync(join(STAGE, 'stage.json'))) {
  const j = JSON.parse(readFileSync(join(STAGE, 'stage.json'), 'utf8'));
  stages.push({ meshes: j.meshes.filter((m) => ![...gone].some((g) => m.name.startsWith(g))), bin: readFileSync(join(STAGE, j.bin ?? 'people.bin')) });
}
for (const j of own) stages.push({ meshes: j.meshes, bin: readFileSync(join(STAGE, j.bin)) });

// what each kind of surface is, before the families of their own (skin, hair, cloth) come
const KIND = {
  skin: { flags: [] },
  hair: { flags: ['cutout'] },          // the picture's alpha says how much hair is there: thin ends, the hairline
  strands: { flags: [] },               // single hairs, ribbons: the family `hair` shades them
  cloth: { flags: [] },
  shoes: { flags: [] },
  eyes: { flags: [] },
  lashes: { flags: [] },                // her lashes are ribbons cut out already
  metal: { flags: [] },
};

const part = new Part('people');
// further pictures of the families (cloth: the threads, a tile), once each, numbered in the order they come
const extra = new Map();
const texture = (f) => { if (!extra.has(f)) extra.set(f, part.texture(part.picture(join(STAGE, f)), 'detail')); return extra.get(f); };
for (const { meshes, bin } of stages) {
  const at = (T, offset, count) => new T(bin.buffer.slice(bin.byteOffset + offset, bin.byteOffset + offset + count * T.BYTES_PER_ELEMENT));
  for (const m of meshes) {
    const ids = m.materials.map((q) => {
      const pics = {};
      if (q.color) pics.color = part.picture(join(STAGE, q.color));
      if (q.detail) pics.detail = part.picture(join(STAGE, q.detail));
      if (q.height) pics.height = part.picture(join(STAGE, q.height));
      return part.material({ name: q.name, family: q.family ?? 'pbr', ...KIND[q.kind], ...pics, base: q.base ?? [1, 1, 1], rough: q.rough ?? 1, metal: q.metal ?? 1, bump: 1,
        ...(q.p ? { p: q.weave ? q.p.map((v, i) => (i === 5 ? texture(q.weave) : v)) : q.p } : {}), ...(q.flags ? { flags: q.flags } : {}) });
    });
    const local = at(Uint16Array, m.mats, m.tris), mats = Uint16Array.from(local, (i) => ids[i]);
    const mesh = part.mesh({
      name: m.name,
      pos: at(Float32Array, m.pos, m.verts * 3),
      nrm: at(Float32Array, m.nrm, m.verts * 3),
      uv: at(Float32Array, m.uv, m.verts * 2),
      x: m.x !== undefined ? at(Uint32Array, m.x, m.verts) : undefined,
      idx: at(Uint32Array, m.idx, m.tris * 3),
      ...(ids.length === 1 ? { mat: ids[0] } : { mats }),
    });
    // `form`: which picture draws it, where a thing comes twice (hair: every strand for the reference, every fourth twice as wide for the live one)
    part.instance(mesh, m.m, m.form ? { form: m.form } : {});
  }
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
