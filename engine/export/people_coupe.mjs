/** The coupe parked by the player (part `people`): body, wheels, steering wheel and doors of its close-up model, placed as the game puts them together
 *  (src/world/traffic/traffic.ts: wheel, helm, hinge), on the ground as people_coupe.py found it.
 *    import { addCoupe } from './people_coupe.mjs'; await addCoupe(part, JSON.parse(readFileSync('stage/coupe.json')));
 *  Run by itself it writes a part `coupe` with nothing else in it, to look at: node engine/export/people_coupe.mjs [stage folder] */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { addGlb, readManifest, openGlb, flatten } from './glb.mjs';
import { Part, ORIGIN } from './part.mjs';

const PROPS = join(homedir(), 'scratch-ref/sf-drive/round7/assets/props');

/** Babylon's yaw-pitch-roll as rows of a 3x4 matrix (as props.mjs has it), in scene coordinates. */
function matrix(x, y, z, h, pitch = 0, roll = 0) {
  const cy = Math.cos(h), sy = Math.sin(h), cp = Math.cos(pitch), sp = Math.sin(pitch), cr = Math.cos(roll), sr = Math.sin(roll);
  const m = [cr * cy + sr * sp * sy, sr * cp, -cr * sy + sr * sp * cy, -sr * cy + cr * sp * sy, cr * cp, sr * sy + cr * sp * cy, cp * sy, -sp, cp * cy];
  return [m[0], m[3], m[6], x - ORIGIN[0], m[1], m[4], m[7], y - ORIGIN[1], m[2], m[5], m[8], z - ORIGIN[2]];
}
/** A times B, both rows of 3x4. */
function times(A, B) {
  const r = new Array(12);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 4; j++) r[i * 4 + j] = A[i * 4] * B[j] + A[i * 4 + 1] * B[4 + j] + A[i * 4 + 2] * B[8 + j] + (j === 3 ? A[i * 4 + 3] : 0);
  return r;
}

/** What the coupe's slots become. Paint: clear coat over a metallic base (car_paint.wgsl), the colour from the instance. Inside the head lamps, behind
 *  their clear covers (car_panes, glass already): the bowl, the projector and the three LED dots are an aluminised reflector, as they are in a lamp. */
function override(slot, m) {
  if (slot === 'paint') return { ...m, family: 'car_paint', rough: 1, metal: 1, p: [0, 1, 1, 0.36, 0, 0, 0, 0, 0, 0, 0, 0] };
  if (slot === 'head') { const { color, ...rest } = m; return { ...rest, base: [0.85, 0.85, 0.84], rough: 0.06, metal: 1 }; }
  return m;
}

/** The projector of each head lamp gets its lens: a glass dome 2 mm before the reflector it sits on (the model has the reflector's disc only). */
async function lenses(part, file, key) {
  const g = await openGlb(file), body = flatten(g, (n) => n === `${key}.l0`)[0];
  const P = [], N = [], I = [];
  for (const p of body.prims) {
    if ((g.json.materials[p.material]?.name ?? '').replace(/\.\d+$/, '') !== 'head') continue;
    const keep = new Map();
    for (let t = 0; t < p.idx.length; t += 3) {
      const c = [0, 1, 2].map((k) => p.idx[t + k]);
      // the projector's disc: 26 mm across, at the middle of each lamp, facing forward
      if (!c.every((v) => Math.abs(Math.abs(p.pos[v * 3]) - 0.65) < 0.016 && Math.abs(p.pos[v * 3 + 1] - 0.647) < 0.016 && p.pos[v * 3 + 2] > 1.89)) continue;
      for (const v of c) {
        if (!keep.has(v)) { keep.set(v, P.length / 3); for (let k = 0; k < 3; k++) { P.push(p.pos[v * 3 + k] + p.nrm[v * 3 + k] * 0.002); N.push(p.nrm[v * 3 + k]); } }
        I.push(keep.get(v));
      }
    }
  }
  if (!I.length) return null;
  const mat = part.material({ name: 'coupe projector lens', flags: ['glass'], base: [0.92, 0.92, 0.92], rough: 0.02, metal: 0 });
  return part.mesh({ name: 'coupe projector lenses', pos: Float32Array.from(P), nrm: Float32Array.from(N), idx: Uint32Array.from(I), mat });
}

export async function addCoupe(part, at) {
  const man = readManifest(PROPS), key = at.key, k = man.kinds[key];
  const file = join(man.dir, k.near);
  const nodes = [`${key}.l0`, `${key}.wheel.l0`, `${key}.steer.l0`, `${key}.door_l.l0`, `${key}.door_r.l0`];
  const { meshes, tris } = await addGlb(part, file, { nodes, materials: man.materials, override, prefix: 'coupe ' });
  // the instance's word for car_paint: the paint, and a light road film (it is driven every day, and washed now and then)
  const M = matrix(at.x, at.y, at.z, at.heading, at.pitch, at.roll), word = { x: ((((at.dirt ?? 20) & 255) << 24) | (at.paint & 0xffffff)) >>> 0 || 1 };
  part.instance(meshes.get(`${key}.l0`), M, word);
  const lens = await lenses(part, file, key);
  if (lens !== null) part.instance(lens, M);
  // the wheels: the left ones turned round about the upright, so that their outside faces out
  for (const [hx, hy, hz] of k.wheels) {
    const f = hx < 0 ? -1 : 1;
    part.instance(meshes.get(`${key}.wheel.l0`), times(M, [f, 0, 0, hx, 0, 1, 0, hy, 0, 0, f, hz]), word);
  }
  // the steering wheel in its place, leaning away from the driver; turned straight
  const [x, y, z, lean] = k.helm, cl = Math.cos(lean), sl = Math.sin(lean);
  part.instance(meshes.get(`${key}.steer.l0`), times(M, [1, 0, 0, x, 0, cl, -sl, y, 0, sl, cl, z]), word);
  // the doors shut, at their hinges
  k.doors.forEach(([dx, dy, dz], i) => part.instance(meshes.get(`${key}.door_${'lr'[i]}.l0`), times(M, [1, 0, 0, dx, 0, 1, 0, dy, 0, 0, 1, dz]), word));
  return tris;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const stage = process.argv[2] ?? join(homedir(), 'scratch-ref/sf-drive/work/player/engine/stage');
  const part = new Part('coupe');
  const tris = await addCoupe(part, JSON.parse(readFileSync(join(stage, 'coupe.json'), 'utf8')));
  part.done();
  console.log(`coupe: ${tris} triangles`);
}
