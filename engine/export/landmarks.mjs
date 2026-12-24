/** Part `landmarks`, step 2 of 2: what landmarks_prep.py put together, written with part.mjs.
 *    python engine/export/landmarks_prep.py [dump] [prep]  &&  [SF_TILES="i,j ..." | SF_TILE=far] [SF_FINISH=plain] node engine/export/landmarks.mjs [prep]
 * The landmarks of blender/landmarks at their finest (one mesh each, scene coordinates, identity instance), the far land with the bay, the bridge,
 * the lights of the heroes. */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { Part, PARTS, FINISH, tilesOf } from './part.mjs';

const PREP = process.argv[2] ?? join(homedir(), 'scratch-ref/sf-drive/work/landmarks/eng/prep');
const j = JSON.parse(readFileSync(join(PREP, 'prep.json'), 'utf8'));
const bin = readFileSync(join(PREP, 'prep.bin'));
const view = (T, at, n) => new T(bin.buffer.slice(bin.byteOffset + at, bin.byteOffset + at + n * T.BYTES_PER_ELEMENT));

/** One part: the meshes given, with only the materials they use (renumbered), and the lights given. */
function write(name, meshes, lights) {
  const part = new Part(name), pic = (ref) => (ref.startsWith('src:') ? part.picture(ref.slice(4), ref.slice(4).split('/').pop()) : part.picture(join(PREP, ref)));
  const used = new Map(), own = (k) => { if (!used.has(k)) { const m = j.materials[k], out = { ...m }; /* the lights across the bay: seven to sixteen km of sea air lie between (the engine's haze is thinner), and at a third of their light they keep their colours */ if (/^far /.test(m.name) && m.emit) out.emit = m.emit.map((v) => v * 0.3); /* flats: seen through curtains, and dimmer than offices */ if (/_home_/.test(m.name) && m.emit) out.emit = m.emit.map((v) => v * 0.4); if (m.color) out.color = pic(m.color); if (m.detail) out.detail = pic(m.detail); if (m.emissive) out.emissive = pic(m.emissive); used.set(k, part.material(out)); } return used.get(k); };
  let tris = 0;
  for (const m of meshes) {
    const a = { name: m.name, pos: view(Float32Array, m.pos, m.verts * 3), nrm: view(Float32Array, m.nrm, m.verts * 3), idx: view(Uint32Array, m.idx, m.tris * 3) };
    if (m.uv !== undefined) a.uv = view(Float32Array, m.uv, m.verts * 2);
    if (m.col !== undefined) a.col = view(Uint8Array, m.col, m.verts * 4);
    if (m.x !== undefined) a.x = view(Uint32Array, m.x, m.verts);
    if (m.mats !== undefined) a.mats = view(Uint16Array, m.mats, m.tris).map(own); else a.mat = own(m.mat);
    // Broadway's tunnel: its tiles are a pale cream gone yellow, not mustard
    if (m.name === 'broadway_tunnel') { const raw = view(Uint16Array, m.mats, m.tris), tile = j.materials.findIndex((q) => q.name === 'lme_tunnel_tiles'), done = new Uint8Array(m.verts); for (let t = 0; t < m.tris; t++) if (raw[t] === tile) for (let k = 0; k < 3; k++) { const v = a.idx[t * 3 + k]; if (done[v]) continue; done[v] = 1; [206, 200, 172].forEach((c, q) => { a.col[v * 4 + q] = Math.round(a.col[v * 4 + q] * 0.2 + c * 0.8); }); } }
    part.instance(part.mesh(a)); tris += m.tris;
  }
  // Broadway's tunnel is no room behind glass: who drives in it asks the lamps in the open (wgsl/live.wgsl)
  for (const l of lights) part.light(/Broadway tunnel/.test(l.why ?? '') ? { ...l, inside: false } : l);
  part.done(); console.log(`${name}: ${meshes.length} meshes, ${(tris / 1e6).toFixed(2)} M triangles, ${used.size} materials, ${lights.length} lights`);
}

// by the city's tiles (CONTRACT.md "The whole map"): a landmark in the tile of its origin, landmarks@i_j; what stands outside tiles -17..5, -21..1
// (Coit Tower, Saints Peter and Paul) and all that has no origin (far land, bay, bridge, the lights across the bay) in landmarks@far. A light goes
// with the landmark whose box holds it (the smallest), else with the tile it stands in.
//   SF_TILES="i,j ..." or SF_TILE=i,j: those tiles (a tile without a landmark gets no part); SF_TILE=far: landmarks@far; neither: every tile with a
//   landmark and far. SF_FINISH=plain writes to parts_plain: the landmarks have one finish, so plain is the same as fine.
const I0 = -17, I1 = 5, J0 = -21, J1 = 1;
const tileOf = (x, z) => { const i = Math.round(x / 256), k = Math.round(z / 256); return i >= I0 && i <= I1 && k >= J0 && k <= J1 ? `landmarks@${i}_${k}` : 'landmarks@far'; };
const groups = new Map(), lightsOf = new Map(), put = (g, m, to) => { if (!to.has(g)) to.set(g, []); to.get(g).push(m); };
// the land and the sea round the city are GROUND's (ground@far, cut round the map); here only with SF_LANDMARKS_LAND=1
const LAND = process.env.SF_LANDMARKS_LAND === '1';
for (const m of j.meshes) if (LAND || !/^(far land|bay)$/.test(m.name)) put(m.at ? tileOf(m.at[0], m.at[1]) : 'landmarks@far', m, groups);
const boxes = j.meshes.filter((m) => m.at).map((m) => {
  const p = new Float32Array(bin.buffer, bin.byteOffset + m.pos, m.verts * 3), b = [Infinity, Infinity, -Infinity, -Infinity, Infinity, -Infinity];
  for (let v = 0; v < p.length; v += 3) { b[0] = Math.min(b[0], p[v]); b[1] = Math.min(b[1], p[v + 2]); b[2] = Math.max(b[2], p[v]); b[3] = Math.max(b[3], p[v + 2]); b[4] = Math.min(b[4], p[v + 1]); b[5] = Math.max(b[5], p[v + 1]); }
  return { g: tileOf(m.at[0], m.at[1]), b, a: (b[2] - b[0]) * (b[3] - b[1]) };
});
for (const l of j.lights ?? []) {
  const [x, y, z] = l.pos, own = boxes.filter(({ b }) => x >= b[0] - 2 && x <= b[2] + 2 && z >= b[1] - 2 && z <= b[3] + 2 && y >= b[4] - 2 && y <= b[5] + 2).sort((p, q) => p.a - q.a)[0];
  put(own ? own.g : tileOf(x, z), l, lightsOf);
}
const asked = tilesOf(), words = (process.env.SF_TILES ?? process.env.SF_TILE ?? '').split(/\s+/);
const want = asked.length || words.includes('far') ? [...asked.map(([i, k]) => `landmarks@${i}_${k}`), ...(words.includes('far') ? ['landmarks@far'] : [])] : [...groups.keys()];
console.log(`landmarks, ${FINISH} -> ${PARTS}: ${want.length} tiles asked, ${want.filter((g) => groups.has(g)).length} with landmarks`);
for (const g of want) if (groups.has(g)) write(g, groups.get(g), lightsOf.get(g) ?? []);
