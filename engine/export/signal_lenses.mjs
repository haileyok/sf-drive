/**
 * The lit lenses of the signal heads. Those of parts props@i_j shine by themselves on the card: each lens of a head whose group has a plan is a mesh whose
 * surface (wgsl/surfaces/signal.wgsl) burns while that plan says so, from its word and the signal clock (env.time, the seconds the movers have run). The
 * word is in every corner's x (it stays when the far cells build the meshes in) and in the instance's word. Part traffic then lights none itself.
 * SF_LENSES=traffic goes back to part traffic lighting the nearest heads (moves/traffic.ts), with the lenses of props dark where a plan rules them.
 */
import { flatten, openGlb } from './glb.mjs';

/** traffic.ts: T = START + the movers' seconds; seconds of a group's green in which the count runs (the hand flashes) */
export const START = 26.6, CLEAR = 11;
export const CARD = process.env.SF_LENSES !== 'traffic';
/** cd/m2 and colour when lit, by the slot of the library's lens material */
export const LIT = { lens_red: [7000, [1, 0.06, 0.02]], lens_yellow: [9000, [1, 0.42, 0.02]], lens_green: [8000, [0.08, 1, 0.62]], ped_walk: [3000, [0.86, 0.92, 1]], ped_hand: [3000, [1, 0.38, 0.06]], ped_count: [2600, [1, 0.38, 0.06]] };
/** signal.wgsl: which light of its group a lens is */
export const ROLE = { lens_red: 0, lens_yellow: 1, lens_green: 2, ped_walk: 3, ped_hand: 4, ped_count: 5 };

/** The lenses of one head form by slot, in its own coordinates, 3 mm in front of the unlit ones that part props draws, so that a ray meets the lit one first. */
export async function lensesOf(file, node) {
  const g = await openGlb(file), out = {};
  for (const n of flatten(g, (q) => q === node)) for (const p of n.prims) {
    const slot = (g.json.materials[p.material]?.name ?? '').replace(/\.\d+$/, '');
    if (!(slot in LIT)) continue;
    const l = (out[slot] ??= { pos: [], nrm: [], idx: [] }), base = l.pos.length / 3;
    for (let i = 0; i < p.pos.length; i += 3) { l.pos.push(p.pos[i] + p.nrm[i] * 0.003, p.pos[i + 1] + p.nrm[i + 1] * 0.003, p.pos[i + 2] + p.nrm[i + 2] * 0.003); l.nrm.push(p.nrm[i], p.nrm[i + 1], p.nrm[i + 2]); }
    for (const v of p.idx) l.idx.push(base + v);
  }
  return out;
}

/**
 * The instance word of a lens that shines by itself (signal.wgsl): bits 0-2 its role, 3-9 the plan's cycle in seconds, 10-19 the shift and 20-29 the
 * group's green in tenths of a second, 30-31 its yellow (3 s and half a second each). `group`: { plan, phases } (the phases in which the group has green;
 * the first is taken: 165 of the city's 6,614 groups, all of them for people on foot, have green in two).
 * With u = (env.time + shift) mod cycle: green while u < green, yellow till green + yellow, red after, as traffic.ts light() has it at T = START + env.time.
 */
export function lensWord(slot, group) {
  const p = group.plan, i = group.phases[0], ph = p.phases[i], cycle = Math.round(p.cycle);
  let before = 0;
  for (let k = 0; k < i; k++) before += p.phases[k].green + p.phases[k].yellow + p.phases[k].allred;
  const shift = Math.round((((START + p.offset - before) % cycle) + cycle) % cycle * 10) % (cycle * 10);
  if (cycle > 127 || Math.round(ph.green * 10) > 1023 || ph.yellow < 3 || ph.yellow > 4.5) throw new Error(`plan ${p.id}: cycle ${p.cycle}, green ${ph.green}, yellow ${ph.yellow} don't fit a lens's word`);
  return (ROLE[slot] | (cycle << 3) | (shift << 10) | (Math.round(ph.green * 10) << 20) | ((Math.round((ph.yellow - 3) * 2) & 3) << 30)) >>> 0;
}

/** The material of a lens that shines by itself (signal.wgsl): p[0] the seconds of the count, p[1] the plans' start (the hand flashes with T). */
export function cardMaterial(part, slot, man) {
  const d = man.materials[slot] ?? {}, [nits, c] = LIT[slot];
  return part.material({ name: `signal ${slot}`, family: 'signal', base: (d.color && typeof d.color !== 'string') ? d.color : [0.2, 0.2, 0.2], rough: 0.25, metal: 0, flags: ['lit', 'nocast'], emit: c.map((v) => +(v * nits).toFixed(1)), p: [CLEAR, START, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] });
}
