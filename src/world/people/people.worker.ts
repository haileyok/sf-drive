import { Net } from "./net";
import { Things } from "./things";
import { Sim, SIZE, type Look, type Person, type World } from "./sim";

/** People come from here: ten times a second the page says how things stand and gets back what the card needs of everybody, see crowd.ts. */
export interface Begin { walks: string; looks: Look[]; most: number }
export interface Ask { world: World; /** which looks have their finest form on the card */ seated: Uint8Array; first: boolean; data: Float32Array<ArrayBuffer>; road: Float32Array<ArrayBuffer>; treads: Float32Array<ArrayBuffer> }
export interface Answer { ready?: boolean; why?: string; data?: Float32Array<ArrayBuffer>; count?: number[]; road?: Float32Array<ArrayBuffer>; onRoad?: number; treads?: Float32Array<ArrayBuffer>; treading?: number; /** metres to the nearest person of each look, and a little more behind one's back */ near?: number[]; ms?: number }

/** Metres up to which each form is used; whoever is a little past a border keeps the form they have. */
const ENDS = [9, 38, 120, 215], SLACK = 1.06;
/** Metres around the eye within which people go round what stands on the pavement; so long the first step waits for it, ms. */
const CLOSE = 120, PATIENCE = 3000;
/** as far as somebody's steps are heard */
const HEARD = 19;
let sim: Sim | null = null, near = new Float32Array(0);
const forms = new WeakMap<Person, number>(), count = new Int32Array(ENDS.length);

onmessage = async (e: MessageEvent<Begin | Ask>) => {
  const m = e.data;
  if ("walks" in m) {
    try {
      const r = await fetch(m.walks);
      if (!r.ok) throw new Error(`${m.walks}: ${r.status}`);
      near = new Float32Array(m.looks.length);
      const net = new Net(await r.arrayBuffer()), dir = m.walks.replace(/\.bin$/, "/");
      sim = new Sim(net, m.looks, m.most, new Things(net.x.length, async (t) => { const f = await fetch(`${dir}${t}.bin`); return f.ok && !/html/.test(f.headers.get("content-type") ?? "") ? f.arrayBuffer() : null; }));
      postMessage({ ready: true } satisfies Answer);
    } catch (e) { postMessage({ ready: false, why: String(e) } satisfies Answer); }
    return;
  }
  if (!sim) return;
  const { world: w, data, road, treads } = m, there = sim.things.around(w.x, w.z, CLOSE);
  if (m.first) await Promise.race([there, new Promise((r) => setTimeout(r, PATIENCE))]);
  const t = performance.now();
  sim.step(w, m.first);
  const high = data.length / SIZE;
  const aside = Math.cos(Math.min(Math.PI, Math.acos(Math.min(1, w.wide)) + 0.3));
  let n = 0;
  near.fill(999);
  sim.write(data, ENDS.length, (p) => {
    const d = Math.hypot(p.x - w.x, p.y + 0.9 - w.y, p.z - w.z), had = forms.get(p) ?? 9;
    let f = 0;
    while (f < ENDS.length && d > ENDS[f] * (had <= f ? SLACK : 1)) f++;
    const out = Math.abs(w.y - p.y) < 4 && (p.x - w.x) * w.dx + (p.z - w.z) * w.dz < aside * Math.hypot(p.x - w.x, p.z - w.z);
    near[p.look] = Math.min(near[p.look], out ? d + 6 : d);
    if (f === 0 && !m.seated[p.look]) f = 1;
    if (f < 2 && d > 3 && out) f = 2;          // out of the picture: only the shadow counts
    forms.set(p, f);
    return f < ENDS.length && n++ < high ? f : -1;
  }, count);
  const onRoad = sim.onRoad(road, w.x, w.z), treading = sim.treads(treads, w.x, w.y, w.z, HEARD);
  (postMessage as (m: Answer, t: Transferable[]) => void)({ data, count: [...count], near: [...near], road, onRoad, treads, treading, ms: performance.now() - t }, [data.buffer, road.buffer, treads.buffer]);
};
