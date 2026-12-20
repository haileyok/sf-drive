/** The city itself for the plays: its streets, signals, heights and traffic, without a picture. */
import { X0, Z1 } from "../../src/core/extent";
import { Heights, type HeightMeta } from "../../src/core/heights";
import { Network } from "../../src/world/traffic/network";
import { Sim, type Body } from "../../src/world/traffic/sim";
import { Signals } from "../../src/world/signals";
import type { Props } from "../../src/world/props";
import { Net } from "../../src/world/people/net";
import { Sim as People, STEP, TREAD, type Look } from "../../src/world/people/sim";

const json = async (f: string) => (await fetch(`data/${f}`)).json();
/** the bodies as the game has them, by group */
const BODIES: (Body & { group: string })[] = [...Array.from({ length: 7 }, (_, i) => ({ group: "car", length: 4.3 + 0.12 * i, base: 2.7, share: 1 })), ...Array.from({ length: 4 }, () => ({ group: "van", length: 5.2, base: 3.2, share: 0.4 })), { group: "van", length: 7.3, base: 4.2, share: 0.3 }, { group: "bus", length: 12.5, base: 6.3, share: 0.2 }];
type Graph = ConstructorParameters<typeof Network>[0]; type Approach = ConstructorParameters<typeof Network>[1][number];

let once: Promise<{ graph: Graph; approaches: Approach[]; laid: Record<string, number[] | null>; heights: Heights; halts: Record<string, number[]> }> | null = null;
async function load() {
  const [graph, plan, laid, halts, meta, high, px] = await Promise.all([json("roadgraph.json"), json("signals.json"), json("turns.json"), json("halts.json"), json("height.json") as Promise<HeightMeta>, fetch("data/height.bin").then((r) => r.arrayBuffer()), fetch("data/surface.png").then((r) => r.blob()).then((b) => createImageBitmap(b, { colorSpaceConversion: "none" }))]);
  const c = new OffscreenCanvas(px.width, px.height).getContext("2d", { willReadFrequently: true })!; c.drawImage(px, 0, 0);
  const rgba = c.getImageData(0, 0, px.width, px.height).data, ground = new Uint8Array(px.width * px.height);
  for (let i = 0; i < ground.length; i++) ground[i] = rgba[i * 4];
  return { graph: graph as Graph, approaches: (plan.intersections as { approaches: Approach[] }[]).flatMap((i) => i.approaches), laid, halts, heights: new Heights(meta, new Uint16Array(high), ground, px.width, px.height) };
}

/** two bodies' walks as in people.json; the shoes are what this is about */
const LOOKS: Look[] = [1.376, 1.35, 1.376, 1.35].map((stride, i) => ({ share: 1, tall: i & 1 ? [1.68, 1.88] : [1.56, 1.74], kind: [["street"], ["office"], ["office"], ["street"]][i], stride, walk: { first: 0, moments: 32, seconds: 1.1 }, stands: [{ first: 64, moments: 96, seconds: 12 }], pace: 1.35, choices: [3, 3, 3, 3, 3, 3] }));

let net: Promise<Net> | null = null;
const walks = () => (net ??= fetch("data/walks.bin").then((r) => r.arrayBuffer()).then((b) => new Net(b)));
/** where most people are within some metres of a place at an hour: on the pavement there */
export async function busiest(x: number, z: number, hour: number): Promise<{ x: number; z: number }> {
  const s = new People(await walks(), LOOKS, 260), far = { hour, lights: 0, x, y: 0, z, dx: 0, dz: 1, wide: 0.6, cars: { n: 0, data: new Float32Array(0) }, other: null };
  for (let i = 0; i < 20; i++) s.step(far, i === 0);
  let best = { x, z }, most = -1;
  for (const p of s.people) if (Math.hypot(p.x - x, p.z - z) < 90) { let n = 0; for (const q of s.people) if (Math.hypot(p.x - q.x, p.z - q.z) < 14) n++; if (n > most) { most = n; best = { x: p.x, z: p.z }; } }
  return best;
}

/** the people on foot, as crowd.ts tells the ear of them, but without a worker */
export async function crowd(signals: Signals, traffic: Sim) {
  const people = new People(await walks(), LOOKS, 260), c = { treads: new Float32Array(3 * TREAD), treading: 0, trod: 0, since: 0, shoes: ["sneaker", "dress", undefined, "runner"] };
  let first = true, all = 0;
  return { crowd: c, people, steps: () => all, step(dt: number, hour: number, p: { x: number; y: number; z: number }, yaw: number, me: { x: number; z: number; vx: number; vz: number } | null) {
    if (!first && (c.since += dt) < STEP) return;
    c.since = first ? 0 : c.since - STEP;
    const cars = traffic.cars, data = new Float32Array(cars.length * 5);
    cars.forEach((q, i) => data.set([q.x, q.z, q.hx * q.v, q.hz * q.v, q.length / 2], i * 5));
    people.step({ hour, lights: signals.time, x: p.x, y: p.y, z: p.z, dx: Math.sin(yaw), dz: Math.cos(yaw), wide: 0.6, cars: { n: cars.length, data }, other: me }, first);
    c.treading = people.treads(c.treads, p.x, p.y, p.z, 19); c.trod++; all += c.treading; first = false;
  } };
}

/** traffic around a place, already on its way */
export async function city(x: number, z: number, want: number) {
  const { graph, approaches, laid, heights, halts } = await (once ??= load()), signals = new Signals({ addFixed() {}, touch() {} } as unknown as Props);
  await signals.init();
  const sim = new Sim(new Network(graph, approaches, laid), signals, BODIES), sees = () => false;
  sim.lines(halts);
  sim.populate(x, z, want, sees, true);
  for (let i = 0; i < 150; i++) sim.step(1 / 15);
  let n = 0;
  return { heights, signals, halts, traffic: { sim, bodies: BODIES }, inside: x > X0 && z < Z1, step(dt: number, at: { x: number; z: number }) { signals.update(dt); if (n++ % 5 === 0) sim.populate(at.x, at.z, want, sees); sim.step(dt); } };
}
