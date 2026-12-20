/** The city itself for the plays: its streets, signals, heights and traffic, without a picture. */
import { X0, Z1 } from "../../src/core/extent";
import { Heights, type HeightMeta } from "../../src/core/heights";
import { Network } from "../../src/world/traffic/network";
import { Sim, type Body } from "../../src/world/traffic/sim";
import { Signals } from "../../src/world/signals";
import type { Props } from "../../src/world/props";

const json = async (f: string) => (await fetch(`data/${f}`)).json();
/** the bodies as the game has them, by group */
const BODIES: (Body & { group: string })[] = [...Array.from({ length: 7 }, (_, i) => ({ group: "car", length: 4.3 + 0.12 * i, base: 2.7, share: 1 })), ...Array.from({ length: 4 }, () => ({ group: "van", length: 5.2, base: 3.2, share: 0.4 })), { group: "van", length: 7.3, base: 4.2, share: 0.3 }, { group: "bus", length: 12.5, base: 6.3, share: 0.2 }];
type Graph = ConstructorParameters<typeof Network>[0]; type Approach = ConstructorParameters<typeof Network>[1][number];

let once: Promise<{ graph: Graph; approaches: Approach[]; laid: Record<string, number[] | null>; heights: Heights }> | null = null;
async function load() {
  const [graph, plan, laid, meta, high, px] = await Promise.all([json("roadgraph.json"), json("signals.json"), json("turns.json"), json("height.json") as Promise<HeightMeta>, fetch("data/height.bin").then((r) => r.arrayBuffer()), fetch("data/surface.png").then((r) => r.blob()).then((b) => createImageBitmap(b, { colorSpaceConversion: "none" }))]);
  const c = new OffscreenCanvas(px.width, px.height).getContext("2d", { willReadFrequently: true })!; c.drawImage(px, 0, 0);
  const rgba = c.getImageData(0, 0, px.width, px.height).data, ground = new Uint8Array(px.width * px.height);
  for (let i = 0; i < ground.length; i++) ground[i] = rgba[i * 4];
  return { graph: graph as Graph, approaches: (plan.intersections as { approaches: Approach[] }[]).flatMap((i) => i.approaches), laid, heights: new Heights(meta, new Uint16Array(high), ground, px.width, px.height) };
}

/** traffic around a place, already on its way */
export async function city(x: number, z: number, want: number) {
  const { graph, approaches, laid, heights } = await (once ??= load()), signals = new Signals({ addFixed() {}, touch() {} } as unknown as Props);
  await signals.init();
  const sim = new Sim(new Network(graph, approaches, laid), signals, BODIES), sees = () => false;
  sim.populate(x, z, want, sees, true);
  for (let i = 0; i < 150; i++) sim.step(1 / 15);
  let n = 0;
  return { heights, signals, traffic: { sim, bodies: BODIES }, inside: x > X0 && z < Z1, step(dt: number, at: { x: number; z: number }) { signals.update(dt); if (n++ % 5 === 0) sim.populate(at.x, at.z, want, sees); sim.step(dt); } };
}
