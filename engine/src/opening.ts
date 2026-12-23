/** Finds what the first picture is made of (wgsl/opening.wgsl); for engine/tools/opening.ts, which makes one small file of it. */
import openingCode from "../wgsl/opening.wgsl?raw";
import { shared } from "./programs";
import { pipeline, type Renderer, type View } from "./renderer";
import type { Stream } from "./stream";

export interface Found { at: number[]; /** the size of every picture as the view wants it */ sizes: number[]; units: { unit: number; tris: string; pack: string; q: number[]; level: number }[]; list: [number, number, number][]; things: Record<number, number[]> }
export async function opening(r: Renderer, stream: Stream, v: View, rounds: number, stray = 0.5, light = 0.02, round = 0.01): Promise<Found> {
  const d = r.device, C = GPUShaderStage.COMPUTE, S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, size = Math.ceil(r.scene.tris.size / 16 / 32) * 4, l2 = d.createBindGroupLayout({ entries: [0, 1, 2].map((binding) => ({ binding, visibility: C, buffer: { type: binding < 2 ? "storage" : "uniform" } as GPUBufferBindingLayout })) });
  const pipe = await pipeline(d, "opening", shared(r.scene.json.families) + "\n" + openingCode, "main", d.createPipelineLayout({ bindGroupLayouts: [r.l0, r.l1, l2] })), marks = d.createBuffer({ size, usage: S }), things = d.createBuffer({ size: 32768 * 4, usage: S }), how = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  d.queue.writeBuffer(how, 0, new Float32Array([(v.yaw * Math.PI) / 180, stray, light, round])); const g = d.createBindGroup({ layout: l2, entries: [marks, things, how].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const fetch_ = async (b: GPUBuffer) => { const to = d.createBuffer({ size: b.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), e = d.createCommandEncoder(); e.copyBufferToBuffer(b, 0, to, 0, b.size); d.queue.submit([e.finish()]); await to.mapAsync(GPUMapMode.READ); return new Uint32Array(to.getMappedRange()); };
  for (let k = 0; k < rounds; k++) {
    if (k % Math.ceil(rounds / 3) === 0) r.look({ ...v, hour: [v.hour, 12, 9.5][Math.floor(k / Math.ceil(rounds / 3))] }); r.envU.set([r.scene.top, 0xffffffff, 0, 0], 80); r.env[51] = k + 1; d.queue.writeBuffer(r.envBuf, 0, r.env);
    const e = d.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, r.g0); p.setBindGroup(1, r.g1); p.setBindGroup(2, g); p.dispatchWorkgroups(256, 256); p.end(); d.queue.submit([e.finish()]); await d.queue.onSubmittedWorkDone();
  }
  const bits = await fetch_(marks), met = await fetch_(things), list = stream.list.filter((_, i) => met[i]), units: Found["units"] = [];
  for (const u of new Set(list.map((l) => l[2]))) { const [at, n] = stream.triangles(u), b = new Uint8Array(Math.ceil(n / 8)); let any = false; for (let i = 0; i < n; i++) if ((bits[(at + i) >> 5] >>> ((at + i) & 31)) & 1) { b[i >> 3] |= 1 << (i & 7); any = true; } if (any) units.push({ unit: u, ...stream.about(u), tris: btoa(Array.from(b, (x) => String.fromCharCode(x)).join("")) }); }
  return { at: [v.x, v.y, v.z, v.yaw], sizes: r.scene.pictures!.sizes(), units, list, things: Object.fromEntries([...new Set(list.map((l) => l[1]))].filter((k) => k >= 0).map((k) => [k, stream.thing(k)])) };
}
