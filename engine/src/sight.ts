/** Counts what one sees from where (wgsl/sight.wgsl), over a city that is loaded coarsely; for engine/tools/sight.mjs. */
import sightCode from "../wgsl/sight.wgsl?raw";
import { shared } from "./programs";
import { pipeline, type Renderer } from "./renderer";

export async function sight(r: Renderer, places: Float32Array<ArrayBuffer>, block: number[], rounds: number): Promise<string> {
  const d = r.device, C = GPUShaderStage.COMPUTE, w = Math.round((block[2] - block[0]) / 32), h = Math.round((block[3] - block[1]) / 32), size = w * h * 4096 * 4, S = GPUBufferUsage.STORAGE, D = GPUBufferUsage.COPY_DST, l2 = d.createBindGroupLayout({ entries: (["storage", "read-only-storage", "uniform"] as GPUBufferBindingType[]).map((type, binding) => ({ binding, visibility: C, buffer: { type } })) });
  const pipe = await pipeline(d, "sight", shared(r.families) + "\n" + sightCode, "main", d.createPipelineLayout({ bindGroupLayouts: [r.l0, r.l1, l2] })), counts = d.createBuffer({ size, usage: S | GPUBufferUsage.COPY_SRC }), eyes = d.createBuffer({ size: places.byteLength, usage: S | D }), how = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | D }), read = d.createBuffer({ size, usage: D | GPUBufferUsage.MAP_READ });
  d.queue.writeBuffer(eyes, 0, places); d.queue.writeBuffer(how, 0, new Float32Array([block[0], block[1], w, h])); const g = d.createBindGroup({ layout: l2, entries: [counts, eyes, how].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  for (let k = 0; k < rounds; k++) { r.envU.set([r.scene.top, 0xffffffff, 0, 0], 80); r.env[51] = k + 1; d.queue.writeBuffer(r.envBuf, 0, r.env); const e = d.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, r.g0); p.setBindGroup(1, r.g1); p.setBindGroup(2, g); p.dispatchWorkgroups(256, 256); p.end(); d.queue.submit([e.finish()]); await d.queue.onSubmittedWorkDone(); }
  const e = d.createCommandEncoder(); e.copyBufferToBuffer(counts, 0, read, 0, size); d.queue.submit([e.finish()]); await read.mapAsync(GPUMapMode.READ); const b = Uint8Array.from(new Uint32Array(read.getMappedRange()), (n) => Math.min(255, Math.round(Math.log2(n + 1) * 8))); let s = ""; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode(...b.subarray(i, i + 32768)); return btoa(s);
}
