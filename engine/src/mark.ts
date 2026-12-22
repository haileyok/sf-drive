/** Finds what can be seen at all from inside the block (wgsl/mark.wgsl); for engine/tools/cull.ts. */
import markCode from "../wgsl/mark.wgsl?raw";
import { shared } from "./programs";
import { pipeline, type Renderer } from "./renderer";

export async function mark(r: Renderer, floor: Float32Array<ArrayBuffer>, rounds: number): Promise<{ marks: string; sight: string }> {
  const d = r.device, C = GPUShaderStage.COMPUTE, triBits = Math.ceil(r.scene.verts.size && r.scene.tris.size / 16 / 16 / 32) * 32, size = Math.ceil((triBits + r.scene.json.instances) / 32) * 4;
  const l2 = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, buffer: { type: "storage" } }, { binding: 1, visibility: C, buffer: { type: "read-only-storage" } }, { binding: 2, visibility: C, buffer: { type: "storage" } }] }), pipe = await pipeline(d, "mark", shared(r.scene.json.families) + "\n" + markCode, "main", d.createPipelineLayout({ bindGroupLayouts: [r.l0, r.l1, l2] }));
  const looks = 80 * 4096 * 4, sight = d.createBuffer({ size: looks, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }), read2 = d.createBuffer({ size: looks, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const marks = d.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }), f = d.createBuffer({ size: floor.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }), read = d.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); d.queue.writeBuffer(f, 0, floor);
  const g = d.createBindGroup({ layout: l2, entries: [{ binding: 0, resource: { buffer: marks } }, { binding: 1, resource: { buffer: f } }, { binding: 2, resource: { buffer: sight } }] }), fetch_ = async (from: GPUBuffer, to: GPUBuffer, n: number) => { const e = d.createCommandEncoder(); e.copyBufferToBuffer(from, 0, to, 0, n); d.queue.submit([e.finish()]); await to.mapAsync(GPUMapMode.READ); const u = new Uint32Array(to.getMappedRange().slice(0)); to.unmap(); return u; }, count = () => fetch_(marks, read, size);
  const ones = (u: Uint32Array, a: number, b: number) => { let n = 0; for (let i = a; i < b; i++) { let v = u[i]; v -= (v >>> 1) & 0x55555555; v = (v & 0x33333333) + ((v >>> 2) & 0x33333333); n += (((v + (v >>> 4)) & 0xf0f0f0f) * 0x1010101) >>> 24; } return n; };
  for (let k = 0; k < rounds; k++) {
    r.envU.set([r.scene.top, 0xffffffff, 0, 0], 80); r.envU[27] = triBits; r.env[51] = k + 1; d.queue.writeBuffer(r.envBuf, 0, r.env); const e = d.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, r.g0); p.setBindGroup(1, r.g1); p.setBindGroup(2, g); p.dispatchWorkgroups(256, 256); p.end(); d.queue.submit([e.finish()]); await d.queue.onSubmittedWorkDone();
    if (k % 50 === 49) { const u = await count(); console.log(`${((k + 1) * 4.19).toFixed(0)} M places: ${((ones(u, 0, triBits / 32) * 16) / 1e6).toFixed(2)} M triangles, ${ones(u, triBits / 32, u.length)} things`); }
  }
  const text = (b: Uint8Array) => { let s = ""; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode(...b.subarray(i, i + 32768)); return btoa(s); };
  return { marks: text(new Uint8Array((await count()).buffer)), sight: text(Uint8Array.from(await fetch_(sight, read2, looks), (n) => Math.min(255, Math.round(Math.log2(n + 1) * 8)))) };
}
