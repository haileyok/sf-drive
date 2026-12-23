/** The cars of the city by night from afar: their lights move along the busier streets beyond the cars of part traffic (wgsl/streams.wgsl), on the card alone; drawn in Glow's pass. */
import code from "../wgsl/streams.wgsl?raw";
import lib from "../wgsl/lib.wgsl?raw";
import { fetchPacked } from "./packed";
import type { Renderer } from "./renderer";
import { readStreams } from "./streamfile";

export class Streams {
  private pipe: GPURenderPipeline | null = null; private group!: GPUBindGroup; private n = 0;
  constructor(private readonly r: Renderer) {}
  get ready() { return this.pipe !== null; }
  /** Fetches the lanes (moves_traffic.streams.bin, beside part traffic); a city without them has no cars from afar. `most`: cars seen at a time at most. */
  async start(base: string, most = 6000) {
    const got = await fetchPacked(`${base}/moves_traffic.streams.bin`).then((q) => (q.ok ? q.arrayBuffer() : null)).catch(() => null); if (!got) return; const s = readStreams(got, most); if (!s || !s.nCars) return; const d = this.r.device;
    const buffer = (label: string, data: ArrayBuffer | Float32Array | Uint32Array) => { const b = d.createBuffer({ label, size: Math.max(16, data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); d.queue.writeBuffer(b, 0, data as ArrayBuffer); return b; };
    const V = GPUShaderStage.VERTEX, ro = { type: "read-only-storage" } as const, own = d.createBindGroupLayout({ entries: [0, 1, 2].map((binding) => ({ binding, visibility: V, buffer: ro })) }), one: GPUBlendComponent = { srcFactor: "one", dstFactor: "one", operation: "add" };
    this.group = d.createBindGroup({ layout: own, entries: [buffer("streams: points", s.points), buffer("streams: lanes", s.lanes), buffer("streams: cars", s.cars)].map((b, binding) => ({ binding, resource: { buffer: b } })) }); this.n = s.nCars;
    const module = d.createShaderModule({ label: "cars from afar", code: lib + "\n" + code });
    this.pipe = await d.createRenderPipelineAsync({ label: "cars from afar", layout: d.createPipelineLayout({ bindGroupLayouts: [this.r.l0, own] }), vertex: { module, entryPoint: "car" }, fragment: { module, entryPoint: "lamp", targets: [{ format: "rgba16float", blend: { color: one, alpha: one } }] }, primitive: { topology: "triangle-strip" }, depthStencil: { format: "depth32float", depthCompare: "greater", depthWriteEnabled: false } });
    console.info(`cars from afar: ${s.nLanes} lanes, ${s.nCars} cars, some ${Math.round(s.seen)} seen at a time`);
  }
  /** Adds their lamps to a pass of the picture with its depth to read (Glow.draw's); group 0 is the renderer's. */
  record(c: GPURenderPassEncoder) { if (!this.pipe) return; c.setPipeline(this.pipe); c.setBindGroup(0, this.r.g0); c.setBindGroup(1, this.group); c.draw(4, this.n * 2); }
}
