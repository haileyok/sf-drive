/** The city by night from afar: the map of its lamps' light goes to every program (wgsl/light.wgsl `far_lamps`), and each lamp is drawn as a point of light, however small it is (wgsl/glow.wgsl). */
import code from "../wgsl/glow.wgsl?raw";
import lib from "../wgsl/lib.wgsl?raw";
import { fetchPacked } from "./packed";
import type { Renderer } from "./renderer";
import { Streams } from "./streams";

export class Glow {
  private pipe: GPURenderPipeline | null = null; private group!: GPUBindGroup; private n = 0; /** the cars' lights from afar, drawn in the same pass (?nocars: not) */ readonly streams: Streams;
  constructor(private readonly r: Renderer) { this.streams = new Streams(r); }
  /** Fetches both; a city without them stays dark beyond its near lamps. */
  async start(base: string) {
    if (!new URLSearchParams(globalThis.location?.search ?? "").has("nocars")) void this.streams.start(base).catch((e: Error) => console.error("the cars from afar:", e.message));
    const got = await fetchPacked(`${base}/glow.bin`).then((q) => (q.ok ? q.arrayBuffer() : null)).catch(() => null); if (!got || got.byteLength < 12) return; const d = this.r.device, [n, side] = new Uint32Array(got, 0, 2), at = 8 + n * 12; if (at + side * side * 4 !== got.byteLength) return;
    const map = d.createTexture({ label: "lamps from afar", size: [side, side], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }); for (let y = 0; y < side; y += 128) { d.queue.writeTexture({ texture: map, origin: [0, y] }, got, { offset: at + y * side * 4, bytesPerRow: side * 4 }, [side, Math.min(128, side - y)]); await new Promise((g) => setTimeout(g, 20)); }
    this.r.lampsAfar(map); if (!n) return; const points = d.createBuffer({ label: "points of light", size: n * 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); d.queue.writeBuffer(points, 0, got, 8, n * 12);
    const V = GPUShaderStage.VERTEX, own = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: V, buffer: { type: "read-only-storage" } }] }), module = d.createShaderModule({ label: "points of light", code: lib + "\n" + code }), one: GPUBlendComponent = { srcFactor: "one", dstFactor: "one", operation: "add" };
    this.group = d.createBindGroup({ layout: own, entries: [{ binding: 0, resource: { buffer: points } }] }); this.n = n;
    this.pipe = await d.createRenderPipelineAsync({ label: "points of light", layout: d.createPipelineLayout({ bindGroupLayouts: [this.r.l0, own] }), vertex: { module, entryPoint: "point" }, fragment: { module, entryPoint: "shine", targets: [{ format: "rgba16float", blend: { color: one, alpha: one } }] }, primitive: { topology: "triangle-strip" }, depthStencil: { format: "depth32float", depthCompare: "greater", depthWriteEnabled: false } });
  }
  /** Adds the points to the picture whose pixels have their light, where nothing stands before them. */
  draw(enc: GPUCommandEncoder, to: GPUTexture, depth: GPUTexture, marks: { timestampWrites?: GPURenderPassTimestampWrites }) {
    if ((!this.pipe && !this.streams.ready) || this.r.dark < 0.35) return; const c = enc.beginRenderPass({ label: "points", colorAttachments: [{ view: to.createView(), loadOp: "load", storeOp: "store" }], depthStencilAttachment: { view: depth.createView(), depthReadOnly: true }, ...marks });
    if (this.pipe) { c.setPipeline(this.pipe); c.setBindGroup(0, this.r.g0); c.setBindGroup(1, this.group); c.draw(4, this.n); } this.streams.record(c); c.end();
  }
}
