/**
 * What the ground is made of close to the eye, as maps with all their smaller steps, made on the card when the page opens (nothing of it comes over the line): the chippings of asphalt,
 * by the same program that draws them one by one (wgsl/surfaces/ground.wgsl); a bed of ivy; a mat of dry grass (wgsl/undergrowth.wgsl).
 */
import lib from "../wgsl/lib.wgsl?raw";
import ground from "../wgsl/surfaces/ground.wgsl?raw";
import bed from "../wgsl/undergrowth.wgsl?raw";
import { pipeline } from "./renderer";

const SIZE = 2048, STEPS = 12, LAYERS = 3, BAND = 256;
/** The map is there at once, empty; `done` when the asphalt is painted (the ivy and the dry grass follow while the city comes). The city may come before that, and what is bound to its programs has to exist by then. */
export function grit(d: GPUDevice): { map: GPUTexture; done: Promise<void> } {
  const T = GPUTextureUsage, map = d.createTexture({ label: "grit", size: [SIZE, SIZE, LAYERS], mipLevelCount: STEPS, format: "rgba8unorm", usage: T.TEXTURE_BINDING | T.STORAGE_BINDING }); return { map, done: new Promise((first, fail) => { paint(d, map, first).catch(fail); }) };
}
async function paint(d: GPUDevice, map: GPUTexture, first: () => void): Promise<void> {
  const chance = lib.match(/^fn hash[u123]\(.*$/gm)!.join("\n"), stones = ground.slice(ground.indexOf("struct GroundGrit"), ground.indexOf("// --- baked up to here"));
  const code = `${chance}\n${stones}\n${bed}
@group(0) @binding(0) var from_: texture_2d<f32>; @group(0) @binding(1) var to: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8) fn draw(@builtin(global_invocation_id) g: vec3u) {
  let one = GRIT_CELL * GRIT_CELLS / ${SIZE}.0; var s = vec4f(0.0);
  for (var k = 0u; k < 4u; k++) { let a = ground_stones((vec2f(g.xy) + 0.25 + 0.5 * vec2f(f32(k & 1u), f32(k >> 1u))) * one, one, 0.45); s += vec4f(dot(a.f, vec3f(0.2126, 0.7152, 0.0722)) * 0.5, a.n * 0.5 + 0.5, a.r * 0.5) * 0.25; }
  textureStore(to, g.xy, clamp(s, vec4f(0.0), vec4f(1.0)));
}
@group(0) @binding(2) var<uniform> band: vec4u;
fn at(g: vec3u, k: u32) -> vec2f { return (vec2f(g.xy + band.xy) + 0.25 + 0.5 * vec2f(f32(k & 1u), f32(k >> 1u))) * (BED / ${SIZE}.0); }
@compute @workgroup_size(8, 8) fn ivy(@builtin(global_invocation_id) g: vec3u) { var s = vec4f(0.0); for (var k = 0u; k < 4u; k++) { s += ivy_bed(at(g, k)) * 0.25; } textureStore(to, g.xy + band.xy, s); }
@compute @workgroup_size(8, 8) fn mat_(@builtin(global_invocation_id) g: vec3u) { var s = vec4f(0.0); for (var k = 0u; k < 4u; k++) { s += dry_mat(at(g, k)) * 0.25; } textureStore(to, g.xy + band.xy, s); }
@compute @workgroup_size(8, 8) fn less(@builtin(global_invocation_id) g: vec3u) { var s = vec4f(0.0); for (var k = 0u; k < 4u; k++) { s += textureLoad(from_, g.xy * 2u + vec2u(k & 1u, k >> 1u), 0) * 0.25; } textureStore(to, g.xy, s); }`;
  const C = GPUShaderStage.COMPUTE, layout = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, texture: {} }, { binding: 1, visibility: C, storageTexture: { format: "rgba8unorm" } }, { binding: 2, visibility: C, buffer: { type: "uniform", hasDynamicOffset: true } }] }), pl = d.createPipelineLayout({ bindGroupLayouts: [layout] });
  const [draw, ivy, mat, less] = await Promise.all(["draw", "ivy", "mat_", "less"].map((e) => pipeline(d, `grit ${e}`, code, e, pl)));
  const T = GPUTextureUsage, none = d.createTexture({ size: [1, 1], format: "rgba8unorm", usage: T.TEXTURE_BINDING }), at = (k: number, layer: number) => map.createView({ dimension: "2d", baseMipLevel: k, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 });
  const bands = SIZE / BAND, where = d.createBuffer({ size: bands * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); for (let b = 0; b < bands; b++) d.queue.writeBuffer(where, b * 256, new Uint32Array([0, b * BAND, 0, 0]));
  const group = (from: GPUTextureView, to: GPUTextureView) => d.createBindGroup({ layout, entries: [{ binding: 0, resource: from }, { binding: 1, resource: to }, { binding: 2, resource: { buffer: where, size: 16 } }] });
  for (const [layer, how] of [draw, ivy, mat].entries()) {
    // leaves and stalks in bands, so that no slow card is kept from its first picture for long
    const top = group(none.createView(), at(0, layer)), n = layer ? bands : 1;
    for (let b = 0; b < n; b++) { const e = d.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(how); p.setBindGroup(0, top, [b * 256]); p.dispatchWorkgroups(SIZE / 8, SIZE / n / 8); p.end(); d.queue.submit([e.finish()]); if (layer) await d.queue.onSubmittedWorkDone(); }
    const e = d.createCommandEncoder();
    for (let k = 1; k < STEPS; k++) { const p = e.beginComputePass(), m = Math.ceil((SIZE >> k) / 8); p.setPipeline(less); p.setBindGroup(0, group(at(k - 1, layer), at(k, layer)), [0]); p.dispatchWorkgroups(m, m); p.end(); }
    d.queue.submit([e.finish()]); if (!layer) first();
  }
  where.destroy();
}
