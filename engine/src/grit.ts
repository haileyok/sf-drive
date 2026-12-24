/** The chippings of asphalt as a map with all its smaller steps, made on the card when the page opens (nothing of it comes over the line): by the same program that draws them one by one close up (wgsl/surfaces/ground.wgsl). */
import lib from "../wgsl/lib.wgsl?raw";
import ground from "../wgsl/surfaces/ground.wgsl?raw";
import { pipeline } from "./renderer";

const SIZE = 2048, STEPS = 12;
/** The map is there at once, empty; `done` when it is painted. The city may come before that, and what is bound to its programs has to exist by then. */
export function grit(d: GPUDevice): { map: GPUTexture; done: Promise<void> } {
  const T = GPUTextureUsage, map = d.createTexture({ label: "grit", size: [SIZE, SIZE], mipLevelCount: STEPS, format: "rgba8unorm", usage: T.TEXTURE_BINDING | T.STORAGE_BINDING }); return { map, done: paint(d, map) };
}
async function paint(d: GPUDevice, map: GPUTexture): Promise<void> {
  const chance = lib.match(/^fn hash[u123]\(.*$/gm)!.join("\n"), stones = ground.slice(ground.indexOf("struct GroundGrit"), ground.indexOf("// --- baked up to here"));
  const code = `${chance}\n${stones}
@group(0) @binding(0) var from_: texture_2d<f32>; @group(0) @binding(1) var to: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8) fn draw(@builtin(global_invocation_id) g: vec3u) {
  let one = GRIT_CELL * GRIT_CELLS / ${SIZE}.0; var s = vec4f(0.0);
  for (var k = 0u; k < 4u; k++) { let a = ground_stones((vec2f(g.xy) + 0.25 + 0.5 * vec2f(f32(k & 1u), f32(k >> 1u))) * one, one, 0.45); s += vec4f(dot(a.f, vec3f(0.2126, 0.7152, 0.0722)) * 0.5, a.n * 0.5 + 0.5, a.r * 0.5) * 0.25; }
  textureStore(to, g.xy, clamp(s, vec4f(0.0), vec4f(1.0)));
}
@compute @workgroup_size(8, 8) fn less(@builtin(global_invocation_id) g: vec3u) { var s = vec4f(0.0); for (var k = 0u; k < 4u; k++) { s += textureLoad(from_, g.xy * 2u + vec2u(k & 1u, k >> 1u), 0) * 0.25; } textureStore(to, g.xy, s); }`;
  const C = GPUShaderStage.COMPUTE, layout = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, texture: {} }, { binding: 1, visibility: C, storageTexture: { format: "rgba8unorm" } }] }), pl = d.createPipelineLayout({ bindGroupLayouts: [layout] }), [draw, less] = await Promise.all(["draw", "less"].map((e) => pipeline(d, `grit ${e}`, code, e, pl)));
  const T = GPUTextureUsage, none = d.createTexture({ size: [1, 1], format: "rgba8unorm", usage: T.TEXTURE_BINDING }), at = (k: number) => map.createView({ baseMipLevel: k, mipLevelCount: 1 }), e = d.createCommandEncoder();
  for (let k = 0; k < STEPS; k++) { const p = e.beginComputePass(), n = Math.ceil((SIZE >> k) / 8); p.setPipeline(k ? less : draw); p.setBindGroup(0, d.createBindGroup({ layout, entries: [{ binding: 0, resource: k ? at(k - 1) : none.createView() }, { binding: 1, resource: at(k) }] })); p.dispatchWorkgroups(n, n); p.end(); }
  d.queue.submit([e.finish()]);
}
