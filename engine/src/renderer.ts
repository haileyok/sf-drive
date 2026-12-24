/** The card's side of the picture: sky map, reference paths, and the way from light to the finished picture. */
import { grit } from "./grit";
import skyCode from "../wgsl/sky.wgsl?raw";
import pathCode from "../wgsl/path.wgsl?raw";
import postCode from "../wgsl/post.wgsl?raw";
import { AtmosphereModel, RB } from "../../src/core/atmosphere";
import tablesUrl from "../../src/core/atmosphere.bin?url";
import { shared } from "./programs";
import { AIR, placeLights, type Scene } from "./scene";
import { burning, nearby, type Burning, type Lamps } from "./burning";
import type { Job } from "./tree.worker";
import { moonAt, sunAt } from "./sun";

export interface View {
  x: number; y: number; z: number; /** compass, degrees, clockwise from north */ yaw: number; /** up is positive */ pitch: number; /** height of the picture, degrees */ fov: number;
  hour: number; /** cover 0..1 */ cloud: number; /** kind of weather: 0 fair-weather cumulus, 1 stratocumulus deck, 2 high cirrus and altocumulus, 3 overcast (between them they blend); left out, only cirrus and a veil (up to cloud 0.6) */ kind?: number; wet: number; /** metres to what is sharp, and the opening's radius in metres */ focus: number; lens: number; /** stops darker than the meter says, or the exposure itself */ ev: number; auto: boolean; bounces: number; /** mist from the sea, 0 clear .. 1 */ mist: number;
}
export const usual: View = { x: -33, y: 0, z: 58, yaw: 135, pitch: 0, fov: 47, hour: 17, cloud: 0.15, kind: 2, wet: 0, focus: 14, lens: 0, ev: 0, auto: true, bounces: 6, mist: 0.35 };

/** The sky map: 4096 across (0.088 degrees a texel), 1536 rows over the horizon and 256 under it (lib.wgsl's sky_uv). Three of them, the layers of
 * one texture: the two drawn last, which the readers mix where they look (lib.wgsl's sky_map), and the next, drawn in tiles while the clouds drift. */
const SKY: [number, number] = [4096, 1792];
/** Tiles of 128 over the rows that can hold cloud or the marine layer: all but the lowest row of tiles, which lies wholly under the horizon and
 * only changes with the hour (drawn with the whole map, into all three layers). */
const SKY_TILE = 128, SKY_TX = SKY[0] / SKY_TILE, SKY_TILES = SKY_TX * (SKY[1] / SKY_TILE - 1);
/** tiles a frame: 4 of 128, so a round (416 tiles) in 104 frames. The readers move each of the two maps with the clouds' drift to the moment shown,
 * so a longer round does not smear the clouds as a plain cross-fade of maps further apart would. */
export const SKY_TILES_A_FRAME = 4;
/** km up at which the readers move the clouds, by kind (0 heaps, 1 deck, 2 altocumulus and cirrus, 3 overcast; high cloud alone 4.5): the height
 * over the speed of the drift relative to the heaps' (the altocumulus drifts 1.4 times as fast at 4 km, the cirrus twice at 9 km) */
const SKY_DRIFT_KM = [1.85, 1.25, 3.5, 1.0];
const NOISE = [128, 64], WEATHER = 1024;

export async function openCard(): Promise<{ device: GPUDevice; adapter: GPUAdapter }> {
  if (!navigator.gpu) throw new Error("This browser has no WebGPU. The engine needs Chrome.");
  let adapter: GPUAdapter | null = null;
  for (let k = 0; k < 6 && !adapter; k++) { adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }).catch(() => null); if (!adapter) await new Promise((r) => setTimeout(r, 500)); }
  if (!adapter) throw new Error("Chrome gives this page no graphics card (WebGPU adapter).");
  if (!adapter.features.has("texture-compression-bc")) throw new Error("This card can't read packed pictures (BC).");
  const L = adapter.limits, want: Record<string, number> = {};
  for (const k of ["maxBufferSize", "maxStorageBufferBindingSize", "maxTextureArrayLayers", "maxSampledTexturesPerShaderStage", "maxStorageBuffersPerShaderStage", "maxComputeWorkgroupStorageSize"] as const) want[k] = L[k];
  want.maxStorageBuffersPerShaderStage = Math.min(10, L.maxStorageBuffersPerShaderStage);      // what Apple's cards allow: with more here nobody would notice that a program can't run there
  const features = (["texture-compression-bc", "timestamp-query", "shader-f16", "subgroups", "float32-filterable"] as GPUFeatureName[]).filter((f) => adapter!.features.has(f));
  return { adapter, device: await adapter.requestDevice({ requiredFeatures: features, requiredLimits: want }) };
}

export async function pipeline(device: GPUDevice, label: string, code: string, entry: string, layout: GPUPipelineLayout | "auto" = "auto") {
  const module = device.createShaderModule({ label, code }), info = await module.getCompilationInfo(), bad = info.messages.filter((m) => m.type === "error");
  if (bad.length) { const lines = code.split("\n"); throw new Error(`${label}:\n${bad.slice(0, 6).map((m) => `${m.lineNum}:${m.linePos} ${m.message}\n    ${lines[m.lineNum - 1]?.trim().slice(0, 220)}`).join("\n")}`); }
  return device.createComputePipelineAsync({ label, layout, compute: { module, entryPoint: entry } });
}

const q = new URLSearchParams(location.search);
export class Renderer {
  passes = 0; width = 0; height = 0;
  /** how many lines of the picture one job takes */ lines = 0;
  env = new Float32Array(140); envU = new Uint32Array(this.env.buffer);
  envBuf!: GPUBuffer; private skyMaps?: GPUTexture; private skyPipe!: GPUComputePipeline; private skyBuf!: GPUBuffer; private skyNoise!: GPUComputePipeline; private skyWeather!: GPUComputePipeline;
  private skyDraw: GPUBindGroup[] = []; private skyWeatherGroup!: GPUBindGroup; private skyNoiseGroup!: GPUBindGroup; private skyU = new Float32Array(28); private skyCur = 0; private skyTile = 0; private skyTimes = [0, 0, 0]; private skyClock = 0; private skyDt = 1 / 60; private skyWeatherKey = ""; private tables!: GPUBuffer; private path!: GPUComputePipeline;
  g0!: GPUBindGroup; /** the same with `words` for writing (wgsl/means.wgsl) */ g0b!: GPUBindGroup; l0b!: GPUBindGroupLayout; g1!: GPUBindGroup; l0!: GPUBindGroupLayout; l1!: GPUBindGroupLayout; /** which part of the live picture is shown, 0 = all */ part = 0; private g2!: GPUBindGroup;
  /** node at which rays begin, number of the first moving instance, how many lamps move, number of the first of them */ begin: [number, number, number, number] = [0, 0xffffffff, 0, 0];
  sum!: GPUBuffer; private aux!: GPUBuffer; private meter!: GPUBuffer; private post: Record<string, GPUComputePipeline> = {}; private postLayout!: GPUBindGroupLayout;
  private hdr!: GPUTexture; private blur: GPUTexture[] = []; private rise: GPUTexture[] = []; done!: GPUTexture; private smp!: GPUSampler; blank!: GPUTexture; blank2!: GPUTexture; private spare!: GPUTexture;
  private model!: AtmosphereModel; private last = ""; private view: View = { ...usual }; private lamps = { n: 0, trees: [0, 0, 0, 0] as [number, number, number, number], open: new Float32Array(0) as Float32Array<ArrayBuffer> }; private lampHour = NaN; sun: [number, number, number] = [0, 1, 0]; night = 0;
  private postN = 0; private postBufs: GPUBuffer[] = [];
  scene!: Scene;
  constructor(readonly device: GPUDevice, readonly families: string[]) {
    this.made = new Promise((g) => { this.isMade = g; });
    const d = device, C = GPUShaderStage.COMPUTE, buf = (binding: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry => ({ binding, visibility: C, buffer: { type } });
    const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, l0 = d.createBindGroupLayout({ entries: [buf(0, "uniform"), ...[1, 2, 3, 4, 5].map((b) => buf(b, "read-only-storage"))].map((e) => ({ ...e, visibility: C | V | F })) });
    const l1 = d.createBindGroupLayout({ entries: ([{ binding: 0, visibility: C, sampler: {} }, ...Array.from({ length: 14 }, (_, i): GPUBindGroupLayoutEntry => ({ binding: i + 1, visibility: C, texture: { viewDimension: "2d-array" } })), { binding: 15, visibility: C, texture: { viewDimension: "2d-array" } }, { binding: 16, visibility: C, sampler: {} }, { binding: 17, visibility: C, texture: {} }, { binding: 18, visibility: C, texture: {} }, { binding: 19, visibility: C, texture: { viewDimension: "2d-array" } }] as GPUBindGroupLayoutEntry[]).map((e) => ({ ...e, visibility: C | F })) });
    const l2 = d.createBindGroupLayout({ entries: [buf(0, "storage"), buf(1, "storage")] }); this.l0 = l0; this.l1 = l1; this.l2 = l2; this.l0b = d.createBindGroupLayout({ entries: [buf(0, "uniform"), ...[1, 2, 3, 4].map((b) => buf(b, "read-only-storage")), buf(5, "storage")] });
  }

  /** the buffers and maps that `place` binds are there; the programs may still be on their way */ made!: Promise<void>; private isMade!: () => void;
  async start(say: (s: string) => void) {
    const stones = grit(this.device); this.stones = stones.map;
    const d = this.device; say("sky");
    this.model = new AtmosphereModel(1, new Float32Array(await (await fetch(tablesUrl)).arrayBuffer()));
    const t = new Float32Array((256 * 64 + 32 * 32) * 4); t.set(this.model.transmittance); t.set(this.model.multi, 256 * 64 * 4);
    this.tables = d.createBuffer({ size: t.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); d.queue.writeBuffer(this.tables, 0, t);
    this.skyBuf = d.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const maps = d.createTexture({ label: "sky", size: [SKY[0], SKY[1], 3], format: "rgba16float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST }); this.skyMaps = maps;
    const cube = (n: number) => d.createTexture({ label: "cloud noise", size: [n, n, n], dimension: "3d", format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    const shape = cube(NOISE[0]), detail = cube(NOISE[1]), weather = d.createTexture({ label: "weather", size: [WEATHER, WEATHER], format: "rgba16float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    const rep = d.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "repeat", addressModeV: "repeat", addressModeW: "repeat" });
    this.envBuf = d.createBuffer({ size: this.env.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.smp = d.createSampler({ magFilter: "linear", minFilter: "linear" }); this.isMade();
    const C = GPUShaderStage.COMPUTE, buf = (binding: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry => ({ binding, visibility: C, buffer: { type } });
    say("programs");
    [this.skyPipe, this.skyNoise, this.skyWeather] = await Promise.all([pipeline(d, "sky", skyCode, "main"), pipeline(d, "sky noise", skyCode, "noise"), pipeline(d, "weather", skyCode, "weather")]);
    const U = { binding: 0, resource: { buffer: this.skyBuf } };
    this.skyDraw = [0, 1, 2].map((k) => d.createBindGroup({ layout: this.skyPipe.getBindGroupLayout(0), entries: [U, { binding: 1, resource: { buffer: this.tables } }, { binding: 2, resource: maps.createView({ dimension: "2d", baseArrayLayer: k, arrayLayerCount: 1 }) }, { binding: 3, resource: shape.createView() }, { binding: 4, resource: detail.createView() }, { binding: 5, resource: rep }, { binding: 6, resource: weather.createView() }] }));
    this.skyNoiseGroup = d.createBindGroup({ layout: this.skyNoise.getBindGroupLayout(0), entries: [{ binding: 7, resource: shape.createView() }, { binding: 8, resource: detail.createView() }] });
    this.skyWeatherGroup = d.createBindGroup({ layout: this.skyWeather.getBindGroupLayout(0), entries: [U, { binding: 9, resource: weather.createView() }] });
    { const enc = d.createCommandEncoder(), p = enc.beginComputePass(); p.setPipeline(this.skyNoise); p.setBindGroup(0, this.skyNoiseGroup); p.dispatchWorkgroups(NOISE[0] / 4, NOISE[0] / 4, NOISE[0] / 4); p.end(); d.queue.submit([enc.finish()]); }
    this.postLayout = d.createBindGroupLayout({ entries: [buf(0, "uniform"), buf(1, "read-only-storage"), buf(2, "storage"), { binding: 3, visibility: C, texture: {} }, { binding: 4, visibility: C, texture: {} }, { binding: 5, visibility: C, storageTexture: { format: "rgba16float" } }, { binding: 6, visibility: C, sampler: {} }, { binding: 7, visibility: C, storageTexture: { format: "rgba8unorm" } }, { binding: 8, visibility: C, texture: { sampleType: "unfilterable-float" } }] });
    const pl = d.createPipelineLayout({ bindGroupLayouts: [this.postLayout] });
    await Promise.all(["measure", "expose", "down", "up", "finish"].map(async (e) => { this.post[e] = await pipeline(d, e, postCode, e, pl); }));
    const tiny = (format: GPUTextureFormat) => d.createTexture({ size: [1, 1], format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
    this.blank = tiny("rgba16float"); this.blank2 = tiny("rgba16float"); this.spare = tiny("rgba8unorm");
    await stones.done;
    this.meter = d.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  }
  private l2!: GPUBindGroupLayout;
  /** asphalt's chippings (grit.ts) */ private stones!: GPUTexture;
  /** The city has come: what the programs read is bound to them. */
  place(s: Scene) {
    this.scene = s; this.begin[0] = s.top;
    if (s.stream) { for (const [l, at] of s.lampTiles ?? []) this.moreLamps(l, at); s.stream.lamps = (l, at) => this.moreLamps(l, at); }
    const d = this.device, res = (b: GPUBuffer) => ({ buffer: b });
    this.g0 = d.createBindGroup({ layout: this.l0, entries: [this.envBuf, s.verts, s.tris, s.nodes, s.btris, s.words].map((b, binding) => ({ binding, resource: res(b) })) });
    this.g0b = d.createBindGroup({ layout: this.l0b, entries: [this.envBuf, s.verts, s.tris, s.nodes, s.btris, s.words].map((b, binding) => ({ binding, resource: res(b) })) });
    const fine = d.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", addressModeU: "repeat", addressModeV: "repeat", maxAnisotropy: 8 }), round = d.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "repeat" });
    const lists = [...s.textures]; while (lists.length < 7) lists.push(d.createTexture({ size: [4, 4, 1], format: "bc7-rgba-unorm", viewFormats: ["bc7-rgba-unorm-srgb"], usage: GPUTextureUsage.TEXTURE_BINDING }));
    const chance = d.createTexture({ label: "chance", size: [256, 256], format: "rg8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }), dice = new Uint8Array(65536), two = new Uint8Array(131072); { let x = 0x9e3779b9; for (let i = 0; i < 65536; i++) { x ^= x << 13; x ^= x >>> 17; x ^= x << 5; dice[i] = x >>> 24; } for (let y = 0; y < 256; y++) for (let k = 0; k < 256; k++) { two[(y * 256 + k) * 2] = dice[y * 256 + k]; two[(y * 256 + k) * 2 + 1] = dice[((y + 17) & 255) * 256 + ((k + 37) & 255)]; } }
    d.queue.writeTexture({ texture: chance }, two, { bytesPerRow: 512 }, [256, 256]);
    const bound = (afar: GPUTexture) => d.createBindGroup({ layout: this.l1, entries: [{ binding: 0, resource: fine }, ...lists.map((t, i) => ({ binding: i + 1, resource: t.createView({ dimension: "2d-array", format: "bc7-rgba-unorm-srgb" }) })), ...lists.map((t, i) => ({ binding: i + 8, resource: t.createView({ dimension: "2d-array", format: "bc7-rgba-unorm" }) })), { binding: 15, resource: this.skyMaps!.createView({ dimension: "2d-array" }) }, { binding: 16, resource: round }, { binding: 17, resource: chance.createView() }, { binding: 18, resource: afar.createView() }, { binding: 19, resource: this.stones.createView({ dimension: "2d-array" }) }] }); this.g1 = bound(this.afar ?? d.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING })); this.lampsAfar = (map) => { this.afar = map; this.envU[95] = 1; this.g1 = bound(map); this.last = ""; };
  }
  /** The slow renderer that shows how good it can look; compiled when somebody asks for it. */
  async reference() { this.path ??= await pipeline(this.device, "paths", shared(this.families) + "\n" + pathCode, "main", this.device.createPipelineLayout({ bindGroupLayouts: [this.l0, this.l1, this.l2] })); }

  resize(w: number, h: number) {
    if (w === this.width && h === this.height) return; const d = this.device; this.width = w; this.height = h; this.lines = h; this.sum?.destroy(); this.aux?.destroy(); this.hdr?.destroy(); this.done?.destroy(); for (const t of [...this.blur, ...this.rise]) t.destroy();
    this.sum = d.createBuffer({ label: "sum", size: w * h * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }); this.aux = d.createBuffer({ label: "aux", size: w * h * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.g2 = d.createBindGroup({ layout: this.l2, entries: [{ binding: 0, resource: { buffer: this.sum } }, { binding: 1, resource: { buffer: this.aux } }] });
    const tex = (a: number, b: number, format: GPUTextureFormat = "rgba16float") => d.createTexture({ size: [Math.max(1, a), Math.max(1, b)], format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
    this.hdr = tex(w, h); this.done = tex(w, h, "rgba8unorm"); this.blur = []; this.rise = [];
    for (let k = 1; k <= 7; k++) { this.blur.push(tex(w >> k, h >> k)); if (k < 7) this.rise.push(tex(w >> k, h >> k)); }
    this.last = "";
  }

  /** Sets what is looked at; the picture starts anew if anything changed. */
  /** the hour the picture shows */ hourNow = 12;
  look(v: View) {
    this.hourNow = v.hour;
    // no daylight in the air of a tunnel; it goes and comes softly at the mouths
    const aim = this.tunnel?.(v.x, v.y, v.z) ? 0.03 : 1, far = Math.hypot(v.x - this.view.x, v.z - this.view.z) > 8, was = this.open; this.open = far || q.has("still") || Math.abs(aim - was) < 0.01 ? aim : was + (aim - was) * 0.08;
    this.view = { ...this.view, ev: v.ev, auto: v.auto }; const key = JSON.stringify({ ...v, ev: 0, auto: 0 }); if (key === this.last && this.open === was && !this.found && !this.late) return; const before = this.view, first = !this.last; this.last = key; this.view = { ...v }; this.passes = 0;
    if (first || before.hour !== v.hour || before.cloud !== v.cloud || before.mist !== v.mist || (before.kind ?? -1) !== (v.kind ?? -1)) this.drawSky(v);
    // the lamps of this hour round here; looked up again after some steps
    this.late = false; if (this.found) { this.lamps = placeLights(this.device, this.scene, this.found); this.found = null; this.lampHour = ++this.lampTimes; }
    if (this.lampAt[2] !== v.hour || Math.hypot(v.x - this.lampAt[0], v.z - this.lampAt[1]) > 40) {
      const at: [number, number, number] = [v.x, v.z, v.hour];
      if (!this.aside || !this.lampTimes) { this.lamps = placeLights(this.device, this.scene, burning(nearby([{ lamps: this.scene.lamps }, ...this.tileLamps], [v.x, v.z]), v.hour, this.night, [v.x, v.z])); this.lampAt = at; this.lampHour = ++this.lampTimes; }
      else if (this.seeking) this.late = true; else { this.seeking = true; this.lampAt = at; this.aside.postMessage({ hour: v.hour, night: this.night, eye: [v.x, v.z] } satisfies Job); }
    }
    const e = this.env, u = this.envU, s = this.scene, r = Math.PI / 180, cy = Math.cos(v.yaw * r), sy = Math.sin(v.yaw * r), cp = Math.cos(v.pitch * r), sp = Math.sin(v.pitch * r), th = Math.tan((v.fov * r) / 2), tw = (th * this.width) / this.height;
    e.set([v.x, v.y, v.z, v.lens, cy * tw, 0, -sy * tw, v.focus, -sy * sp * th, cp * th, -cy * sp * th, (2 * th) / this.height, sy * cp, sp, cy * cp, 0], 0);
    e.set([...this.sun, Math.cos(0.00465), ...this.sunLight, 1 / (2 * Math.PI * (1 - Math.cos(0.00465)))], 16);
    u.set([s.at.inst, s.at.mats, s.at.recs, s.at.refs, s.at.tlas, s.at.lights, s.at.grid, this.lamps.n, ...this.lamps.trees], 28);
    this.lampsInAir(v); e.set([(0.4 + v.mist * 3) / 3500, this.airN, s.at.air], 84); u[87] = q.has("nomasks") ? 0 : s.at.masks;
    for (let i = 0; i < 32; i++) e[100 + i] = this.airs[i] * this.open; e[107] = this.open; e.fill(0, 132, 140); const bore = this.bore?.(); if (bore) e.set(bore, 132);
    e.set([v.hour, this.night, v.wet, this.clock, ...this.air, (1 + v.mist * 3) / 26000, 0, v.bounces, 0, 0], 40);
  }
  sunLight = [0, 0, 0]; private air = [0, 0, 0]; /** the same towards the eight winds */ private readonly airs = new Float32Array(32);
  /** whether a place lies in a tunnel (where.ts), and how much of the open air's light there is round the eye */
  tunnel: ((x: number, y: number, z: number) => boolean) | null = null; /** and the tunnel near by (lib.wgsl in_tunnel) */ bore: (() => number[] | null) | null = null; private open = 1;

  /** The sky's numbers for sky.wgsl: sun, moon, cloud, night, more (kind, seconds of drift, mist, hour), tile, mixer. */
  private skyNumbers(v: View, seconds: number) {
    const s = this.sun, m = moonAt(v.hour), k = this.night, u = this.skyU;
    u.set([...s, 0, ...m.dir, m.lux, v.cloud, 1.3, 1.1, 7.3, 0.11 * k, 0.094 * k, 0.09 * k, k > 0.5 ? (k - 0.5) * 2 : 0, v.kind ?? -1, seconds, v.mist, v.hour, 0, 0, 0, 0, 1, 0, 0, 0]);
  }
  /** tile: the first tile of this frame, tiles in a row, their size (0: the whole map at once); mixer.x: tiles in a round */
  private skyTileInfo(first: number, size: number) { const t = new Uint32Array(this.skyU.buffer, 80, 4); t.set([first, SKY_TX, size, 0]); this.skyU[24] = SKY_TILES; }
  /** What the readers of the sky (lib.wgsl's sky_map) mix: the older and the newer layer, the newer's share, the seconds from the older's moment to
   * the one shown and from that to the newer's, and the height at which they move the clouds (0: not at all) */
  private skyShown(older: number, newer: number, f: number, back: number, ahead: number) {
    const v = this.view, kind = v.kind ?? -1, k = Math.min(3, Math.max(0, kind)), i = Math.min(2, Math.floor(k)), km = kind < 0 ? 4.5 : SKY_DRIFT_KM[i] + (SKY_DRIFT_KM[i + 1] - SKY_DRIFT_KM[i]) * (k - i);
    this.env.set([f, back, ahead, v.cloud > 0 ? km : 0], 88); this.envU.set([older, newer, this.scene?.stream?.means ?? 0, this.afar ? 1 : 0], 92);
  }

  /** Draws the whole sky anew (the weather map first if cover or kind changed): when the hour, the cloud or the mist are set. */
  private drawSky(v: View) {
    const d = this.device, s = sunAt(v.hour); this.sun = s; const o: [number, number, number] = [0, 0, 0]; this.model.sunTransmittance(RB + 0.05, s[1], o); this.sunLight = o.map((c) => c * 128000);
    this.night = Math.min(1, Math.max(0, (0.02 - s[1]) / 0.16)); const k = this.night;
    this.skyNumbers(v, this.skyClock); this.skyTileInfo(0, 0); d.queue.writeBuffer(this.skyBuf, 0, this.skyU);
    const enc = d.createCommandEncoder(), wkey = `${v.cloud} ${v.kind ?? -1}`;
    if (wkey !== this.skyWeatherKey) { this.skyWeatherKey = wkey; const p = enc.beginComputePass(); p.setPipeline(this.skyWeather); p.setBindGroup(0, this.skyWeatherGroup); p.dispatchWorkgroups(WEATHER / 8, WEATHER / 8); p.end(); }
    const c = this.skyCur, p = enc.beginComputePass(); p.setPipeline(this.skyPipe); p.setBindGroup(0, this.skyDraw[c]); p.dispatchWorkgroups(SKY[0] / 8, SKY[1] / 8); p.end();
    for (const k of [1, 2]) enc.copyTextureToTexture({ texture: this.skyMaps!, origin: [0, 0, c] }, { texture: this.skyMaps!, origin: [0, 0, (c + k) % 3] }, [SKY[0], SKY[1], 1]);   // all three: the lowest row of tiles is drawn only here
    d.queue.submit([enc.finish()]); this.skyTimes = [this.skyClock, this.skyClock, this.skyClock]; this.skyTile = 0; this.skyShown(c, (c + 1) % 3, 1, 0, 0);
    const h: [number, number, number] = [0, 0, 0], a = [0, 0, 0]; for (let i = 0; i < 8; i++) { const w = (i / 8) * 2 * Math.PI; this.model.radiance(Math.sin(w) * 0.9987, 0.05, Math.cos(w) * 0.9987, s[0], s[1], s[2], h); for (let c = 0; c < 3; c++) { a[c] += (h[c] * 128000) / 8; this.airs[i * 4 + c] = h[c] * 128000 + [0.17, 0.146, 0.14][c] * k; } }
    this.air = [a[0] + 0.17 * k, a[1] + 0.146 * k, a[2] + 0.14 * k];
  }

  /** While one plays: lets the clouds drift. Each frame a few tiles of the next map are drawn (for a moment one round of tiles ahead); the readers
   * mix the two drawn last where they look, each moved with the drift to the moment shown, so that the clouds move smoothly. No full map is
   * written in a frame. Not called while a reference picture adds up. */
  skyTick(dt: number) {
    if (!this.skyMaps || !this.last) return;
    const d = this.device, v = this.view; this.skyClock += dt; this.skyDt += (Math.min(dt, 0.1) - this.skyDt) * 0.1;
    if (this.skyTile === 0) this.skyTimes[2] = this.skyTimes[1] + Math.max(this.skyDt, 1 / 240) * (SKY_TILES / SKY_TILES_A_FRAME);
    // what is shown lags one round behind the clock: it goes from the older map to the newer while the next is drawn
    const [t0, t1, t2] = this.skyTimes, n = Math.min(SKY_TILES_A_FRAME, SKY_TILES - this.skyTile), shown = this.skyClock - (t2 - t1), f = t1 > t0 ? (shown - t0) / (t1 - t0) : 1;
    this.skyNumbers(v, t2); this.skyTileInfo(this.skyTile, SKY_TILE); d.queue.writeBuffer(this.skyBuf, 0, this.skyU);
    const c = this.skyCur, g = this.scene?.stream?.gauge, enc = d.createCommandEncoder(), p = enc.beginComputePass(g?.watch("sky", 1));
    p.setPipeline(this.skyPipe); p.setBindGroup(0, this.skyDraw[(c + 2) % 3]); p.dispatchWorkgroups(SKY_TILE / 8, SKY_TILE / 8, n); p.end(); if (g) g.send(enc); else d.queue.submit([enc.finish()]);
    this.skyShown(c, (c + 1) % 3, Math.min(1, Math.max(0, f)), shown - t0, t1 - shown);   // past the newer's moment (a slow round) the newer map is moved on
    this.skyTile += n; if (this.skyTile >= SKY_TILES) { this.skyTile = 0; this.skyCur = (c + 1) % 3; this.skyTimes = [t1, t2, t2]; }
  }

  /** While one plays, a worker looks for the lamps round here, and they burn a few pictures later. */
  play() { if (this.aside) return; const w = (this.aside = new Worker(new URL("./tree.worker.ts", import.meta.url), { type: "module" })); w.onmessage = (e: MessageEvent<Burning>) => { this.found = e.data; this.seeking = false; }; w.postMessage({ lamps: this.scene.lamps } satisfies Job); for (const l of this.tileLamps) w.postMessage(l satisfies Job); void this.scene.lampsLater?.then((l) => { this.scene.lamps = l; w.postMessage({ lamps: l } satisfies Job); this.lampAt = [NaN, 0, NaN]; }); }
  private tileLamps: Lamps[] = []; /** A tile of the city has come: its lamps. */ moreLamps(lamps: Float32Array<ArrayBuffer>, at: [number, number]) { this.tileLamps.push({ lamps, at }); this.aside?.postMessage({ lamps, at } satisfies Job); this.lampAt = [NaN, 0, NaN]; this.late = true; }
  private aside: Worker | null = null; private found: Burning | null = null; private seeking = false; private late = false;
  /** another number whenever the list of lamps is another */
  get hourOfLamps() { return this.lampHour; } private lampAt = [NaN, 0, NaN]; private lampTimes = 0;
  private airAt = [NaN, 0, 0]; private airHour = NaN;
  /** The lamps round the eye whose glow in the air one sees; looked up again after a few steps. */
  private lampsInAir(v: View) {
    if (this.airHour === this.lampHour && Math.hypot(v.x - this.airAt[0], v.y - this.airAt[1], v.z - this.airAt[2]) < 3) return; this.airAt = [v.x, v.y, v.z]; this.airHour = this.lampHour; const a = this.lamps.open, n = a.length / 8, best: { k: number; w: number }[] = [];
    for (let k = 0; k < n; k++) { const x = a[k * 8] - v.x, y = a[k * 8 + 1] - v.y, z = a[k * 8 + 2] - v.z, w = a[k * 8 + 3] / (x * x + y * y + z * z + 60); if (best.length < AIR) { best.push({ k, w }); if (best.length === AIR) best.sort((p, q) => q.w - p.w); } else if (w > best[AIR - 1].w) { let i = AIR - 1; while (i > 0 && best[i - 1].w < w) { best[i] = best[i - 1]; i--; } best[i] = { k, w }; } }
    const o = new Float32Array(AIR * 8); best.forEach((b, i) => o.set(a.subarray(b.k * 8, b.k * 8 + 8), i * 8)); this.device.queue.writeBuffer(this.scene.words, this.scene.at.air * 16, o); this.airN = best.length;
  }
  private airN = 0;

  /** One more path for every pixel. */
  pass() { this.way = null;
    const d = this.device, e = this.env, u = this.envU, G = [8, Math.ceil(this.width / 8)];
    for (let y = 0; y < this.height; y += this.lines) {
      const n = Math.min(this.lines, this.height - y); u.set([this.width, this.height, y, n], 24); e[15] = this.passes; e[48] = this.clampAt(); e[50] = this.passes ? 1 : 0; u.set(this.begin, 80); d.queue.writeBuffer(this.envBuf, 0, e);
      const enc = d.createCommandEncoder(), p = enc.beginComputePass(); p.setPipeline(this.path); p.setBindGroup(0, this.g0); p.setBindGroup(1, this.g1); p.setBindGroup(2, this.g2); p.dispatchWorkgroups(G[1], Math.ceil(n / 8)); p.end(); d.queue.submit([enc.finish()]);
    }
    this.passes++;
  }
  /** Sparks: the most that light that came round corners may add in one path. In the noon sun a white wall has some 25,000. */
  clampAt() { const day = Math.max(this.sunLight[1] * Math.max(this.sun[1], 0.05), 30); return Math.min(60000, day * 1.6 + 700); }

  private step(enc: GPUCommandEncoder, name: string, w: number, h: number, from: GPUTexture, add: GPUTexture, to: GPUTexture | null, done: GPUTexture | null, k = 0, clock = "") {
    const d = this.device, i = this.postN++; let b = this.postBufs[i]; if (!b) this.postBufs[i] = b = d.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const v = this.view, a = new Float32Array([0, 0, 0, 0, v.ev, 0.045, 0.012, v.auto ? 1 : 0]); new Uint32Array(a.buffer).set([this.width, this.height, k, name === "finish" ? Math.round(this.shutter * 1000) : 0]); d.queue.writeBuffer(b, 0, a);
    const p = enc.beginComputePass(clock ? this.scene?.stream?.gauge.watch(clock, w * h) : undefined); p.setPipeline(this.post[name]); p.setBindGroup(0, d.createBindGroup({ layout: this.postLayout, entries: [{ binding: 0, resource: { buffer: b } }, { binding: 1, resource: { buffer: this.sum } }, { binding: 2, resource: { buffer: this.meter } }, { binding: 3, resource: from.createView() }, { binding: 4, resource: add.createView() }, { binding: 5, resource: (to ?? this.blank2).createView() }, { binding: 6, resource: this.smp }, { binding: 7, resource: (done ?? this.spare).createView() }, { binding: 8, resource: (name === "finish" && this.way ? this.way : this.blank).createView() }] })); if (name === "measure") p.dispatchWorkgroups(1); else p.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8)); p.end();
  }
  /** the map of the far street lamps' light (src/glow.ts), and how it is brought in */ private afar: GPUTexture | null = null; lampsAfar: (map: GPUTexture) => void = (map) => { this.afar = map; }; /** 0 by day, 1 by night */ get dark() { return this.night; }
  /** seconds that what moves has been moving (movers.ts): the clock of the signals */ clock = 0; /** what the meter chose last (a few frames old); 0: not yet */ exposure = 0; private meterRead!: GPUBuffer; private metering = false;
  /** how far each pixel has moved since the last frame (live.ts), for the shutter; null: a still picture */ way: GPUTexture | null = null; /** the share of a frame that the shutter is open */ shutter = 0.5;
  /** Develops what has gathered so far into `done`, and shows it. */
  develop(show?: GPUTexture) {
    const enc = this.device.createCommandEncoder(), B = this.blur, R = this.rise, o = this.blank; this.postN = 0;
    this.step(enc, "measure", 1, 1, o, o, null, null, 0, "measure"); this.step(enc, "expose", this.width, this.height, o, o, this.hdr, null, 0, "expose");
    B.forEach((t, k) => this.step(enc, "down", t.width, t.height, k ? B[k - 1] : this.hdr, o, t, null, k, k ? "" : "glare"));
    for (let k = R.length - 1; k >= 0; k--) this.step(enc, "up", R[k].width, R[k].height, k === R.length - 1 ? B[k + 1] : R[k + 1], B[k], R[k], null);
    this.step(enc, "finish", this.width, this.height, this.hdr, R[0], null, this.done, 0, "film");
    if (show) enc.copyTextureToTexture({ texture: this.done }, { texture: show }, [this.width, this.height]);
    const ask = !this.metering; if (ask) { this.meterRead ??= this.device.createBuffer({ size: 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); enc.copyBufferToBuffer(this.meter, 0, this.meterRead, 0, 32); }
    const g = this.scene?.stream?.gauge; if (g) g.send(enc); else this.device.queue.submit([enc.finish()]);
    if (ask) { this.metering = true; void this.meterRead.mapAsync(GPUMapMode.READ).then(() => { const e = new Float32Array(this.meterRead.getMappedRange())[2]; if (e > 0 && Number.isFinite(e)) this.exposure = e; this.meterRead.unmap(); this.metering = false; }); }
  }
  /** The finished picture as bytes, four per pixel. */
  async grab(): Promise<{ w: number; h: number; data: Uint8ClampedArray<ArrayBuffer>; meter: number[] }> {
    const d = this.device, row = Math.ceil((this.width * 4) / 256) * 256, b = d.createBuffer({ size: row * this.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), m = d.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), enc = d.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: this.done }, { buffer: b, bytesPerRow: row }, [this.width, this.height]); enc.copyBufferToBuffer(this.meter, 0, m, 0, 16); d.queue.submit([enc.finish()]); await Promise.all([b.mapAsync(GPUMapMode.READ), m.mapAsync(GPUMapMode.READ)]);
    const from = new Uint8Array(b.getMappedRange()), data = new Uint8ClampedArray(this.width * this.height * 4); for (let y = 0; y < this.height; y++) data.set(from.subarray(y * row, y * row + this.width * 4), y * this.width * 4); for (let i = 3; i < data.length; i += 4) data[i] = 255;
    const meter = [...new Float32Array(m.getMappedRange())]; b.destroy(); m.destroy(); return { w: this.width, h: this.height, data, meter };
  }
}
