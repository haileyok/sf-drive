/** Loads a packed scene (engine/tools/pack.ts) into the card's memory. */
export interface LightJson { kind: "point" | "spot" | "rect"; pos: number[]; dir?: number[]; radius?: number; size?: number[]; right?: number[]; angle?: number[]; lumens: number; color?: number[]; kelvin?: number; when?: string | number[]; why?: string }
export interface SceneJson { scene: string; tris: number; verts: number; instances: number; families: string[]; classes: number[]; layers: number[]; materials: string[]; meshes: string[]; lights: LightJson[] }
export interface Scene {
  json: SceneJson; verts: GPUBuffer; tris: GPUBuffer; nodes: GPUBuffer; btris: GPUBuffer; words: GPUBuffer;
  /** where in `words`, in fours */ at: { inst: number; mats: number; recs: number; refs: number; tlas: number; lights: number; grid: number };
  textures: GPUTexture[]; bytes: number;
}
const MOST_LIGHTS = 16384, GRID_WORDS = 1 << 20;
export const GRID = 200;

async function pour(url: string, sink: (part: Uint8Array<ArrayBuffer>, at: number) => void, step: (n: number) => void) {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const size = Number(r.headers.get("content-length")), read = r.body!.getReader(); let hold = new Uint8Array(1 << 22), n = 0, at = 0;
  for (;;) {
    const { done, value } = await read.read(); if (done) break; let from = 0; step(value.length);
    while (from < value.length) { const k = Math.min(hold.length - n, value.length - from); hold.set(value.subarray(from, from + k), n); n += k; from += k; if (n === hold.length) { sink(hold, at); at += n; n = 0; } }
  }
  if (n) sink(hold.subarray(0, (n + 3) & ~3), at);
  if (size && at + n !== size) throw new Error(`${url}: ${at + n} of ${size} bytes`);
}

export async function loadScene(device: GPUDevice, base: string, progress: (share: number, what: string) => void): Promise<Scene> {
  const json = await (await fetch(`${base}/scene.json`)).json() as SceneJson, sizes: Record<string, number> = {};
  const names = ["verts", "tris", "nodes", "btris", "inst", "mats", "recs", "texrefs", "tlas", ...json.classes.map((c) => `tex_${c}`)];
  await Promise.all(names.map(async (n) => { sizes[n] = Number((await fetch(`${base}/${n}.bin`, { method: "HEAD" })).headers.get("content-length")); }));
  const all = Object.values(sizes).reduce((a, b) => a + b, 0); let got = 0;
  const step = (what: string) => (n: number) => { got += n; progress(got / all, what); };
  const big = async (n: string) => { const b = device.createBuffer({ label: n, size: sizes[n], usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); await pour(`${base}/${n}.bin`, (p, at) => device.queue.writeBuffer(b, at, p), step("shapes")); return b; };
  const verts = await big("verts"), tris = await big("tris"), nodes = await big("nodes"), btris = await big("btris");
  const small = ["inst", "mats", "recs", "texrefs", "tlas"], off: Record<string, number> = {}; let w = 0;
  for (const n of small) { off[n] = w; w += Math.ceil(sizes[n] / 16); }
  const lights = w; w += MOST_LIGHTS * 4; const grid = w; w += GRID_WORDS / 4;
  const words = device.createBuffer({ label: "words", size: w * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  for (const n of small) await pour(`${base}/${n}.bin`, (p, at) => device.queue.writeBuffer(words, off[n] * 16 + at, p), step("shapes"));
  const textures: GPUTexture[] = [];
  for (let c = 0; c < json.classes.length; c++) {
    const size = json.classes[c], layers = json.layers[c], steps = Math.log2(size) + 1, none = !layers;
    const t = device.createTexture({ label: `pictures ${size}`, size: none ? [4, 4, 1] : [size, size, layers], mipLevelCount: none ? 1 : steps, format: "bc7-rgba-unorm", viewFormats: ["bc7-rgba-unorm-srgb"], usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    textures.push(t); if (none) continue;
    // the file is one layer after the other, each with all its steps, big to small
    const plan: { m: number; b: number; bytes: number }[] = []; for (let m = 0; m < steps; m++) { const b = Math.max(1, (size >> m) / 4); plan.push({ m, b, bytes: b * b * 16 }); }
    let layer = 0, k = 0, n = 0, hold = new Uint8Array(plan[0].bytes);
    await pour(`${base}/tex_${size}.bin`, (p) => {
      let from = 0;
      while (from < p.length && layer < layers) {
        const { m, b, bytes } = plan[k], take = Math.min(bytes - n, p.length - from); hold.set(p.subarray(from, from + take), n); n += take; from += take;
        if (n < bytes) break;
        device.queue.writeTexture({ texture: t, mipLevel: m, origin: [0, 0, layer] }, hold, { bytesPerRow: b * 16, rowsPerImage: b }, [b * 4, b * 4, 1]); n = 0; if (++k === plan.length) { k = 0; layer++; }
      }
    }, step("pictures"));
  }
  await device.queue.onSubmittedWorkDone();
  return { json, verts, tris, nodes, btris, words, at: { inst: off.inst, mats: off.mats, recs: off.recs, refs: off.texrefs, tlas: off.tlas, lights, grid }, textures, bytes: all };
}

/** Colour of a glowing body, brightest channel 1 (fit by Tanner Helland, made linear). */
export function kelvin(k: number): number[] {
  const t = k / 100, c = (v: number) => Math.min(255, Math.max(0, v)) / 255;
  const r = t <= 66 ? 1 : c(329.7 * (t - 60) ** -0.1332), g = t <= 66 ? c(99.47 * Math.log(t) - 161.1) : c(288.1 * (t - 60) ** -0.0755), b = t >= 66 ? 1 : t <= 19 ? 0 : c(138.5 * Math.log(t - 10) - 305);
  return [r, g, b].map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
}
const on = (l: LightJson, hour: number, night: number) => l.when === undefined || l.when === "always" || (l.when === "night" ? night > 0.35 : Array.isArray(l.when) && (l.when[0] <= l.when[1] ? hour >= l.when[0] && hour < l.when[1] : hour >= l.when[0] || hour < l.when[1]));

/** Puts the lights of this hour into `words`, with a list of the strongest for every square of the ground. Returns the grid and how many burn. */
export function placeLights(device: GPUDevice, s: Scene, hour: number, night: number): { grid: [number, number, number, number]; n: number } {
  const burn = s.json.lights.filter((l) => on(l, hour, night)).slice(0, MOST_LIGHTS), n = burn.length, f = new Float32Array(Math.max(1, n) * 16), power = new Float32Array(n);
  burn.forEach((l, i) => {
    const o = i * 16, col = l.color ?? kelvin(l.kelvin ?? 3000), sum = 0.2126 * col[0] + 0.7152 * col[1] + 0.0722 * col[2], kind = l.kind === "rect" ? 2 : l.kind === "spot" ? 1 : 0, d = l.dir ?? [0, -1, 0], dl = Math.hypot(d[0], d[1], d[2]) || 1;
    const [a0, a1] = (l.angle ?? [30, 60]).map((a) => Math.cos((a * Math.PI) / 180)); let k: number;
    if (kind === 2) k = l.lumens / (Math.PI * l.size![0] * l.size![1]); else if (kind === 1) k = l.lumens / (2 * Math.PI * (1 - (a0 + a1) / 2)); else k = l.lumens / (4 * Math.PI);
    f.set([l.pos[0], l.pos[1], l.pos[2], kind, d[0] / dl, d[1] / dl, d[2] / dl, Math.max(l.radius ?? 0.05, 0.01), (col[0] / sum) * k, (col[1] / sum) * k, (col[2] / sum) * k, a0], o);
    if (kind === 2) { const r = l.right ?? [1, 0, 0], rl = Math.hypot(r[0], r[1], r[2]) || 1, hw = l.size![0] / 2; f.set([(r[0] / rl) * hw, (r[1] / rl) * hw, (r[2] / rl) * hw, l.size![1] / 2], o + 12); } else f[o + 15] = a1;
    power[i] = kind === 2 ? k * l.size![0] * l.size![1] : k;
  });
  device.queue.writeBuffer(s.words, s.at.lights * 16, f);
  let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
  for (const l of burn) { x0 = Math.min(x0, l.pos[0]); x1 = Math.max(x1, l.pos[0]); z0 = Math.min(z0, l.pos[2]); z1 = Math.max(z1, l.pos[2]); }
  if (!n) return { grid: [0, 0, 1, 0], n: 0 };
  x0 = Math.max(x0 - 60, -800); z0 = Math.max(z0 - 60, -800); x1 = Math.min(x1 + 60, 800); z1 = Math.min(z1 + 60, 800);
  const cell = Math.max(3, Math.max(x1 - x0, z1 - z0) / GRID), lists: { i: number; e: number }[][] = Array.from({ length: GRID * GRID }, () => []);
  for (let i = 0; i < n; i++) {
    const p = burn[i].pos, reach = Math.min(250, Math.sqrt(power[i] / 0.03)), cx = (p[0] - x0) / cell, cz = (p[2] - z0) / cell, r = reach / cell;
    for (let z = Math.max(0, Math.floor(cz - r)); z <= Math.min(GRID - 1, cz + r); z++) for (let x = Math.max(0, Math.floor(cx - r)); x <= Math.min(GRID - 1, cx + r); x++) {
      const dx = Math.max(0, Math.abs(x + 0.5 - cx) - 0.5) * cell, dz = Math.max(0, Math.abs(z + 0.5 - cz) - 0.5) * cell, d2 = dx * dx + dz * dz; if (d2 > reach * reach) continue;
      lists[z * GRID + x].push({ i, e: power[i] / (d2 + 4) });
    }
  }
  const head = GRID * GRID * 2, u = new Uint32Array(GRID_WORDS); let at = head; const room = Math.floor((GRID_WORDS - head) / (GRID * GRID));
  const cap = Math.max(16, Math.min(96, room > 0 ? room * 4 : 16));
  lists.forEach((l, c) => { l.sort((a, b) => b.e - a.e); const m = Math.min(l.length, cap, GRID_WORDS - at); u[c * 2] = s.at.grid * 4 + at; u[c * 2 + 1] = m; for (let k = 0; k < m; k++) u[at++] = l[k].i; });
  device.queue.writeBuffer(s.words, s.at.grid * 16, u);
  return { grid: [x0, z0, 1 / cell, GRID], n };
}
