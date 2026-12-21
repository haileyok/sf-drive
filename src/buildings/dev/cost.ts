/**
 * node [--jitless] cost.js <public/data> <solid.raw> [cache dir] [x z yaw speed seconds]: what houses.ts costs the page's own thread, without a graphics card: a ride of so many seconds after
 * three of standing still, at 60 pictures a second. QUERY=?early: with everything there from the start. --jitless: as in a browser that doesn't compile. solid.raw: data/solid.png as plain bytes. With a cache dir the houses are built once.
 * PIECES=1: only what is drawn when standing, by buffer. WHY=1: which lists were made anew and why.
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { deserialize, serialize } from "node:v8";
import { NullEngine } from "@babylonjs/core/Engines/nullEngine";
import { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial";
import { TargetCamera } from "@babylonjs/core/Cameras/targetCamera";
import { Matrix, Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { Scene } from "@babylonjs/core/scene";
import { lookAround } from "../../core/around";
import type { HeightMeta } from "../../core/heights";
import type { MeshData } from "../../core/sfm";
import { Horizon, pieces, view } from "../../core/view";
import type { TilePool } from "../../world/tilePool";
import { type Ask, buildTile, furnish } from "../index";
import type { FacadeMaterial } from "../material";
import type { Lod } from "../types";

const [data, solid, cache, X = "-1503", Z = "-240", YAW = "80", SPEED = "15", SECS = "10"] = process.argv.slice(2), G = globalThis as unknown as Record<string, unknown>;
G.location = { search: process.env.QUERY ?? "" };
/** what the workers have to say, handed out between pictures */
const soon: (() => void)[] = [];
G.Worker = class { onmessage?: (e: unknown) => void; postMessage(m: { id: number; lists: Uint32Array[]; by: number[] }) { soon.push(() => { m.lists.forEach((a, k) => { for (let i = 0; i < a.length; i++) a[i] += m.by[k]; }); this.onmessage?.({ data: m }); }); } };

async function main(): Promise<void> {
  const { Houses } = await import("../houses");
  const engine = new NullEngine({ renderWidth: 2560, renderHeight: 1440, textureSize: 512, deterministicLockstep: false, lockstepMaxSteps: 1 }), scene = new Scene(engine), camera = new TargetCamera("eye", Vector3.Zero(), scene);
  // a card that only counts
  const sent = { lists: 0, copies: 0, bytes: 0, calls: 0, made: 0, drawn: 0, runs: 0 };
  const gl = new Proxy({} as Record<string, unknown>, { get: (o, k) => (o[k as string] ??= /^[A-Z_0-9]+$/.test(String(k)) ? 1 : k === "getExtension" ? () => ({ multiDrawElementsWEBGL: (_m: number, c: Int32Array, _a: number, _t: number, _o: Int32Array, _b: number, n: number) => { sent.runs += n; for (let i = 0; i < n; i++) sent.drawn += c[i] / 3; } })
    : k === "bufferData" ? (_t: number, a: number | ArrayBufferView) => { if (typeof a === "number") sent.made++; else { sent.lists++; sent.bytes += a.byteLength; } } : k === "copyBufferSubData" ? () => { sent.copies++; } : k === "bufferSubData" ? (_t: number, _at: number, a: ArrayBufferView & { BYTES_PER_ELEMENT: number }, _o: number, n: number) => { sent.bytes += n * a.BYTES_PER_ELEMENT; sent.calls++; } : () => ({})) });
  let draws = 0, dearest = 0;
  Object.assign(engine, { _gl: gl, applyStates() {}, _reportDrawCall() { draws++; }, _currentEffect: { getAttributeLocationByName: () => 0 }, recordVertexArrayObject: () => ({}), bindVertexArrayObject() {} });

  const meta = JSON.parse(readFileSync(`${data}/height.json`, "utf8")) as HeightMeta, raw = readFileSync(`${data}/height.bin`), T = new Uint16Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer), ground = T.slice(), top = readFileSync(solid);
  for (let i = 0; i < T.length; i++) T[i] = Math.max(0, Math.min(65535, T[i] - Math.round(0.4 / meta.scale) + (top[i] * 0.5) / meta.scale));
  const guard: { onmessage?: (e: unknown) => void; postMessage(m: { x: number; y: number; z: number; lift: number; slope: Float32Array }): void } = { postMessage(m) { soon.push(() => { const known = lookAround(T, T, 1, meta, m.x, m.y, m.z, m.lift, m.slope); this.onmessage?.({ data: { ...m, known, cost: 0 } }); }); } };
  view.horizon = new (Horizon as unknown as new (w: unknown) => Horizon)(guard);
  const high = (x: number, z: number) => meta.base + meta.scale * ground[Math.round((z - meta.z0) / meta.step) * meta.nx + Math.round((x - meta.x0) / meta.step)] + 1.7;

  // GOODS=furniture.bin: what stands in the shops as well
  if (process.env.GOODS) await furnish(`data:;base64,${readFileSync(process.env.GOODS).toString("base64")}`);
  // tiles, two pictures after they were asked for
  const queue: { q: { url: string; lod: Lod; ask: Ask }; far: () => number; done: (m: MeshData[] | null) => void }[] = [], files = new Map<string, unknown>();
  const build = (url: string, lod: Lod, ask: Ask): MeshData[] => {
    const key = `${cache}/${url.split("/").pop()!.slice(0, -5)}_${lod}_${ask.ids ? `${ask.ids[0]}_${ask.fine}` : "all"}.bin`;
    if (cache && existsSync(key)) return deserialize(readFileSync(key)) as MeshData[];
    if (!files.has(url)) { const f = `${data}/${url.slice(5)}`; files.set(url, existsSync(f) ? JSON.parse(readFileSync(f, "utf8")) : { buildings: [] }); }
    const made = buildTile(files.get(url) as never, lod, ask);
    if (cache) writeFileSync(key, serialize(made));
    return made;
  };
  const pool = { request: (q: never, far: () => number) => new Promise<MeshData[] | null>((done) => { queue.push({ q, far, done }); }) } as unknown as TilePool;
  const serve = (n: number) => {
    queue.sort((a, b) => a.far() - b.far());
    for (const { q, far, done } of queue.splice(0, n)) done(far() === Infinity ? null : q.ask.ids ? q.ask.ids.flatMap((id) => build(q.url, q.lod, { ...q.ask, ids: [id] })) : build(q.url, q.lod, q.ask));
  };

  const maps = [0, 1, 2, 3].map(() => new Matrix()), size = [19, 46, 175, 1400], sun = new Vector3(-0.62, -0.42, 0.35).normalize();
  // while something dissolves both forms are drawn in the picture, but only what stands throws a shadow
  const casters = new Set<object>(), shadows = { getLight: () => ({ getShadowDirection: () => sun }), getCascadeTransformMatrix: (i: number) => maps[i], addShadowCaster(m: object) { casters.add(m); } } as unknown as CascadedShadowGenerator;
  const material = Object.assign(new StandardMaterial("facade", scene), { panes: new StandardMaterial("panes", scene) }) as unknown as FacadeMaterial;
  const houses = new Houses(scene, pool, material, shadows), meshes = scene.meshes.filter((m) => pieces.has(m)) as (typeof scene.meshes)[number][];
  // nothing is compiled here
  for (const m of meshes) m.isReady = () => true;

  /** by map of the sun: triangles and runs */
  const shade = [[0, 0], [0, 0], [0, 0], [0, 0]];
  let yaw = (Number(YAW) * Math.PI) / 180, turn = 0;
  const step = 1 / 60, speed = Number(SPEED);
  let x = Number(X), z = Number(Z), frame = 0, clock = 0;
  // CPU=1: the time this thread had the processor, for when others are at work as well
  const thread = (process as unknown as { threadCpuUsage(): { user: number; system: number } }).threadCpuUsage?.bind(process), wall = performance.now.bind(performance), now = process.env.CPU && thread ? () => { const u = thread(); return (u.user + u.system) / 1000; } : wall;
  const one = (v: number) => {
    yaw += turn * step;
    x += Math.sin(yaw) * v * step; z += Math.cos(yaw) * v * step;
    view.speed = v;
    camera.position.set(x, high(x, z), z); camera.rotation.set(0, yaw, 0);
    scene.activeCamera = camera; scene.setTransformMatrix(camera.getViewMatrix(true), camera.getProjectionMatrix());
    for (let i = 0; i < 4; i++) {
      const s = size[i], texel = (2 * s) / 2048, V = Matrix.LookAtLH(Vector3.Zero(), sun, Vector3.Up()), f = i ? s * 0.6 : 0, c = Vector3.TransformCoordinates(new Vector3(x + Math.sin(yaw) * f, camera.position.y, z + Math.cos(yaw) * f), V);
      const W = Matrix.OrthoOffCenterLH(-s, s, -s, s, -2000, 2000);
      V.addAtIndex(12, -Math.round(c.x / texel) * texel); V.addAtIndex(13, -Math.round(c.y / texel) * texel);
      if (i < 2 || frame % (i === 2 ? 2 : 4) === 0) V.multiplyToRef(W, maps[i]);
    }
    sent.bytes = sent.calls = sent.lists = sent.copies = draws = dearest = 0;
    // the clock of the game: pictures come at 60 a second however long this takes
    clock += 1000 / 60; const fake = clock; performance.now = () => fake;
    const t0 = now(); houses.update(x, camera.position.y, z); const t1 = now();
    let lists = 0;
    const pass = (n: number) => { const a = now(), was = draws; for (const m of meshes) if (m.isEnabled() && (!n || casters.has(m)) && pieces.get(m)!.pick()) pieces.get(m)!.draw(engine); lists += now() - a; dearest = Math.max(dearest, draws - was); };
    for (let i = 0; i < 4; i++) if (i < 2 || frame % (i === 2 ? 2 : 4) === 0) { view.shine(maps[i].m, 2048, i); sent.drawn = sent.runs = 0; pass(i + 1); shade[i] = [sent.drawn, sent.runs]; }
    // the picture comes last, as in the game
    view.look(camera, scene.getTransformMatrix()); sent.drawn = sent.runs = 0; pass(0); const { drawn, runs } = sent;
    performance.now = wall;
    frame++;
    for (const f of soon.splice(0)) f();
    return { update: t1 - t0, lists, bytes: sent.bytes, calls: sent.calls, sent: sent.lists, copies: sent.copies, draws, dearest, drawn, runs, sun: shade.reduce((a, s) => a + s[0], 0), sunRuns: shade.reduce((a, s) => a + s[1], 0) };
  };
  // WHY=1: which lists were made anew, for what reason, and what each cost
  const made: { frame: number; q: number; why: string; ms: number }[] = [], O = houses as unknown as { made: { forms: number; veil: number }[]; pictured: number; afar: number; formed: number; veiled: number } & Record<"picture" | "others", (v: number | boolean) => number>;
  if (process.env.WHY) for (const f of ["picture", "others"] as const) { const own = O[f].bind(houses); O[f] = (v) => { const q = f === "others" ? v as number : v ? 6 : 0, M = O.made[q], why = M.forms !== (q === 6 ? O.afar : q ? O.formed : O.pictured) ? "forms" : M.veil !== O.veiled ? "veil" : "view", t = now(), work = own(v); made.push({ frame, q, why, ms: now() - t }); return work; }; }
  const t0 = now();
  let n = 0;
  // SLOW=n: so many answers from the workers per picture
  let spent = 0;
  for (; n < 4000 && !(houses.settled && !queue.length && n > 30); n++) { const r = one(0); spent += r.update + r.lists; serve(Number(process.env.SLOW ?? 99)); await Promise.resolve(); await new Promise((r) => setImmediate(r)); }
  console.log(`settled after ${n} pictures, ${((now() - t0) / 1000).toFixed(1)} s, of that houses.ts ${spent.toFixed(0)} ms; buffers made ${sent.made}, ${JSON.stringify(houses.stats)}, houses [fine, own] ${houses.count}`);
  sent.made = 0;
  const say = (name: string, L: ReturnType<typeof one>[]) => {
    const of = (f: (r: (typeof L)[number]) => number) => { const a = L.map(f).sort((p, q) => p - q); return `${(a.reduce((p, q) => p + q, 0) / a.length).toFixed(2)} avg, ${a[a.length >> 1].toFixed(2)} median, ${a[Math.floor(a.length * 0.95)].toFixed(2)} 95 %, ${a[a.length - 1].toFixed(2)} most`; };
    console.log(`=== ${name}: ${L.length} pictures\nupdate ${of((r) => r.update)}\nlists  ${of((r) => r.lists)}\nboth   ${of((r) => r.update + r.lists)}\nMB     ${of((r) => r.bytes / 1e6)}; all ${(L.reduce((a, r) => a + r.bytes, 0) / 1e6).toFixed(1)}, calls ${L.reduce((a, r) => a + r.calls, 0)}, copies ${L.reduce((a, r) => a + r.copies, 0)}, index lists ${L.reduce((a, r) => a + r.sent, 0)}, most in a frame ${Math.max(...L.map((r) => r.sent))}\ndraws, all passes ${of((r) => r.draws)}; most in one pass ${Math.max(...L.map((r) => r.dearest))}\ntriangles in the picture ${of((r) => r.drawn / 1e6)} M, runs ${of((r) => r.runs)}\ntriangles in the four maps ${of((r) => r.sun / 1e6)} M, runs ${of((r) => r.sunRuns)}\nbuffers made ${sent.made}, houses ${houses.count}, ${JSON.stringify(houses.stats)}`);
  };
  // JUMPS="x,z;x,z": leaps across town first, each until all is there
  for (const [a, b] of (process.env.JUMPS ?? "").split(";").filter(Boolean).map((j) => j.split(",").map(Number))) {
    x = a; z = b;
    let k = 0;
    for (; k < 3000 && !(houses.settled && !queue.length && k > 3); k++) { one(0); serve(99); await Promise.resolve(); await new Promise((r) => setImmediate(r)); }
    console.log(`jump to ${x}, ${z}: ${houses.settled ? "settled" : "NOT SETTLED"} after ${k} pictures, ${JSON.stringify(houses.stats)}`);
  }
  const some = async (name: string, v: number, s: number) => {
    const L: ReturnType<typeof one>[] = [], from = frame; made.length = 0;
    for (let i = 0; i < s * 60; i++) { L.push(one(v)); serve(1); await new Promise((r) => setImmediate(r)); }
    say(name, L);
    if (process.env.WHY) {
      const T: Record<string, number[]> = {}; for (const m of made) (T[`${["picture", "map 0", "map 1", "map 2", "map 3", "mirror", "far"][m.q]} ${m.why}`] ??= []).push(m.ms);
      for (const [k, v] of Object.entries(T).sort()) { v.sort((a, b) => a - b); console.log(`  ${k.padEnd(16)} ${String(v.length).padStart(4)} times, ${(v.reduce((a, b) => a + b, 0) / v.length).toFixed(2)} ms, most ${v.at(-1)!.toFixed(2)}`); }
      for (const [i, r] of L.map((r, i) => [i, r] as const).sort((a, b) => b[1].lists - a[1].lists).slice(0, 6)) console.log(`  frame ${i}: ${r.lists.toFixed(2)} ms:`, made.filter((m) => m.frame === from + i).map((m) => `${m.q} ${m.why} ${m.ms.toFixed(2)}`).join(", "));
    }
    if (process.env.EACH) console.log(L.map((r) => `${r.update.toFixed(1)}+${r.lists.toFixed(1)}/${(r.bytes / 1e6).toFixed(1)}`).join(" "));
  };
  await some("standing", 0, 3);
  if (process.env.PIECES) {
    // what is drawn of each buffer in the picture and in each map: pieces, thousands of triangles, how many pieces are smaller than 50 and 200 triangles, how many gaps up to 200 and 600 there are, and how far away
    const H = houses as unknown as { flat: { name: string; bundles: { runs: { n: number; at: Int32Array; count: Int32Array }[] }[] }[] };
    for (const [k, what] of [[0, "picture"], [3, "map 0"], [4, "map 1"], [5, "map 2"], [6, "map 3"]] as const) for (const p of H.flat) {
      // each list by itself, far from the next one
      const P = p.bundles.flatMap(({ runs }, b) => Array.from({ length: runs[k].n }, (_, i) => [b * 1e7 + runs[k].at[i] / 12, runs[k].count[i] / 3])).sort((a, b) => a[0] - b[0]), n = P.length, lists = p.bundles.filter((b) => b.runs[k].n).length, gaps = P.slice(1).map((q, i) => q[0] - P[i][0] - P[i][1]), less = (l: number[], m: number) => l.filter((v) => v <= m).length;
      if (n) console.log(`${what} ${p.name.padEnd(20)} ${String(n).padStart(4)} pieces in ${lists} lists ${(P.reduce((s, q) => s + q[1], 0) / 1e3).toFixed(1).padStart(7)} k; pieces <50 ${less(P.map((q) => q[1]), 50)} <200 ${less(P.map((q) => q[1]), 200)}; gaps <=200 ${less(gaps, 200)} <=600 ${less(gaps, 600)}`);
    }
    return;
  }
  await some(`${speed} m/s`, speed, Number(SECS));
  await some("standing again", 0, 3);
  turn = 2;
  await some("looking around, 115 degrees a second", 0, 4);
}
void main();
