// jitless.mjs <repo> <out.png> <url> [jit]: a page in a browser without just-in-time compiler and WebAssembly, as on the player's Mac: troubles, picture, own work per frame standing and moving, and where it goes
import { createRequire } from "node:module"; import { writeFileSync } from "node:fs";
const [repo, out, url, jit] = process.argv.slice(2); if (!process.env.GPU_JOB) process.exit(2);
const { chromium } = createRequire(repo + "/package.json")("playwright-core");
const b = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=vulkan", "--enable-angle-features=preferDeviceLocalMemoryHostVisible", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu", "--disable-gpu-vsync", "--disable-frame-rate-limit", ...(jit ? [] : ["--js-flags=--jitless"])] });
const p = await b.newPage({ viewport: { width: +(process.env.WIDE ?? 1920), height: +(process.env.HIGH ?? 1080) } });
p.on("pageerror", (e) => console.log("[pageerror]", String(e.stack ?? e.message).slice(0, 400)));
p.on("console", (m) => { if (m.type() === "error" && !/404/.test(m.text())) console.log("[error]", m.text().slice(0, 300)); });
const t0 = Date.now(); await p.goto(url, { waitUntil: "commit" });
await p.waitForTimeout(4000); await p.waitForFunction(() => window.__ready === true, null, { timeout: 280000 });
console.log("WebAssembly", await p.evaluate(() => typeof WebAssembly), "ready after", ((Date.now() - t0) / 1000).toFixed(1), "s"); await p.waitForTimeout(3000);
await p.screenshot({ path: out });
console.log("census", JSON.stringify(await p.evaluate(() => { const S = window.__game.scene ?? window.__game.engine.scenes[0], by = {}; let on = 0; const A = new Set(S.getActiveMeshes().data.slice(0, S.getActiveMeshes().length)); const key = (m) => m.name.replace(/[-_ .]?[0-9][^ ]*/g, "").slice(0, 18); for (const m of S.meshes) { if (m.isEnabled()) on++; const e = (by[key(m)] ??= [0, 0, 0]); e[0]++; if (m.isEnabled()) e[1]++; if (A.has(m)) e[2]++; } return { meshes: S.meshes.length, on, active: A.size, lights: S.lights.length, top: Object.entries(by).sort((a, b) => b[1][1] - a[1][1]).slice(0, 40).map(([k, v]) => k + " " + v.join("/")).join("; ") }; })));
await p.evaluate(() => { const E = window.__game.engine, gl = E._gl, link = gl.linkProgram.bind(gl); window.__p = []; gl.linkProgram = (q) => { const s = gl.getAttachedShaders(q).map((x) => gl.getShaderSource(x) ?? ""); window.__p.push([Math.round(performance.now()), (s[1] ?? "").match(/SHADER_NAME[^\n]*/)?.[0] ?? "", [...(s[0] + s[1]).matchAll(/^#define ([A-Z_0-9a-z]+)( 1)?$/gm)].map((m) => m[1]).filter((v, i, a) => a.indexOf(v) === i).join(" ").slice(0, 900)]); return link(q); }; });
await p.evaluate(() => { const S = window.__game.scene, t = S.textures.find((x) => x.name === "streetMirror"); window.__m = {}; if (!t) return; const f = t.getCustomRenderList; t.getCustomRenderList = (l, a, n) => { const o = f(l, a, n); const by = {}; for (const m of o) { const k = m.name.replace(/[-_ .]?[0-9][^ ]*/g, "").slice(0, 18); by[k] = (by[k] ?? 0) + 1; } window.__m[l] = o.length + ": " + Object.entries(by).sort((x, y) => y[1] - x[1]).map((e) => e.join(" ")).join(", "); return o; }; });
const c = await p.context().newCDPSession(p); await c.send("Profiler.enable"); await c.send("Profiler.setSamplingInterval", { interval: 500 });
for (const [name, keys, secs] of [["standing", [], 6], ["moving", ["KeyW"], 8], ["racing", ["ShiftLeft", "KeyW"], 6]]) {
  for (const k of keys) await p.keyboard.down(k);
  await p.evaluate(() => { const G = window.__game, f = (window.__w = []); let a = 0; const e = G.engine; e.onBeginFrameObservable.clear(); e.onEndFrameObservable.clear(); e.onBeginFrameObservable.add(() => { a = performance.now(); }); e.onEndFrameObservable.add(() => f.push(performance.now() - a)); });
  await c.send("Profiler.start"); await p.waitForTimeout(secs * 1000); const { profile } = await c.send("Profiler.stop"); writeFileSync(out.replace(".png", `_${name}.cpuprofile`), JSON.stringify(profile));
  for (const k of keys) await p.keyboard.up(k);
  const w = (await p.evaluate(() => window.__w)).sort((x, y) => x - y), N = w.length; writeFileSync(out.replace(".png", `_${name}.frames`), String(N));
  const by = new Map(profile.nodes.map((n) => [n.id, n])), self = new Map(); profile.samples.forEach((s, i) => self.set(s, (self.get(s) ?? 0) + profile.timeDeltas[i] / 1000));
  const F = new Map(), T = new Map(), key = (n) => `${n.callFrame.functionName || "(anon)"} ${n.callFrame.url.split("/").pop()}:${n.callFrame.lineNumber + 1}`;
  const up = new Map(); for (const n of profile.nodes) for (const k of n.children ?? []) up.set(k, n.id);
  for (const [id, t] of self) { F.set(key(by.get(id)), (F.get(key(by.get(id))) ?? 0) + t); const seen = new Set(); for (let q = id; q !== undefined; q = up.get(q)) { const k = key(by.get(q)); if (!seen.has(k)) { seen.add(k); T.set(k, (T.get(k) ?? 0) + t); } } }
  const list = (m, n) => [...m].sort((a, b) => b[1] - a[1]).slice(0, n).map(([k, t]) => `  ${(t / N).toFixed(2)} ${k}`).join("\n");
  console.log(`=== ${name}: ${N} frames, own work median ${w[N >> 1].toFixed(1)} 95% ${w[Math.floor(N * 0.95)].toFixed(1)} most ${w[N - 1].toFixed(1)} ms\nself, ms per frame\n${list(F, 40)}\ntotal\n${list(T, 70)}`);
}
console.log("mirror, meshes per face", JSON.stringify(await p.evaluate(() => window.__m), null, 1)); const P = await p.evaluate(() => window.__p); console.log(`=== ${P.length} programs made after the start`); for (const q of P) console.log(q.join(" | "));
await p.waitForTimeout(3000); await p.screenshot({ path: out.replace(".png", "_after.png") });
await b.close();
