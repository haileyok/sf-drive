// jitless.mjs <repo> <out.png> <url> [jit]: a page in a browser without just-in-time compiler and WebAssembly, as on the player's Mac: troubles, picture, own work per frame standing and moving, and where it goes
import { createRequire } from "node:module"; import { writeFileSync } from "node:fs";
const [repo, out, url, jit] = process.argv.slice(2); if (!process.env.GPU_JOB) process.exit(2);
const { chromium } = createRequire(repo + "/package.json")("playwright-core");
const b = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=vulkan", "--enable-angle-features=preferDeviceLocalMemoryHostVisible", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu", "--disable-gpu-vsync", "--disable-frame-rate-limit", ...(jit ? [] : ["--js-flags=--jitless"])] });
const p = await b.newPage({ viewport: { width: +(process.env.WIDE ?? 1920), height: +(process.env.HIGH ?? 1080) } });
p.on("pageerror", (e) => console.log("[pageerror]", String(e.stack ?? e.message).slice(0, 400)));
p.on("console", (m) => { if (m.type() === "error" && !/404/.test(m.text())) console.log("[error]", m.text().slice(0, 300)); });
// every program with its settings; one made after the start is compared with the nearest one that was there before
await p.addInitScript(() => { const P = WebGL2RenderingContext.prototype, link = P.linkProgram; window.__p = []; P.linkProgram = function (q) { const s = (this.getAttachedShaders(q) ?? []).map((x) => this.getShaderSource(x) ?? ""); window.__p.push([Math.round(performance.now()), /SHADER_NAME ([^\n]*)/.exec(s[1] ?? "")?.[1] ?? "", [...new Set([...s.join("\n").matchAll(/^#define ([A-Za-z_0-9]+(?: [^\n]*)?)$/gm)].map((m) => m[1].replace(/ 1?$/, "").trim()))], s.join("").length]); return link.call(this, q); }; });
// While it measures, the page's clock goes on by 1/60 s with every frame, however long that took: whoever drives covers as much ground per frame as on the player's Mac. STEP=0: real time
const STEP = +(process.env.STEP ?? 16.7);
await p.addInitScript(() => { const real = (window.__real = performance.now.bind(performance)), raf = window.requestAnimationFrame.bind(window); let on = 0, base = 0, n = 0, begin = 0, last = -1;
  performance.now = () => (on ? base + n * on + Math.min(on * 0.98, real() - begin) : real());
  window.requestAnimationFrame = (f) => raf((t) => { if (on && t !== last) { last = t; n++; begin = real(); } f(on ? base + n * on : t); });
  window.__step = (ms) => { base = performance.now(); n = 0; begin = real(); on = ms; }; window.__frames = () => n; });
const t0 = Date.now(); await p.goto(url, { waitUntil: "commit" });
await p.waitForTimeout(4000); await p.waitForFunction(() => window.__ready === true, null, { timeout: 280000 });
console.log("WebAssembly", await p.evaluate(() => typeof WebAssembly), "ready after", ((Date.now() - t0) / 1000).toFixed(1), "s"); await p.waitForTimeout(3000);
await p.screenshot({ path: out });
console.log("census", JSON.stringify(await p.evaluate(() => { const S = window.__game.scene ?? window.__game.engine.scenes[0], by = {}; let on = 0; const A = new Set(S.getActiveMeshes().data.slice(0, S.getActiveMeshes().length)); const key = (m) => m.name.replace(/[-_ .]?[0-9][^ ]*/g, "").slice(0, 18); for (const m of S.meshes) { if (m.isEnabled()) on++; const e = (by[key(m)] ??= [0, 0, 0]); e[0]++; if (m.isEnabled()) e[1]++; if (A.has(m)) e[2]++; } return { meshes: S.meshes.length, on, active: A.size, lights: S.lights.length, top: Object.entries(by).sort((a, b) => b[1][1] - a[1][1]).slice(0, 40).map(([k, v]) => k + " " + v.join("/")).join("; ") }; })));
const before = await p.evaluate(() => window.__p.length);
await p.evaluate(() => { const S = window.__game.scene, t = S.textures.find((x) => x.name === "streetMirror"); window.__m = {}; if (!t) return; const f = t.getCustomRenderList; t.getCustomRenderList = (l, a, n) => { const o = f(l, a, n); const by = {}; for (const m of o) { const k = m.name.replace(/[-_ .]?[0-9][^ ]*/g, "").slice(0, 18); by[k] = (by[k] ?? 0) + 1; } window.__m[l] = o.length + ": " + Object.entries(by).sort((x, y) => y[1] - x[1]).map((e) => e.join(" ")).join(", "); return o; }; });
if (STEP) await p.evaluate((s) => window.__step(s), STEP);
const c = await p.context().newCDPSession(p); await c.send("Profiler.enable"); await c.send("Profiler.setSamplingInterval", { interval: 500 });
for (const [name, keys, secs] of [["standing", [], 6], ["moving", ["KeyW"], 8], ["racing", ["ShiftLeft", "KeyW"], 6]]) {
  for (const k of keys) await p.keyboard.down(k);
  await p.evaluate(() => { const G = window.__game, f = (window.__w = []); let a = 0; const e = G.engine; e.onBeginFrameObservable.clear(); e.onEndFrameObservable.clear(); e.onBeginFrameObservable.add(() => { a = window.__real(); }); // a fixed task beside every frame: how fast this processor is just now, with whatever else runs on it
    const A = (window.__fixed ??= Array.from({ length: 6000 }, (_, i) => ({ x: i * 0.7, y: i % 97, n: (i * 2971) % 6000, m: new Float32Array(4) }))), R = (window.__r = []);
    e.onEndFrameObservable.add(() => { const t = window.__real(); f.push(t - a); let o = A[0], s = 0; for (let i = 0; i < 6000; i++) { s += Math.sqrt(o.x * o.x + o.y); o.m[i & 3] = s; o = A[(o.n + i) % 6000]; } window.__s = s; R.push(window.__real() - t); }); });
  await c.send("Profiler.start"); if (STEP) await p.waitForFunction((n) => window.__w.length >= n, Math.round((secs * 1000) / STEP), { timeout: 200000 }); else await p.waitForTimeout(secs * 1000); const { profile } = await c.send("Profiler.stop"); writeFileSync(out.replace(".png", `_${name}.cpuprofile`), JSON.stringify(profile));
  for (const k of keys) await p.keyboard.up(k);
  const w = (await p.evaluate(() => window.__w)).sort((x, y) => x - y), N = w.length; writeFileSync(out.replace(".png", `_${name}.frames`), String(N));
  const r = (await p.evaluate(() => window.__r)).sort((x, y) => x - y), fixed = r[r.length >> 1];
  const by = new Map(profile.nodes.map((n) => [n.id, n])), self = new Map(); profile.samples.forEach((s, i) => self.set(s, (self.get(s) ?? 0) + profile.timeDeltas[i] / 1000));
  const F = new Map(), T = new Map(), key = (n) => `${n.callFrame.functionName || "(anon)"} ${n.callFrame.url.split("/").pop()}:${n.callFrame.lineNumber + 1}`;
  const up = new Map(); for (const n of profile.nodes) for (const k of n.children ?? []) up.set(k, n.id);
  for (const [id, t] of self) { F.set(key(by.get(id)), (F.get(key(by.get(id))) ?? 0) + t); const seen = new Set(); for (let q = id; q !== undefined; q = up.get(q)) { const k = key(by.get(q)); if (!seen.has(k)) { seen.add(k); T.set(k, (T.get(k) ?? 0) + t); } } }
  const list = (m, n) => [...m].sort((a, b) => b[1] - a[1]).slice(0, n).map(([k, t]) => `  ${(t / N).toFixed(2)} ${k}`).join("\n");
  console.log(`=== ${name}: ${N} frames, own work median ${w[N >> 1].toFixed(1)} (mean ${(w.reduce((a, b) => a + b, 0) / N).toFixed(1)}) 95% ${w[Math.floor(N * 0.95)].toFixed(1)} most ${w[N - 1].toFixed(1)} ms; the fixed task ${fixed.toFixed(2)} ms, so ${(w[N >> 1] / fixed).toFixed(2)} of it\nself, ms per frame\n${list(F, 40)}\ntotal\n${list(T, 70)}`);
}
console.log("mirror, meshes per face", JSON.stringify(await p.evaluate(() => window.__m), null, 1)); const all = await p.evaluate(() => window.__p), P = all.slice(before); console.log(`=== ${P.length} programs made after the start`);
for (const [ms, name, d, n] of P) {
  const near = all.slice(0, before).filter((q) => q[1] === name).map((q) => ({ q, less: q[2].filter((x) => !d.includes(x)), more: d.filter((x) => !q[2].includes(x)) })).sort((a, b) => a.less.length + a.more.length - b.less.length - b.more.length)[0];
  console.log(ms, name, near ? `| more: ${near.more.join(", ")} | less: ${near.less.join(", ")} | letters ${n} and ${near.q[3]}` : `| none like it before: ${d.join(" ").slice(0, 900)}`);
}
await p.waitForTimeout(3000); await p.screenshot({ path: out.replace(".png", "_after.png") });
await b.close();
