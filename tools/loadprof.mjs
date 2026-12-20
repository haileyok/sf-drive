// loadprof.mjs <repo> <out> <url> [jit]: what the page's own thread does until the city is there, in a browser without compiler and WebAssembly; the steps on the loading screen with their times; what the workers do
import { createRequire } from "node:module"; import { writeFileSync } from "node:fs";
const [repo, out, url, jit] = process.argv.slice(2); if (!process.env.GPU_JOB) process.exit(2);
const { chromium } = createRequire(repo + "/package.json")("playwright-core");
const b = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=vulkan", "--enable-angle-features=preferDeviceLocalMemoryHostVisible", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu", "--disable-gpu-vsync", "--disable-frame-rate-limit", ...(jit ? [] : ["--js-flags=--jitless"])] });
const p = await b.newPage({ viewport: { width: 1920, height: 1080 } });
p.on("pageerror", (e) => console.log("[pageerror]", String(e.stack ?? e.message).slice(0, 400)));
const c = await p.context().newCDPSession(p); await c.send("Profiler.enable"); await c.send("Profiler.setSamplingInterval", { interval: 1000 });
const W = []; p.on("worker", (w) => W.push(w.url().split("/").pop()));
await p.goto("about:blank"); const t0 = Date.now();
await p.addInitScript(() => { window.__steps = []; let last = ""; const f = () => { const t = [...document.querySelectorAll("#screen, #loading, .screen, [id*=load]")].map((e) => e.innerText).join(" ").replace(/\s+/g, " ").slice(0, 140); const k = t.replace(/[0-9.,%]+/g, "#"); if (k !== last) { last = k; window.__steps.push([Math.round(performance.now()), t]); } if (document.getElementById("load")?.classList.contains("gone")) window.__gone ??= performance.now(); if (!window.__ready || !window.__gone) setTimeout(f, 50); }; addEventListener("DOMContentLoaded", f); });
await p.goto(url, { waitUntil: "commit" }); await c.send("Profiler.start");
await p.waitForFunction(() => window.__ready === true, null, { timeout: 280000, polling: 200 });
const { profile } = await c.send("Profiler.stop"); console.log("ready after", ((Date.now() - t0) / 1000).toFixed(1), "s; the street could be seen after", await p.evaluate(() => (window.__gone / 1000).toFixed(1) + " s"), "; workers", W.join(" "));
writeFileSync(out + ".cpuprofile", JSON.stringify(profile)); writeFileSync(out + ".frames", "1000"); // under.mjs then says seconds
const by = new Map(profile.nodes.map((n) => [n.id, n])), self = new Map(), secs = []; let t = 0;
profile.samples.forEach((s, i) => { const d = profile.timeDeltas[i] / 1000; t += d; self.set(s, (self.get(s) ?? 0) + d); const n = by.get(s).callFrame.functionName, k = Math.floor(t / 2000); secs[k] ??= [0, 0]; secs[k][n === "(idle)" ? 1 : 0] += d; });
console.log("busy per 2 s (%):", secs.map((x) => Math.round((100 * x[0]) / (x[0] + x[1]))).join(" "));
const F = new Map(), T = new Map(), key = (n) => `${n.callFrame.functionName || "(anon)"}:${n.callFrame.lineNumber + 1}`, up = new Map(); for (const n of profile.nodes) for (const k of n.children ?? []) up.set(k, n.id);
for (const [id, d] of self) { F.set(key(by.get(id)), (F.get(key(by.get(id))) ?? 0) + d); const seen = new Set(); for (let q = id; q !== undefined; q = up.get(q)) { const k = key(by.get(q)); if (!seen.has(k)) { seen.add(k); T.set(k, (T.get(k) ?? 0) + d); } } }
const list = (m) => [...m].sort((x, y) => y[1] - x[1]).slice(0, 60).map(([k, d]) => (d / 1000).toFixed(2) + " " + k), A = list(F), B = list(T); console.log("seconds, self | total"); for (let i = 0; i < 60; i++) console.log("  " + (A[i] ?? "").padEnd(56), B[i] ?? "");
for (const s of await p.evaluate(() => window.__steps)) console.log((s[0] / 1000).toFixed(1).padStart(6), s[1]);
console.log("done at (s):", (await p.evaluate(() => performance.getEntriesByType("mark").map((m) => `${m.name} ${(m.startTime / 1000).toFixed(1)}`))).join(", ")); console.log("slowest files:"); for (const r of await p.evaluate(() => performance.getEntriesByType("resource").map((r) => [Math.round(r.startTime), Math.round(r.responseEnd), Math.round(r.encodedBodySize / 1e4) / 100, r.name.split("/").slice(3).join("/")]).sort((x, y) => y[2] - x[2]).slice(0, 25))) console.log(" ", r.join("  "));
await b.close();
