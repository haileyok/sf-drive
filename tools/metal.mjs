// metal.mjs <repo> <url base> [query]: what our writes into buffers would cost on a Mac (ANGLE's Metal side: BufferMtl.mm), counted while flying down a street at 25 m/s.
// A part written into a buffer that has been drawn from: a new buffer of the whole size and a copy of all the rest. An index buffer written to in that way: the next draw waits for the card, then
// goes through the whole list. bufferData: fresh memory, no copy, no waiting; an index list is gone through once. copyBufferSubData: exactly those bytes, by the card itself, no waiting, but into an index
// buffer the same wait as above; the buffer it comes from is in use for some frames.
import { createRequire } from "node:module"; if (!process.env.GPU_JOB) process.exit(2);
const [repo, base, extra = ""] = process.argv.slice(2), { chromium } = createRequire(repo + "/package.json")("playwright-core");
const b = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=vulkan", "--enable-angle-features=preferDeviceLocalMemoryHostVisible", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu"] });
const w0 = await b.newPage(); await w0.goto("data:text/html,<canvas id=c></canvas><script>const g=c.getContext('webgl2');g.clear(16384)</script>"); await w0.waitForTimeout(1500); await w0.close();
setTimeout(() => { console.log("too long"); process.exit(3); }, 600000);
const p = await (await b.newContext({ viewport: { width: 1165, height: 721 } })).newPage(); p.on("pageerror", (e) => console.log("[pageerror]", String(e.message).slice(0, 200)));
await p.route(/\/report$/, (r) => r.fulfill({ status: 204 }));
await p.addInitScript(() => {
  const G = WebGL2RenderingContext.prototype, M = (window.__metal = { on: false, frame: 0, rows: {}, frames: [], now: null }), info = new WeakMap(), bound = new Map(), of = new WeakMap(); let vao = null;
  const I = 34963, get = (b) => { let i = info.get(b); if (!i) info.set(b, (i = { size: 0, index: false, drawn: -99, dirty: false, waits: false, born: M.frame, who: "" })); return i; };
  const who = () => (new Error().stack ?? "").split("\n").slice(3, 9).map((l) => l.match(/at (?:Object\.|async )?([\w.$<>]+)/)?.[1]).filter((x) => x && !/^(apply|G\.|get|who|note)/.test(x)).slice(0, 3).join(" < ");
  const wrap = (n, f) => { const o = G[n]; G[n] = function (...a) { f.call(this, a); return o.apply(this, a); }; };
  wrap("bindVertexArray", (a) => { vao = a[0]; });
  wrap("bindBuffer", (a) => { bound.set(a[0], a[1]); if (a[0] === I && a[1]) { get(a[1]).index = true; if (vao) of.set(vao, a[1]); } });
  const row = (k) => (M.rows[k] ??= { n: 0, sent: 0, copied: 0, waits: 0, scanned: 0, most: 0 });
  wrap("bufferData", (a) => { const b = bound.get(a[0]); if (!b) return; const i = get(b); i.size = typeof a[1] === "number" ? a[1] : a[1]?.byteLength ?? 0; i.drawn = -99; i.dirty = i.index; i.waits = false; });
  wrap("bufferSubData", (a) => {
    const b = bound.get(a[0]); if (!b) return; const i = get(b), bytes = a[4] ? a[4] * a[2].BYTES_PER_ELEMENT : a[2].byteLength, used = i.read !== undefined ? M.frame - i.read < 6 : i.drawn > -50 || (!i.index && M.frame - i.born > 3 && i.size > 0);
    if (M.on) { const r = row(`${i.index ? "INDEX " : "vertex"} ${(i.size / 1e6).toFixed(1).padStart(6)} MB  ${who()}`); r.n++; r.sent += bytes; if (used) { r.copied += i.size; M.now.copied += i.size; } r.most = Math.max(r.most, bytes); }
    if (i.index) { i.dirty = true; if (used) i.waits = true; }
  });
  wrap("copyBufferSubData", (a) => {
    const from = bound.get(a[0]), to = bound.get(a[1]); if (!from || !to) return; const j = get(to); get(from).read = M.frame; if (j.index) j.dirty = j.waits = true;
    if (M.on) { const r = row(`copied by the card itself into ${j.index ? "INDEX " : "vertex"} ${(j.size / 1e6).toFixed(1).padStart(6)} MB  ${who()}`); r.n++; r.sent += a[4]; M.now.exact += a[4]; }
  });
  const drawn = () => { const b = vao ? of.get(vao) : bound.get(I); if (!b) return; const i = get(b); i.drawn = M.frame; if (i.dirty) { if (M.on) { const r = row(`list gone through ${(i.size / 1e6).toFixed(1).padStart(6)} MB`); r.n++; r.scanned += i.size; if (i.waits) { r.waits++; M.now.waits++; } M.now.scanned += i.size; } i.dirty = i.waits = false; } };
  for (const n of ["drawElements", "drawElementsInstanced"]) wrap(n, drawn);
  const ext = G.getExtension; G.getExtension = function (n) { const e = ext.call(this, n); if (n === "WEBGL_multi_draw" && e && !e.__m) { e.__m = 1; for (const k of ["multiDrawElementsWEBGL", "multiDrawElementsInstancedWEBGL"]) { const o = e[k]; e[k] = function (...a) { drawn(); return o.apply(e, a); }; } } return e; };
});
await p.goto(`${base}?noubo&nohold&girl=0&walk&t=13&share=0.65&x=-1503&z=-240&yaw=80&h=2${extra ? "&" + extra : ""}`, { waitUntil: "commit" }); await p.waitForFunction(() => window.__ready === true, null, { timeout: 400000, polling: 500 }); await p.waitForTimeout(4000);
console.log(await p.evaluate(async () => {
  const M = __metal, g = __game, c = g.camera, V = 25, a = (80 * Math.PI) / 180, t0 = performance.now(), from = [c.position.x, c.position.z]; M.on = true;
  await new Promise((go) => { const t = () => { const s = (performance.now() - t0) / 1000; if (M.now) M.frames.push(M.now); M.now = { copied: 0, waits: 0, scanned: 0, exact: 0 }; M.frame++; if (s > 40) { M.on = false; return go(); }
    const x = from[0] + Math.sin(a) * V * s, z = from[1] + Math.cos(a) * V * s; c.position.set(x, g.heights.at(x, z) + 2, z); requestAnimationFrame(t); }; M.now = { copied: 0, waits: 0, scanned: 0, exact: 0 }; requestAnimationFrame(t); });
  const F = M.frames, mb = (n) => (n / 1e6).toFixed(0), out = [`${F.length} frames, 1000 m`, `frames in which a Mac waits for the card: ${F.filter((f) => f.waits).length}`, `frames with more than 100 MB copied: ${F.filter((f) => f.copied > 1e8).length}, most ${mb(Math.max(...F.map((f) => f.copied)))} MB, all ${mb(F.reduce((s, f) => s + f.copied, 0))} MB`, `copied exactly, by the card itself: all ${mb(F.reduce((s, f) => s + f.exact, 0))} MB, most in one frame ${mb(Math.max(...F.map((f) => f.exact)))} MB`, `lists gone through: all ${mb(F.reduce((s, f) => s + f.scanned, 0))} MB, most in one frame ${mb(Math.max(...F.map((f) => f.scanned)))} MB`];
  for (const [k, r] of Object.entries(M.rows).sort((x, y) => y[1].copied + y[1].scanned - x[1].copied - x[1].scanned).slice(0, 24)) out.push(`${String(r.n).padStart(6)} x ${k}: sent ${(r.sent / 1e6).toFixed(1)} MB, copied ${mb(r.copied)} MB, waits ${r.waits}, gone through ${mb(r.scanned)} MB`);
  return out.join("\n");
}));
await b.close(); process.exit(0);
