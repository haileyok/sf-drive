#!/usr/bin/env node
// Looks at the landmarks in the game (docs/LANDMARKS.md), through tools/gpu.sh:
//   node tools/landmarks.mjs --url http://127.0.0.1:5331/ --out <folder> [--extra "&noubo"] [--shots "name:query;..."]
//     [--same "name:query"]        the same view once with the near and once with the middle form, and how far the two pictures are apart
//     [--drive "name,name"]        drives toward each of them from 1100 m at 25 m/s: a frame in which none of its forms shows, and what a frame costs when a form arrives
//     [--shade "name:query;..."]   what the middle form costs in the shadow maps: time on the card for the four maps with and without it, in turns
//     [--time "name:query;..."]    the same for the whole building: all its forms shown and hidden
//     [--load "query"]             which landmark files come before the first picture, and which until everything is there
import { mkdirSync } from "node:fs";
import { parseArgs } from "node:util";
import { chromium } from "playwright-core";

const S = (d = "") => ({ type: "string", default: d });
const { values: a } = parseArgs({ options: { url: S("http://127.0.0.1:5173/"), out: S("."), extra: S(), shots: S(), same: S(), drive: S(), shade: S(), time: S(), load: S(), size: S("1600x900") } });
if (!process.env.GPU_JOB) { console.error("run this through tools/gpu.sh: one GPU job at a time"); process.exit(2); }
const [width, height] = a.size.split("x").map(Number);
mkdirSync(a.out, { recursive: true });
const browser = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=vulkan", "--enable-angle-features=preferDeviceLocalMemoryHostVisible", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu", "--disable-gpu-vsync", "--disable-frame-rate-limit"] });
const split = (s) => [s.slice(0, s.indexOf(":")), s.slice(s.indexOf(":") + 1)];
let bad = 0;
try {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  const said = new Set();
  page.on("console", (m) => { const t = m.text().slice(0, 500); if (["error", "warning"].includes(m.type()) && page.url() !== "about:blank" && !t.includes("ReadPixels") && !said.has(t)) { said.add(t); if (m.type() === "error") bad++; console.log(`[${m.type()}]`, t); } });
  page.on("response", (r) => { if (r.status() >= 400 && r.url().includes("/assets/landmarks/") && !said.has(r.url())) { said.add(r.url()); console.log(r.status(), r.url()); } });
  page.on("pageerror", (e) => { bad++; console.log("[pageerror]", e.stack ?? e.message); });
  await page.evaluate(async () => { document.createElement("canvas").getContext("webgl2")?.clear(16384); for (let i = 0; i < 30; i++) await new Promise((r) => requestAnimationFrame(r)); });
  const shots = a.shots ? a.shots.split(";").map(split) : [], first = shots[0] ?? (a.same && split(a.same)) ?? (a.shade && split(a.shade)) ?? (a.time && split(a.time)) ?? null;
  let open = false;
  const go = async (q) => {
    if (open) await page.evaluate((s) => window.__goto(s), q);
    else await page.goto(`${a.url}?${q}${a.extra}`, { waitUntil: "domcontentloaded" });
    open = true;
    await page.waitForFunction(() => window.__ready === true, undefined, { timeout: 240000, polling: 100 });
    await page.waitForTimeout(3000);
  };
  const snap = async (name) => { const path = `${a.out}/${name}.png`; await page.screenshot({ path, timeout: 60000 }); console.log(path, await page.evaluate(() => JSON.stringify((({ draws, tris, msMedian, mb, errors }) => ({ draws, tris, msMedian, mb, errors }))(window.__stats)))); return path; };
  if (a.load) {
    const got = [], all = [];
    const listen = (r) => { if (/^https?:/.test(r.url())) r.body().then((b) => { all.push(b.length); if (r.url().includes("/assets/landmarks/")) got.push([r.url().split("/assets/landmarks/")[1].split("?")[0], b.length]); }, () => {}); };
    page.on("response", listen);
    const tell = (when) => console.log(`${when}: ${got.length} landmark files, ${(got.reduce((s, g) => s + g[1], 0) / 1e6).toFixed(2)} MB of ${(all.reduce((s, g) => s + g, 0) / 1e6).toFixed(1)}; near and middle forms: ${got.filter((g) => /_(near|mid)\.glb$/.test(g[0])).map((g) => g[0]).join(", ") || "none"}`);
    await page.goto(`${a.url}?${a.load}${a.extra}`, { waitUntil: "domcontentloaded" });
    open = true;
    await page.waitForFunction(() => window.__street !== undefined, undefined, { timeout: 240000, polling: 20 });
    tell("before the first picture");
    await page.waitForFunction(() => window.__ready === true, undefined, { timeout: 240000, polling: 100 });
    tell("until all is there");
    const big = [...got].sort((x, y) => y[1] - x[1]).slice(0, 12);
    console.log("the largest:", big.map(([n, s]) => `${n} ${(s / 1e3).toFixed(0)}`).join(", "));
    page.off("response", listen);
  }
  const forms = (name) => page.evaluate((n) => __game.scene.meshes.filter((m) => m.name.startsWith(n + ".") || m.name.startsWith(n + "_")).map((m) => `${m.name.replace(/_primitive\d+/, "")} ${m.isEnabled() && m.layerMask ? "seen" : "hidden"}`).filter((v, i, l) => l.indexOf(v) === i).concat((({ names, seen }) => `hull ${seen[names.indexOf(n)] ? "seen" : "hidden"}`)(__game.scene.getMeshByName("landmark hulls").metadata)).join(", "), name);
  for (const [name, q] of shots) { await go(q); await snap(name); }
  if (a.same) {
    const [name, q] = split(a.same);
    await go(q);
    console.log("forms:", await forms(name));
    await snap(`${name}_near`);
    await page.evaluate((n) => { for (const m of __game.scene.meshes) if (m.name.startsWith(n + ".l0")) m.setEnabled(false); else if (m.name.startsWith(n + ".mid")) m.layerMask = 0x0fffffff; }, name);
    await page.waitForTimeout(600);
    console.log("forms:", await forms(name));
    await snap(`${name}_middle`);
  }
  for (const [kind, list] of [["shade", a.shade], ["time", a.time]]) for (const [name, q] of list ? list.split(";").map(split) : []) {
    await go(q);
    const r = await page.evaluate(async ([n, kind]) => {
      const { scene } = __game, engine = scene.getEngine(), gl = engine._gl, ext = gl.getExtension("EXT_disjoint_timer_query_webgl2");
      const all = scene.meshes.filter((m) => m.name.startsWith(n + ".") && (kind === "time" ? m.isEnabled() : m.name.startsWith(n + ".mid") || m.name.startsWith(n + ".l0") && !m.layerMask)), t = { on: [], off: [] };
      const wait = [];
      let open = null, since = 0;
      let b, e;
      const samples = [], each = [[], [], [], []], maps = { on: [[], [], [], []], off: [[], [], [], []] };
      let map = null;
      if (ext && kind === "shade") {  // a query round each of the four shadow maps, the four added up per frame
        map = scene.lights.flatMap((l) => [...(l.getShadowGenerators?.()?.values() ?? [])]).map((g) => g.getShadowMap()).find(Boolean);
        if (!map) throw new Error("no shadow map found");
        // the far maps are drawn every second and every fourth frame (sunShadow.ts): each is timed by itself, and counts as often as it is drawn
        let layer = 0;
        const settle = () => { while (wait.length && gl.getQueryParameter(wait[0].q, gl.QUERY_RESULT_AVAILABLE)) { const f = wait.shift(); if (f.at === since && !gl.getParameter(ext.GPU_DISJOINT_EXT)) each[f.layer].push(gl.getQueryParameter(f.q, gl.QUERY_RESULT) / 1e6); gl.deleteQuery(f.q); } };
        b = map.onBeforeRenderObservable.add((l) => { settle(); if (open || wait.length > 40) return; layer = l; open = gl.createQuery(); gl.beginQuery(ext.TIME_ELAPSED_EXT, open); });
        e = map.onAfterRenderObservable.add(() => { if (!open) return; gl.endQuery(ext.TIME_ELAPSED_EXT); wait.push({ q: open, layer, at: since }); open = null; });
      } else if (ext) {
        b = engine.onBeginFrameObservable.add(() => { if (open || wait.length > 12) return; open = gl.createQuery(); gl.beginQuery(ext.TIME_ELAPSED_EXT, open); }, undefined, true);
        e = engine.onEndFrameObservable.add(() => {
          if (open) { gl.endQuery(ext.TIME_ELAPSED_EXT); wait.push([open, since]); open = null; }
          while (wait.length && gl.getQueryParameter(wait[0][0], gl.QUERY_RESULT_AVAILABLE)) { const [k, at] = wait.shift(); if (at === since && !gl.getParameter(ext.GPU_DISJOINT_EXT)) samples.push(gl.getQueryParameter(k, gl.QUERY_RESULT) / 1e6); gl.deleteQuery(k); }
        });
      }
      const middle = (l) => l.sort((x, y) => x - y)[l.length >> 1];
      const run = async (ms) => { since++; samples.length = 0; for (const l of each) l.length = 0; let k = 0; const t0 = performance.now(); while (performance.now() - t0 < ms) { await new Promise((r) => requestAnimationFrame(r)); k++; } if (map) {
          if (each.some((l) => !l.length)) throw new Error(`no times for all four maps: ${each.map((l) => l.length)}`);
          const most = Math.max(...each.map((l) => l.length));
          return each.reduce((s, l) => s + middle(l) * l.length / most, 0);
        }
        return samples.length ? middle(samples) : (performance.now() - t0) / k; };
      await run(1500);
      for (let i = 0; i < 14; i++) {
        const on = i % 2 === 0;
        for (const m of all) m.setEnabled(on);
        await run(250);
        t[on ? "on" : "off"].push(await run(700));
        each.forEach((l, k) => { if (l.length) maps[on ? "on" : "off"][k].push(middle(l)); });
      }
      for (const m of all) m.setEnabled(true);
      if (open) gl.endQuery(ext.TIME_ELAPSED_EXT);
      (map?.onBeforeRenderObservable ?? engine.onBeginFrameObservable).remove(b ?? null); (map?.onAfterRenderObservable ?? engine.onEndFrameObservable).remove(e ?? null);
      const mean = (l) => l.reduce((x, y) => x + y) / l.length, d = t.on.map((v, i) => v - t.off[i]).sort((x, y) => x - y), mid = d.slice(2, -2);
      return { meshes: all.map((m) => m.name.replace(/_primitive\d+/, "")).filter((v, i, l) => l.indexOf(v) === i).join("+"), clock: ext ? "card" : "frame", on: mean(t.on), off: mean(t.off), difference: mean(mid), spread: Math.sqrt(mean(mid.map((v) => (v - mean(mid)) ** 2)) / mid.length), ...(maps.on[0].length && { each: maps.on.map((l, k) => middle(l) - middle(maps.off[k])) }) };
    }, [name, kind]);
    console.log(`${kind === "time" ? "all of " + name : `shadow of ${name}'s middle form`}: ${JSON.stringify(r, (_, v) => (typeof v === "number" ? +v.toFixed(3) : v))} ms per frame`);
  }
  for (const name of a.drive ? a.drive.split(",") : []) {
    const all = (await (await fetch(`${a.url}assets/landmarks/manifest.json`)).json()).kinds, m = all[name], start = Math.max(...m.forms.map((f) => f.to)) + 350;
    await go(`t=15&x=${(m.x + start * 0.8).toFixed(1)}&z=${(m.z + start * 0.6).toFixed(1)}&yaw=233&hud=0`);
    // every landmark is watched on the way, not only the one ahead
    const r = await page.evaluate(async ([kinds, X, Z, top, start]) => {
      const { camera, scene, heights } = __game, W = Object.fromEntries(kinds.map((n) => [n, { was: "", holes: 0, both: 0, log: [] }]));
      const of = new Map(), kindOf = (m) => { if (!of.has(m)) of.set(m, kinds.find((n) => m.name.startsWith(n + ".") || m.name.startsWith(n.replace("_pyramid", "") + ".")) ?? null); return of.get(m); };
      let last = performance.now(), d = start, dt = [], hit = [], count = -1;
      while (d > 60) {
        await new Promise((r) => requestAnimationFrame(r));
        const now = performance.now(), ms = now - last; last = now; dt.push(ms);
        d -= 0.025 * Math.min(ms, 50);
        const x = X + 0.8 * d, z = Z + 0.6 * d;
        camera.position.set(x, heights.walkAt(x, z) + 14, z);
        camera.yaw = Math.atan2(X - x, Z - z); camera.pitch = -Math.atan2(top * 0.45, d);
        const seen = {}, hulls = scene.getMeshByName("landmark hulls").metadata; let n = 0;
        hulls.names.forEach((k, i) => { if (hulls.seen[i]) (seen[k] ??= new Set()).add("hull"); });
        for (const q of scene.meshes) { const k = kindOf(q); if (!k) continue; n++; if (q.isEnabled() && q.layerMask) (seen[k] ??= new Set()).add(q.name.replace(/^.*?\.(\w+?)(_primitive\d+)?$/, "$1")); }
        let changed = n !== count; count = n;
        for (const k of kinds) {
          const w = W[k], v = [...(seen[k] ?? [])].join("+");
          if (!v) w.holes++;
          if (v.includes("+")) w.both++;
          if (v !== w.was) { w.log.push(`${Math.round(d)} m: ${v || "NOTHING"}`); w.was = v; changed = true; }
        }
        if (changed && dt.length > 5) hit.push(dt.length);
      }
      const s = [...dt].sort((p, q) => p - q), at = (q) => s[Math.floor(s.length * q)];
      return { W, frames: dt.length, median: at(0.5), p99: at(0.99), worst: s.at(-1), whenFormsChange: hit.map((i) => Math.max(...dt.slice(Math.max(0, i - 2), i + 4))) };
    }, [Object.keys(all), m.x, m.z, m.max[1], start]);
    const { W: seen, ...rest } = r;
    console.log(`toward ${name} from ${start} m:`, JSON.stringify(rest, (_, v) => (typeof v === "number" ? +v.toFixed(1) : v)));
    for (const [k, w] of Object.entries(seen)) { if (w.log.length > 1 || w.holes || w.both) console.log(`   ${k}: ${w.log.join(", ")}; frames without a form ${w.holes}, with two ${w.both}`); if (w.holes || w.both) bad++; }
  }
} catch (e) { bad++; console.log("[failed]", e.message); } finally { await browser.close(); }
process.exit(bad ? 1 : 0);
