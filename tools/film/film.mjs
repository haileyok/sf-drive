// film.mjs <repo> <out folder> <base url> <scenes.mjs> [--stills] [scene ...]: records scenes frame by frame at an even 60 a second, however long each takes. The page's clock is ours while a scene runs.
import { createRequire } from "node:module"; import { createServer } from "node:http"; import { spawn } from "node:child_process"; import { mkdirSync, writeFileSync } from "node:fs"; import { resolve } from "node:path";
const [repo, out, url, file, ...rest] = process.argv.slice(2); if (!process.env.GPU_JOB) process.exit(2);
const stills = rest.includes("--stills"), only = rest.filter((r) => r !== "--stills"), { SCENES } = await import(resolve(file)); mkdirSync(out, { recursive: true });
const { chromium } = createRequire(repo + "/package.json")("playwright-core");
let take = null; const srv = createServer((q, r) => { r.setHeader("Access-Control-Allow-Origin", "*"); r.setHeader("Access-Control-Allow-Headers", "*"); if (q.method === "OPTIONS") return r.end(); const c = []; q.on("data", (d) => c.push(d)); q.on("end", async () => { await take(Buffer.concat(c), q.url); r.end("ok"); }); });
await new Promise((go) => srv.listen(0, "127.0.0.1", go)); const to = `http://127.0.0.1:${srv.address().port}/`;
const b = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=vulkan", "--enable-angle-features=preferDeviceLocalMemoryHostVisible", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu"] });
const warm = await b.newPage(); await warm.goto("data:text/html,<canvas id=c></canvas><script>const g=c.getContext('webgl2');g.clear(16384)</script>"); await warm.waitForTimeout(1500); await warm.close();
const pages = new Map();
async function page(W, H, q, girl) {
  const k = `${W}x${H}${girl ? " her" : ""}`; let p = pages.get(k);
  if (p) { await p.evaluate((v) => window.__goto(v), q); return p; }
  for (const o of pages.values()) await o.close(); pages.clear();
  p = await b.newPage({ viewport: { width: W, height: H } }); pages.set(k, p); p.on("pageerror", (e) => console.log("[pageerror]", String(e.message).slice(0, 300)));
  await p.route(/\/report$/, (r) => r.fulfill({ status: 204 }));
  await p.addInitScript(() => {
    const real = performance.now.bind(performance), raf = window.requestAnimationFrame.bind(window); let hold = false, t = 0, off = 0, q = [], id = 1;
    performance.now = () => (hold ? t : real() - off);
    const run = (f) => { if (hold) q.push(f); else f(performance.now()); };
    window.requestAnimationFrame = (f) => { if (hold) { q.push(f); return ++id; } return raf(() => run(f)); };
    window.__clock = { hold() { t = performance.now(); hold = true; }, step(ms) { t += ms; const c = q; q = []; for (const f of c) f(t); }, free() { off = real() - t; hold = false; const c = q; q = []; for (const f of c) raf(() => run(f)); } };
  });
  await p.goto(`${url}?noubo&${girl ? "girl&" : ""}${q}`, { waitUntil: "commit" }); return p;
}
for (const s of SCENES) {
  if (only.length && !only.includes(s.name)) continue;
  const t0 = Date.now(), [W, H] = s.size ?? [1920, 1080], q = s.q + "&hud=0&share=1&marine=" + (s.marine ?? 0) + "&wet=" + (s.wet ?? 0);
  try {
    const p = await page(W, H, q, /[&?]her=/.test(s.q)); await p.waitForTimeout(1200); await p.waitForFunction(() => window.__ready === true, null, { timeout: 300000, polling: 300 });
    const info = await p.evaluate(async ({ s, q }) => {
      const g = __game, C = g.camera, w = (n) => new Promise((go) => { const f = () => (n-- > 0 ? requestAnimationFrame(f) : go()); f(); }), F = { g, C, path: null };
      window.__F = F; F.set = new Function("t", "T", "F", "g", `with (Math) { ${s.at} }`);
      F.look = (x, y, z, yaw, pitch, fov) => { C.position.set(x, y, z); C.yaw = (yaw * Math.PI) / 180; C.pitch = (pitch * Math.PI) / 180; C.fov = (fov * Math.PI) / 180; };
      F.ground = (x, z) => g.heights.at(x, z); F.ease = (u) => { u = Math.min(1, Math.max(0, u)); return u * u * u * (u * (u * 6 - 15) + 10); }; F.mix = (a, b, u) => a + (b - a) * u;
      let say = "";
      if (s.car) {
        for (let i = 0; i < 600 && !g.traffic.sim; i++) await w(5);
        const d = g.drive, sim = g.traffic.sim; d.toggle(); await w(3); if (d.on) d.toggle(); await w(2); window.__goto(q); await w(2); F.car = d.car;
        if (s.car.length === 3) d.car.place(s.car[0], s.car[1], (s.car[2] * Math.PI) / 180);
        else {                                                  // [x, z, degrees, metres]: along the lanes from there, straight on at junctions
          const [x, z, deg, far] = s.car, hx = Math.sin((deg * Math.PI) / 180), hz = Math.cos((deg * Math.PI) / 180); let best = null, bd = 1e9;
          for (const l of sim.net.lanes) for (let i = 0; i + 3 < l.pts.length; i += 2) {
            const ax = l.pts[i], az = l.pts[i + 1], bx = l.pts[i + 2] - ax, bz = l.pts[i + 3] - az, L = Math.hypot(bx, bz); if (L < 0.1 || (bx * hx + bz * hz) / L < 0.8) continue;
            const u = Math.max(0, Math.min(1, ((x - ax) * bx + (z - az) * bz) / (L * L))), D = Math.hypot(ax + bx * u - x, az + bz * u - z); if (D < bd) { bd = D; best = { l, s: l.cum[i / 2] + u * L }; }
          }
          const raw = []; let P = best.l, o = best.s;
          const at = (p, m) => { let i = 1; while (i < p.cum.length - 1 && p.cum[i] < m) i++; const a = p.cum[i - 1], k = (m - a) / Math.max(1e-6, p.cum[i] - a), j = i * 2; return [p.pts[j - 2] + (p.pts[j] - p.pts[j - 2]) * k, p.pts[j - 1] + (p.pts[j + 1] - p.pts[j - 1]) * k]; };
          while (raw.length < far + 40) {
            for (; o < P.len; o += 1) raw.push(at(P, o)); o -= P.len;
            if (P.lane) { const T = P.lane.turns; if (!T.length) { // a lane that ends in the middle of a street: on to the next one that goes the same way
              const e = at(P, P.len - 0.01), f = at(P, Math.max(0, P.len - 6)), g0 = Math.atan2(e[0] - f[0], e[1] - f[1]); let nb = null, nd = 1e9;
              for (const l of sim.net.lanes) for (let m = 0; m < Math.min(l.len - 4, 30); m += 3) { const a = at(l, m), c = at(l, m + 3), h = Math.atan2(c[0] - a[0], c[1] - a[1]), D = Math.hypot(a[0] - e[0], a[1] - e[1]), ah = (a[0] - e[0]) * Math.sin(g0) + (a[1] - e[1]) * Math.cos(g0); if (l !== P && ah > 1 && D < 45 && Math.cos(h - g0) > 0.95 && D < nd) { nd = D; nb = [l, m, a]; } }
              if (!nb) { while (raw.length < far + 40) { const l = raw[raw.length - 1]; raw.push([l[0] + Math.sin(g0), l[1] + Math.cos(g0)]); } break; } const k = Math.round(nd); for (let q = 1; q < k; q++) raw.push([e[0] + ((nb[2][0] - e[0]) * q) / k, e[1] + ((nb[2][1] - e[1]) * q) / k]); P = nb[0]; o = nb[1]; continue; } const dir = (p, end) => { const n = p.pts.length, i = end ? Math.max(0, n - 12) : 0, j = end ? n - 2 : Math.min(n - 2, 10); return Math.atan2(p.pts[j] - p.pts[i], p.pts[j + 1] - p.pts[i + 1]); }, h0 = dir(P, true), off = (t) => Math.abs(Math.atan2(Math.sin(dir(t.turn.to) - h0), Math.cos(dir(t.turn.to) - h0))); P = [...T].sort((a, b) => off(a) - off(b))[0]; } else { o += P.turn.skip || 0; P = P.turn.to; }
          }
          const S = s.soft ?? 5, line = raw.map((_, i) => { let X = 0, Z = 0, N = 0; for (let k = -S * 2; k <= S * 2; k++) { const r = raw[Math.max(0, Math.min(raw.length - 1, i + k))], e = Math.exp((-k * k) / (2 * S * S / 2)); X += r[0] * e; Z += r[1] * e; N += e; } return [X / N, Z / N]; });
          const cum = [0]; for (let i = 1; i < line.length; i++) cum.push(cum[i - 1] + Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]));
          F.way = (m) => { m = Math.max(0, Math.min(cum[cum.length - 1] - 0.01, m)); let i = 1; while (cum[i] < m) i++; const k = (m - cum[i - 1]) / Math.max(1e-6, cum[i] - cum[i - 1]); return [line[i - 1][0] + (line[i][0] - line[i - 1][0]) * k, line[i - 1][1] + (line[i][1] - line[i - 1][1]) * k]; };
          let was = null;
          F.drive = (m) => {                                    // puts the car there: its two axles on the line
            const a = F.way(m - 1.2), c = F.way(m + 1.2), x = (a[0] + c[0]) / 2, z = (a[1] + c[1]) / 2, yaw = Math.atan2(c[0] - a[0], c[1] - a[1]); const sp = d.car.spin.slice(); d.car.place(x, z, yaw);
            const go = was === null ? 0 : m - was; was = m; d.car.spin[0] = (sp[0] + go / 0.335) % 6.283185; d.car.spin[1] = (sp[1] + go / 0.345) % 6.283185;
            const e = F.way(m + 4); d.car.steer = Math.max(-0.4, Math.min(0.4, (Math.atan2(e[0] - x, e[1] - z) - yaw) * 1.2)); return { x, z, y: d.car.y, yaw, deg: (yaw * 180) / Math.PI };
          };
          for (let m = -10; m < far + 30; m += 6) { const c = F.way(m); sim.clear(c[0], c[1], s.clear ?? 5); }
          F.keep = (m) => { for (let k = 6; k < 40; k += 6) { const c = F.way(m + k); sim.clear(c[0], c[1], 3.2); } };
          say = `starts ${raw[0].map((v) => v.toFixed(0))}, ends ${line[Math.min(line.length - 1, far)].map((v) => v.toFixed(0))}, falls ${(F.ground(...line[0]) - F.ground(...line[Math.min(line.length - 1, far)])).toFixed(1)} m`;
        }
      }
      C.walking = false; return say;
    }, { s, q });
    const T = s.seconds, n = Math.round(T * 60), rate = s.rate ?? 1, before = s.before ?? 90; let ff = null, N = 0;
    await p.waitForTimeout(400); await p.waitForFunction(() => window.__ready === true, null, { timeout: 300000, polling: 200 });
    if (stills) take = async (buf, u) => writeFileSync(`${out}/${s.name}_${u.slice(1)}.jpg`, buf);
    else {
      ff = spawn("taskset", ["-c", "0-11,24-35", "ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", "60", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "9", "-pix_fmt", "yuv420p", "-color_range", "tv", "-vf", "scale=in_range=pc:out_range=tv", `${out}/${s.name}.mp4`], { stdio: ["pipe", "inherit", "inherit"] });
      take = (buf) => new Promise((go) => { N++; ff.stdin.write(buf) ? go() : ff.stdin.once("drain", go); });
    }
    await p.evaluate(async ({ n, rate, before, to, stills, T }) => {
      const K = window.__clock, F = window.__F, g = F.g, cv = document.getElementById("c"), marks = new Set([0, n >> 1, n - 1]); K.hold();
      const rest = (ms) => new Promise((r) => setTimeout(r, ms));
      for (let i = -before; i < n; i++) {
        const t = i / 60; F.set(t, T, F, g); g.camera.walking = false; const cp = g.camera.position; if (![cp.x, cp.y, cp.z, g.camera.yaw, g.camera.pitch, g.camera.fov].every(Number.isFinite)) throw new Error(`no place at ${t.toFixed(2)}: ${[cp.x, cp.y, cp.z, g.camera.yaw]}`); K.step((1000 / 60) * rate);
        // a picture the game holds back (something is still on its way) leaves the canvas empty: wait and draw the same moment again
        if (i >= 0) for (let k = 0; k < 400; k++) { const gl = g.engine._gl, a = new Uint8Array(4), P = [[0.5, 0.5], [0.2, 0.8], [0.8, 0.9], [0.5, 0.2], [0.1, 0.4]]; let on = 0; for (const [x, y] of P) { gl.readPixels((cv.width * x) | 0, (cv.height * y) | 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, a); on += a[0] + a[1] + a[2]; } if (on) break; await rest(25); K.step(0); window.__held = (window.__held ?? 0) + 1; }
        if (stills ? !marks.has(i) : i < 0) { await rest(i < 0 ? 12 : 1); if (stills && i > 0 && i % 8) i += Math.min(6, Math.min(...[...marks].filter((m) => m > i).map((m) => m - i - 12), 6) > 0 ? 6 : 0); continue; }
        const blob = await new Promise((r) => cv.toBlob(r, "image/jpeg", 0.97)); await fetch(to + (i === 0 ? 0 : i === n - 1 ? 2 : 1), { method: "POST", body: blob });
      }
      K.free();
    }, { n, rate, before, to, stills, T });
    if (ff) { ff.stdin.end(); await new Promise((r) => ff.on("close", r)); }
    if (stills) console.log("  ", JSON.stringify(await p.evaluate(() => { const g = __game, c = g.camera, d = g.drive.car; return { at: [c.position.x, c.position.y, c.position.z, c.yaw, c.pitch, c.fov].map((v) => +v.toFixed(2)), car: [d.x, d.y, d.z, d.yaw, d.along, d.across].map((v) => +(+v).toFixed(2)), held: window.__held ?? 0, walkers: g.traffic.sim?.walkers.length }; })));
    console.log(s.name, stills ? "stills" : `${N} frames`, `${((Date.now() - t0) / 1000).toFixed(0)} s`, info);
  } catch (e) { console.log(s.name, "FAILED", String(e.message).slice(0, 400)); for (const o of pages.values()) await o.close().catch(() => {}); pages.clear(); }
}
await b.close(); srv.close(); console.log("film: done");
