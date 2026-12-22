// shots.mjs <repo> <out folder> <base url> <width>x<height>[@scale] <list.json> [name ...]: pictures to show around. Each {name, q, car, cam, wait}: q = place as in the address;
// car = [x, z, degrees] or "auto" (the nearest lane; with "turn" the other way round); cam = [metres ahead of the car, to its right, height, degrees from its way, pitch, fov]
import { createRequire } from "node:module"; import { mkdirSync, readFileSync } from "node:fs";
const [repo, out, url, size, list, ...only] = process.argv.slice(2); if (!process.env.GPU_JOB) process.exit(2);
const { chromium } = createRequire(repo + "/package.json")("playwright-core"); mkdirSync(out, { recursive: true });
const [, W, H, S = 1] = /^(\d+)x(\d+)(?:@([\d.]+))?$/.exec(size).map(Number);
const b = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=vulkan", "--enable-angle-features=preferDeviceLocalMemoryHostVisible", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu"] });
const warm = await b.newPage(); await warm.goto("data:text/html,<canvas id=c></canvas><script>const g=c.getContext('webgl2');g.clear(16384)</script>"); await warm.waitForTimeout(1500); await warm.close();
const p = await b.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: S || 1 }); p.on("pageerror", (e) => console.log("[pageerror]", String(e.message).slice(0, 300)));
await p.route(/\/report$/, (r) => r.fulfill({ status: 204 }));
let first = true; const ready = async () => { await p.waitForTimeout(1200); await p.waitForFunction(() => window.__ready === true, null, { timeout: 300000, polling: 300 }); };
for (const s of JSON.parse(readFileSync(list, "utf8"))) {
  if (only.length && !only.some((o) => new RegExp(`^(${o})$`).test(s.name))) continue;
  const q = s.q + "&hud=0&share=1";
  try {
    if (first) await p.goto(`${url}?noubo&girl&${q}`, { waitUntil: "commit" }); else await p.evaluate((v) => window.__goto(v), q); first = false; await ready();
    let info = "";
    if (s.car) {
      info = await p.evaluate(async ({ car, turn, cam, q }) => {
        const g = __game, d = g.drive, w = (n) => new Promise((go) => { const f = () => (n-- > 0 ? requestAnimationFrame(f) : go()); f(); });
        for (let i = 0; i < 400 && !g.traffic.sim; i++) await w(5);
        d.toggle(); await w(3); if (d.on) d.toggle(); await w(2);
        if (!g.traffic.guest) return "no car";
        if (Array.isArray(car)) d.car.place(car[0], car[1], (car[2] * Math.PI) / 180); else if (turn) d.car.place(d.car.x, d.car.z, d.car.yaw + Math.PI);
        const c = d.car, sim = g.traffic.sim; sim.clear(c.x, c.z, 14); window.__goto(q); await w(2);
        if (cam) {
          const [f, r, h, dy = 0, pitch = 4, fov = 50] = cam, s = Math.sin(c.yaw), k = Math.cos(c.yaw), C = g.camera; C.walking = false;
          const x = c.x + s * f + k * r, z = c.z + k * f - s * r; C.position.set(x, g.heights.at(x, z) + h, z); C.yaw = c.yaw + (dy * Math.PI) / 180; C.pitch = (pitch * Math.PI) / 180; C.fov = (fov * Math.PI) / 180;
        }
        return `car at ${c.x.toFixed(1)}, ${c.z.toFixed(1)}, ${((c.yaw * 180) / Math.PI).toFixed(0)} degrees`;
      }, { ...s, q });
      await ready();
    }
    await p.waitForTimeout((s.wait ?? 5) * 1000); await p.screenshot({ path: `${out}/${s.name}.png` }); console.log(s.name, "ok", info);
  } catch (e) { console.log(s.name, "FAILED", String(e.message).slice(0, 200)); }
}
await b.close(); console.log("shots: done");
