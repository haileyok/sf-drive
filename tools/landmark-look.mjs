// One landmark alone, on the processor (SwiftShader), for as long as the graphics card is busy: its files, materials, dirt and floodlight as the game draws them.
//   node tools/landmark-look.mjs --url http://127.0.0.1:5331/ --out <prefix> "name=castro_theatre&eye=8,3,40&at=0,11,20[&night=1][&noubo][&fov=.6]" ...
// eye and at are in the frame of the building: x to the right seen from the front, y up, z out of the front. No ground, no shadows, plain light.
import { parseArgs } from "node:util";
import { chromium } from "playwright-core";
const { values: { url, out }, positionals: qs } = parseArgs({ allowPositionals: true, options: { url: { type: "string", default: "http://127.0.0.1:5173/" }, out: { type: "string", default: "landmark" } } });
const b = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=swiftshader", "--use-gl=angle", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
for (const [i, q] of qs.entries()) {
  const p = await b.newPage({ viewport: { width: 960, height: 600 } });
  p.on("console", (m) => { if (["error", "warning"].includes(m.type())) console.log(`[${m.type()}]`, m.text().slice(0, 900)); });
  p.on("pageerror", (e) => console.log("[pageerror]", String(e.stack ?? e).slice(0, 600)));
  await p.goto(`${url}landmark-dev.html?${q}`);
  try {
    await p.waitForFunction(() => window.__done > 4, undefined, { timeout: 240000, polling: 500 });
    console.log(i, await p.evaluate(() => { const s = window.__scene, e = s.getEngine(); return JSON.stringify({ gl: e.getGlInfo().renderer.slice(0, 60), programs: Object.keys(e._compiledEffects ?? {}).length, active: s.getActiveMeshes().length, tris: s.getActiveIndices() / 3 }); }));
  } catch (e) { console.log(String(e).slice(0, 200)); }
  await p.screenshot({ path: `${out}_${i}.png` });
  await p.close();
}
await b.close();
