#!/usr/bin/env node
// Start it with tools/gpu.sh.
// Screenshot a page of the game with headless Chromium on the RTX 4090.
//   node tools/shot.mjs --out shots/a.png [--url http://127.0.0.1:5173/] [--query "x=1&y=2"] [--size 1600x900]
//                       [--wait 500] [--timeout 90000] [--eval "js run after ready"] [--shots "name:query;name:query"]
// The page must set window.__ready = true once it has rendered what should be seen.
// Prints the GPU, console errors, failed requests and window.__stats. Exit code 1 on page errors.
// Pages used with --shots may define window.__goto(query) -> Promise to change view without a reload.
import { mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { parseArgs } from "node:util";
import { chromium } from "playwright-core";

const { values: a } = parseArgs({
  options: {
    out: { type: "string", default: "shots/shot.png" }, url: { type: "string", default: "http://127.0.0.1:5173/" },
    query: { type: "string", default: "" }, size: { type: "string", default: "1600x900" }, wait: { type: "string", default: "500" },
    timeout: { type: "string", default: "90000" }, eval: { type: "string" }, shots: { type: "string" },
  },
});
if (!process.env.GPU_JOB) {
  console.error("run this through tools/gpu.sh: one GPU job at a time");
  process.exit(2);
}
const [width, height] = a.size.split("x").map(Number);
const browser = await chromium.launch({
  channel: "chromium", headless: true,
  args: ["--use-angle=vulkan", "--enable-angle-features=preferDeviceLocalMemoryHostVisible", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu", "--disable-gpu-vsync", "--disable-frame-rate-limit"],
});
let bad = false;
try {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  const seen = new Map();
  page.on("console", (m) => {
    if (!["error", "warning"].includes(m.type())) return;
    const t = m.text().slice(0, 1200);
    if (page.url() === "about:blank" || t.includes("GPU stall due to ReadPixels")) return;
    seen.set(t, (seen.get(t) ?? 0) + 1);
    if (seen.get(t) === 1) console.log(`[${m.type()}] ${t}`);
    if (m.type() === "error") bad = true;
  });
  page.on("pageerror", (e) => { bad = true; console.log("[pageerror]", e.stack ?? e.message); });
  let failed = 0;
  page.on("requestfailed", (r) => { if (failed++ < 6) console.log("[request failed]", r.url(), r.failure()?.errorText); });
  // The first WebGL context of a fresh headless GPU process is always lost; spend it on a blank page.
  await page.goto("about:blank");
  await page.evaluate(async () => {
    document.createElement("canvas").getContext("webgl2")?.clear(16384);
    for (let i = 0; i < 30; i++) await new Promise((r) => requestAnimationFrame(r));
  });
  seen.clear();
  const go = (q) => a.url + (q ? (a.url.includes("?") ? "&" : "?") + q : "");
  const ready = () => page.waitForFunction(() => window.__ready === true, undefined, { timeout: Number(a.timeout), polling: 100 });
  const snap = async (path) => {
    await page.waitForTimeout(Number(a.wait));
    mkdirSync(dirname(path), { recursive: true });
    await page.screenshot({ path, timeout: 60000 });
    const stats = await page.evaluate(() => window.__stats ?? null);
    console.log(path, stats ? JSON.stringify(stats) : "");
  };
  const list = a.shots ? a.shots.split(";").map((s) => [s.slice(0, s.indexOf(":")), s.slice(s.indexOf(":") + 1)]) : null;
  await page.goto(go(list ? list[0][1] : a.query), { waitUntil: "domcontentloaded" });
  await ready();
  if (a.eval) console.log("eval:", JSON.stringify(await page.evaluate(a.eval)));
  if (!list) await snap(a.out);
  else for (const [i, [name, q]] of list.entries()) {
    if (i) {
      const soft = await page.evaluate(() => typeof window.__goto === "function");
      if (soft) await page.evaluate((s) => window.__goto(s), q);
      else await page.goto(go(q), { waitUntil: "domcontentloaded" });
      await ready();
    }
    await snap(a.out.replace(/[^/]*$/, `${name}.png`));
  }
} catch (e) {
  bad = true;
  console.log("[shot failed]", e.message);
} finally {
  await browser.close();
}
process.exit(bad ? 1 : 0);
