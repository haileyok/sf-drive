#!/usr/bin/env node
// CPU profile and GPU time of one view.  node tools/profile.mjs --url http://127.0.0.1:5180/ --query "x=..&z=.."
import { parseArgs } from "node:util";
import { chromium } from "playwright-core";
if (!process.env.GPU_JOB) {
  console.error("run this through tools/gpu.sh: one GPU job at a time");
  process.exit(2);
}
const { values: a } = parseArgs({ options: { url: { type: "string", default: "http://127.0.0.1:5173/" }, query: { type: "string", default: "" }, size: { type: "string", default: "1600x900" }, ms: { type: "string", default: "3000" } } });
const [width, height] = a.size.split("x").map(Number);
const browser = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=vulkan", "--enable-angle-features=preferDeviceLocalMemoryHostVisible", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu", "--disable-gpu-vsync", "--disable-frame-rate-limit"] });
try {
  const page = await browser.newPage({ viewport: { width, height } });
  await page.goto("about:blank");
  await page.evaluate(async () => { document.createElement("canvas").getContext("webgl2")?.clear(16384); for (let i = 0; i < 30; i++) await new Promise((r) => requestAnimationFrame(r)); });
  await page.goto(a.url + "?" + a.query, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => window.__ready === true, undefined, { timeout: 180000 });
  await page.waitForTimeout(1500);
  const c = await page.context().newCDPSession(page);
  await c.send("Profiler.enable");
  await c.send("Profiler.setSamplingInterval", { interval: 200 });
  const f0 = await page.evaluate(() => __game.engine.frameId);
  await c.send("Profiler.start");
  await page.waitForTimeout(Number(a.ms));
  const { profile } = await c.send("Profiler.stop");
  const frames = (await page.evaluate(() => __game.engine.frameId)) - f0;
  const self = new Map(), by = new Map(profile.nodes.map((n) => [n.id, n]));
  let total = 0;
  profile.samples.forEach((id, i) => {
    const n = by.get(id), d = profile.timeDeltas[i] / 1000, k = `${n.callFrame.functionName || "(anon)"} ${n.callFrame.url.split("/").pop().split("?")[0]}:${n.callFrame.lineNumber}`;
    self.set(k, (self.get(k) ?? 0) + d);
    total += d;
  });
  console.log(`frames ${frames}, ${(total / frames).toFixed(1)} ms per frame`);
  for (const [k, v] of [...self].sort((x, y) => y[1] - x[1]).slice(0, 28)) console.log((v / frames).toFixed(2).padStart(7), "ms", k);
} finally {
  await browser.close();
}
