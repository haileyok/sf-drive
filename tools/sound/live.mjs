// The Sound class in real time, without the game and without a graphics card: is it silent until the first click, does M turn it off and is that remembered, is it silent while the page is hidden.
//   node tools/sound/live.mjs <folder with the packs>
import { createServer } from "node:http";
import { readFileSync } from "node:fs";
import { basename } from "node:path";
import { chromium } from "playwright-core";
import { rolldown } from "rolldown";

const [packs] = process.argv.slice(2), built = await rolldown({ input: new URL("scenes.ts", import.meta.url).pathname, logLevel: "silent" }), { output: [{ code }] } = await built.generate({ format: "iife" });
await built.close();
const asked = [], server = createServer((q, r) => {
  const p = decodeURIComponent(new URL(q.url, "http://x").pathname);
  if (p === "/") { r.setHeader("content-type", "text/html"); r.end("<!doctype html><title>sound</title><script src=scenes.js></script>"); }
  else if (p === "/scenes.js") { r.setHeader("content-type", "text/javascript"); r.end(code); }
  else try { const b = readFileSync(`${packs}/${basename(p)}`); asked.push(`${basename(p)} ${b.length >> 10} KB`); r.end(b); } catch { r.statusCode = 404; r.end(); }
}).listen(0, "127.0.0.1");
await new Promise((r) => server.once("listening", r));
const browser = await chromium.launch({ headless: true, args: ["--disable-gpu", "--use-angle=swiftshader", "--js-flags=--jitless"] });
try {
  const page = await browser.newPage(), wait = (ms) => page.waitForTimeout(ms);
  page.on("pageerror", (e) => console.log("page error:", e.message));
  const open = async () => { await page.goto(`http://127.0.0.1:${server.address().port}/`); await page.evaluate(async () => { window.s = await window.live("towers"); }); await wait(1500); };
  const say = async (what) => console.log(what.padEnd(26), await page.evaluate(async () => {
    const s = window.s, m = s.mix;
    if (!m) return `nothing made; muted ${s.muted}`;
    const a = (window.a ??= s.ctx.createAnalyser()), x = new Float32Array((a.fftSize = 16384)); m.desk.out.connect(a);
    await new Promise((r) => setTimeout(r, 500)); a.getFloatTimeDomainData(x);
    const t = s.ctx.currentTime; await new Promise((r) => setTimeout(r, 200));
    return `${s.ctx.state}, clock ${s.ctx.currentTime > t ? "runs" : "stands"}, ${(10 * Math.log10(x.reduce((p, v) => p + v * v, 0) / x.length + 1e-12)).toFixed(0)} dB, muted ${s.muted}, all there ${m.whole}, ${m.bank.unpacked.toFixed(0)} MB unpacked, cars ${m.cars?.count}, trouble "${s.trouble}"`;
  }));
  const hide = (on) => page.evaluate((h) => { Object.defineProperty(document, "hidden", { value: h, configurable: true }); document.dispatchEvent(new Event("visibilitychange")); }, on);
  await open(); await page.evaluate(() => { window.unseen = true; }); await page.mouse.click(50, 50); await wait(1500); await say("a click, but no picture yet"); console.log("asked for:", asked.join(", ") || "nothing");
  await page.evaluate(() => { window.unseen = false; }); await wait(1500); await say("now the picture is there"); console.log("asked for:", asked.join(", ") || "nothing"); asked.length = 0;
  await open(); await say("before a click"); console.log("asked for so far:", asked.join(", ") || "nothing");
  const t = Date.now(); await page.mouse.click(50, 50); await page.waitForFunction(() => window.s.mix?.whole || window.s.trouble, null, { timeout: 60000 }); console.log(`all there after ${((Date.now() - t) / 1000).toFixed(1)} s, in this order: ${asked.join(", ")}`);
  await wait(4000); await say("after it"); await page.keyboard.press("KeyM"); await wait(600); await say("M"); await page.keyboard.press("KeyM"); await wait(600); await say("M again");
  await hide(true); await wait(600); await say("hidden"); await hide(false); await wait(600); await say("back again");
  await page.keyboard.press("KeyM"); await wait(300); asked.length = 0; await open(); await page.mouse.click(50, 50); await wait(800); await say("muted, then opened anew"); console.log("asked for:", asked.join(", ") || "nothing"); await page.keyboard.press("KeyM"); await wait(3500); await say("M");
} finally { await browser.close(); server.close(); }
