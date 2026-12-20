// Renders the plays of scenes.ts to WAVs in a browser without a graphics card (Chromium, software rendering; opens no /dev/nvidia*).
//   node tools/sound/render.mjs <folder with the packs> <out folder> [--jitless] [--hoots=<places>] [--buses] [--data=<public/data, for the plays in the real city>] [play ...]
import { createServer } from "node:http";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename } from "node:path";
import { chromium } from "playwright-core";
import { rolldown } from "rolldown";

const args = process.argv.slice(2), slow = args.includes("--jitless"), data = args.find((a) => a.startsWith("--data="))?.slice(7) ?? new URL("../../public/data", import.meta.url).pathname, [packs, out, ...want] = args.filter((a) => !a.startsWith("--"));
mkdirSync(out, { recursive: true });
const built = await rolldown({ input: new URL("scenes.ts", import.meta.url).pathname, logLevel: "silent" });
const { output: [{ code }] } = await built.generate({ format: "iife" });
await built.close();
const server = createServer((q, r) => {
  const p = decodeURIComponent(new URL(q.url, "http://x").pathname);
  if (p === "/") { r.setHeader("content-type", "text/html"); r.end("<!doctype html><title>sound</title><script src=scenes.js></script>"); }
  else if (p === "/scenes.js") { r.setHeader("content-type", "text/javascript"); r.end(code); }
  else if (p.startsWith("/data/")) try { if (p.endsWith(".json")) r.setHeader("content-type", "application/json"); r.end(readFileSync(`${data}/${basename(p)}`)); } catch { r.statusCode = 404; r.end(); }
  else try { r.end(readFileSync(`${packs}/${basename(p)}`)); } catch { r.statusCode = 404; r.end(); }
}).listen(0, "127.0.0.1");
await new Promise((r) => server.once("listening", r));
const browser = await chromium.launch({ headless: true, args: ["--disable-gpu", "--use-angle=swiftshader", ...(slow ? ["--js-flags=--jitless"] : [])] });
try {
  const page = await browser.newPage();
  page.on("console", (m) => console.log("page:", m.text()));
  page.on("pageerror", (e) => console.log("page error:", e.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  console.log("a million small steps of script take", await page.evaluate(() => { const t = performance.now(); let a = 0; for (let i = 0; i < 1e6; i++) a = (a * 31 + i) % 1000003; return `${(performance.now() - t).toFixed(1)} ms (${a}), WebAssembly ${typeof WebAssembly}`; }));
  const hoots = args.find((a) => a.startsWith("--hoots="))?.slice(8);
  if (hoots) { for (const w of ["lane", "line", "parked"]) for (const l of await page.evaluate(([w, n]) => window.hoots("packs/", w, n, 180), [w, +hoots])) console.log(l); }
  else if (args.includes("--buses")) for (const l of await page.evaluate(() => window.buses("packs/", 300))) console.log(l);
  else for (const name of want.length ? want : await page.evaluate(() => window.plays)) {
    const t = Date.now(), { left, right, note } = await page.evaluate((n) => window.render(n, "packs/"), name), L = Buffer.from(left, "base64"), R = Buffer.from(right, "base64"), n = L.length / 4, w = Buffer.alloc(44 + n * 8);
    w.write("RIFF", 0); w.writeUInt32LE(36 + n * 8, 4); w.write("WAVEfmt ", 8); w.writeUInt32LE(16, 16); w.writeUInt16LE(3, 20); w.writeUInt16LE(2, 22); w.writeUInt32LE(48000, 24); w.writeUInt32LE(384000, 28); w.writeUInt16LE(8, 32); w.writeUInt16LE(32, 34); w.write("data", 36); w.writeUInt32LE(n * 8, 40);
    for (let i = 0; i < n; i++) { L.copy(w, 44 + i * 8, i * 4, i * 4 + 4); R.copy(w, 48 + i * 8, i * 4, i * 4 + 4); }
    writeFileSync(`${out}/${name}.wav`, w);
    console.log(`${name}: ${(n / 48000).toFixed(1)} s in ${((Date.now() - t) / 1000).toFixed(1)} s; ${note}`);
  }
} finally { await browser.close(); server.close(); }
