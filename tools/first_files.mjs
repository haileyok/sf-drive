// tools/gpu.sh node tools/first_files.mjs <copy>: visits a copy made by tools/play.sh and writes into its index.html what the first picture asks for, with its kilobytes (see there).
// Has to run on every copy: names with a sum of their content change with it. A copy without the list works all the same, only later.
import { createServer } from "node:http";
import { readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "playwright-core";
import { files } from "./static.mjs";

if (!process.env.GPU_JOB) { console.error("needs the graphics card: tools/gpu.sh node tools/first_files.mjs <copy>"); process.exit(2); }
const root = process.argv[2], page = join(root, "index.html"), LIST = /(<script type="application\/json" id="first-files">)[^<]*(<\/script>)/;
if (!LIST.test(readFileSync(page, "utf8"))) throw new Error(`${page} has no place for the list`);
const send = files(root), asked = [];
const server = createServer((q, r) => {
  const e = { url: decodeURIComponent(q.url.split("?")[0].slice(1)), to: 0, size: 0 };
  if (q.method === "GET") asked.push(e);
  r.on("finish", () => { if (r.statusCode === 200) { e.to = Date.now(); e.size = Number(r.getHeader("content-length") ?? 0); } });
  void send(q, r, () => { r.statusCode = 404; r.end(); });
});
await new Promise((go) => server.listen(0, "127.0.0.1", go));
const b = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=vulkan", "--enable-angle-features=preferDeviceLocalMemoryHostVisible", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu"] });
try {
  // a fresh headless Chrome takes the first page's graphics card away
  const w = await b.newPage(); await w.goto("data:text/html,<canvas id=c></canvas><script>const g=c.getContext('webgl2');g.clear(16384)</script>"); await w.waitForTimeout(1500); await w.close();
  const p = await b.newPage({ viewport: { width: 1600, height: 900 } });
  await p.goto(`http://127.0.0.1:${server.address().port}/?noearly&noubo`, { waitUntil: "commit" });
  await p.waitForFunction(() => window.__street > 0, null, { timeout: 120000, polling: 50 });
  const street = await p.evaluate(() => performance.timeOrigin + window.__street), seen = new Set(), list = [];
  for (const { url, to, size } of asked) if (size && to && to < street && url && !/^(index\.html|assets\/index-.*\.js)$/.test(url) && !seen.has(url)) { seen.add(url); list.push([url, size]); }
  if (list.length < 100 || list.length > 600) throw new Error(`${list.length} files before the first picture: that can't be right`);
  // first what everything waits for, then what has to be worked on for long, pictures and what is wanted last at the end; otherwise in the order in which it was asked for
  const RANK = [/^data\/(height\.json|first_maps\.bin)$|\.worker-|atmosphere/, /\.json$/, /^data\/(solid|ground|buildings|wear|markings|wires|lamps|far_)/, /\.(glb|sfm)$|^assets\/facades/, /^(?!assets\/(player|landmarks|billboards))/], rank = (u) => { const i = RANK.findIndex((r) => r.test(u)); return i < 0 ? RANK.length : i; };
  list.sort((a, b) => rank(a[0]) - rank(b[0]));
  writeFileSync(`${page}.new`, readFileSync(page, "utf8").replace(LIST, (_, a, z) => a + JSON.stringify(list.map(([u, n]) => [u, Math.ceil(n / 1000)])) + z));
  renameSync(`${page}.new`, page);
  rmSync(`${page}.br`, { force: true });                           // packed before there was a list
  console.log(`${list.length} files with ${(list.reduce((s, x) => s + x[1], 0) / 1e6).toFixed(1)} MB for the first picture`);
} finally { await b.close(); server.close(); }
process.exit(0);
