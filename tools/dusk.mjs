// tools/gpu.sh node tools/dusk.mjs <worktree> <url>...: a whole evening in 40 s in the running page: programs made on the way, and the longest frames
import { createRequire } from "node:module";
const [repo, ...urls] = process.argv.slice(2); if (!process.env.GPU_JOB) process.exit(2);
const { chromium } = createRequire(repo + "/package.json")("playwright-core");
for (const url of urls) {
  const b = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=vulkan", "--enable-angle-features=preferDeviceLocalMemoryHostVisible", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu"] });
  try {
    const p = await b.newPage({ viewport: { width: 1600, height: 900 } });
    p.on("pageerror", (e) => console.log("[pageerror]", String(e.message).slice(0, 200)));
    p.on("console", (m) => { if (m.type() === "error") console.log("[error]", m.text().slice(0, 200)); });
    const t0 = Date.now(); await p.goto(url, { waitUntil: "commit" });
    await p.waitForFunction(() => window.__ready === true, null, { timeout: 240000, polling: 200 });
    const all = ((Date.now() - t0) / 1000).toFixed(0);
    const r = await p.evaluate(async () => {
      const g = window.__game, C = g.engine._compiledEffects, count = () => Object.keys(C).length, had = new Set(Object.keys(C)), T = [], out = [];
      let last = performance.now(), n = count(); const from = 17, to = 19.4, span = 40000, t0 = last;
      for (let now = last; now - t0 < span; ) {
        await new Promise((r) => requestAnimationFrame(r)); now = performance.now(); g.env.hours = from + ((now - t0) / span) * (to - from);
        const d = now - last; last = now; T.push(d); const m = count(); if (m !== n) { out.push([g.env.hours.toFixed(2), m - n, Math.round(d)]); n = m; }
      }
      const s = [...T].sort((a, b) => a - b), fresh = Object.keys(C).filter((k) => !had.has(k)).length;
      return { fresh, median: s[s.length >> 1].toFixed(1), longest: s.slice(-6).map(Math.round), over50: T.filter((d) => d > 50).length, out: out.slice(0, 12) };
    });
    console.log(url.replace(/\?.*/, ""), "all there after", all, "s", JSON.stringify(r));
  } finally { await b.close(); }
}
