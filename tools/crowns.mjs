// crowns.mjs <out> <url>: two rings of 32 trees of 19 kinds high above the city, in each of their forms and in the same light; crowns.py measures them. Run it with tools/gpu.sh.
// FORMS "none|l1|far|far:<farLight>:<farLeaves>:<gain>|l1:<LEAVES.mid>,<LEAVES.cut>|l0" (none = without trees, needed for the outlines), TIMES "low=16.78;noon=12.5", R metres to the trees, N, KINDS, YAWS, SIZE, SOFT=1 without the sharp pictures.
// LOOKS=0,1,2,3: instead of kinds, every look of every kind once, 64 at a time in its own size (0..3 = all of them), for crowns.py -w.
// Then: python tools/crowns.py <out> low l1 far s3 ...; forms with numbers are called s<place in FORMS>.
import { chromium } from "playwright-core"; import { mkdirSync, writeFileSync } from "node:fs";
const [out, url] = process.argv.slice(2); mkdirSync(out, { recursive: true }); if (!process.env.GPU_JOB) process.exit(2);
const pairs = (s) => s.split(";").map((v) => [v.slice(0, v.indexOf("=")), Number(v.slice(v.indexOf("=") + 1))]);
const times = pairs(process.env.TIMES ?? "low=16.78;noon=12.5"), forms = (process.env.FORMS ?? "none|l1|far").split("|"), R = Number(process.env.R ?? 90), YAWS = (process.env.YAWS ?? "0,90,180,270").split(",").map(Number), [W, H] = (process.env.SIZE ?? "1600x900").split("x").map(Number);
const kinds = (process.env.KINDS ?? "ficus,plane,olive,pine,magnolia,cypress,cherry,eucalyptus,elm,redwood,plum,brisbane,metrosideros,young,pittosporum,ginkgo,palm_canary,palm_fan,palm_queen,ficus").split(","), X = -1563, Z = -251, Y = 210, rows = {};
const N = Number(process.env.N ?? 64);
const M = Math.min(N, 32);
for (let i = 0; i < N; i++) {                                    // two rings one below the other, and every kind a quarter turned from half ring to half ring: it is seen with the sun from all sides
  const k = kinds[(i + [0, 2, 1, 3][Math.floor(i / 16) % 4] * Math.floor(kinds.length / 4)) % kinds.length], a = (((i % M) + 0.5) / M) * 2 * Math.PI, x = X + R * Math.sin(a), z = Z + R * Math.cos(a), ti = Math.floor(x / 256), tj = Math.floor(z / 256);
  ((rows[`${ti}_${tj}`] ??= {})[/^palm/.test(k) ? k : `tree_${k}`] ??= []).push([+(x - ti * 256).toFixed(2), Y - (i < M ? 2 : 30), +(z - tj * 256).toFixed(2), (i * 2.4) % 6.28, 1.0, i % 3]);
}
const b = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=vulkan", "--enable-angle-features=preferDeviceLocalMemoryHostVisible", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu"] });
const warm = await b.newPage(); await warm.goto("data:text/html,<canvas id=c></canvas><script>const g=c.getContext('webgl2');g.clear(16384)</script>"); await warm.waitForTimeout(1500); await warm.close();
const p = await b.newPage({ viewport: { width: W, height: H } }); let said = 0; const t0 = Date.now(), T = () => ((Date.now() - t0) / 1000).toFixed(0);
p.on("console", (m) => { if (["error", "warning"].includes(m.type()) && !/GPU stall|CONTEXT_LOST/.test(m.text()) && said++ < 8) console.log(`[${m.type()}]`, m.text().slice(0, 700)); }); p.on("pageerror", (e) => console.log("[pageerror]", String(e.stack ?? e.message).slice(0, 600)));
await p.route(/data\/props\/-?\d+_-?\d+\.json/, (r) => { const k = /props\/(-?\d+_-?\d+)\.json/.exec(r.request().url())[1]; return r.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(rows[k] ?? {}) }); });
await p.route(/woods\.bin/, (r) => r.abort());
if (process.env.SOFT) await p.route(/tex\/impostor_/, (r) => r.abort());
const force = (form) => p.evaluate(async (form) => {
  const P = window.__game.props, [which, light, leaves, gain] = form.split(":"); P.far.gain.gain = Number(gain || 1.3); P.far.g0 ??= [P.far.gain.mid, P.far.gain.cut]; [P.far.gain.mid, P.far.gain.cut] = which === "l1" && light ? light.split(",").map(Number) : P.far.g0;
  P.far.l0 ??= [...P.far.light]; P.far.v0 ??= [...P.far.leaves]; (light && which === "far" ? light.split(",").map(Number) : P.far.l0).forEach((v, i) => P.far.light[i] = v); (leaves ? leaves.split(",").map(Number) : P.far.v0).forEach((v, i) => P.far.leaves[i] = v);
  for (const k of P.kinds.values()) if (k.tree) {
    k.t0 ??= k.tree;
    const [n, f] = which === "none" ? [[0.01, 0.02], [0.01, 0.02]] : which === "l1" ? [[0.01, 0.02], [800, 810]] : which === "far" ? [[0.01, 0.02], [0.03, 0.04]] : which === "l0" ? [[390, 400], [800, 810]] : [null, null];
    k.tree = n ? { n0: n[0], n1: n[1], f0: f[0], f1: f[1] } : k.t0; k.grow = 1; P.bands(k);
    P.far.from(k.key, ...(which === "none" ? [1e7, 2e7] : [k.tree.f0, k.tree.f1]));
  }
  if (which === "none") { P.far.put0 ??= P.far.put; P.far.put = () => {}; } else if (P.far.put0) { P.far.put = P.far.put0; P.far.put0 = undefined; }
  P.dirty = true;
  for (let i = 0; i < 45; i++) { await new Promise((r) => requestAnimationFrame(r)); if (i === 20) P.dirty = true; }
}, form);
const turn = (yaw) => p.evaluate(async (yaw) => { const c = window.__game.camera; c.yaw = yaw * Math.PI / 180; for (let i = 0; i < 24; i++) await new Promise((r) => requestAnimationFrame(r)); }, yaw);
const trees = () => p.evaluate(() => {
  const P = window.__game.props, s = window.__game.scene, T = s.getTransformMatrix().m, c = s.activeCamera.globalPosition, o = [];
  const pr = (x, y, z) => { const w = T[3] * x + T[7] * y + T[11] * z + T[15]; return w < 0.5 ? null : [((T[0] * x + T[4] * y + T[8] * z + T[12]) / w * 0.5 + 0.5) * innerWidth, (0.5 - (T[1] * x + T[5] * y + T[9] * z + T[13]) / w * 0.5) * innerHeight]; };
  for (const t of P.tiles.values()) if (t !== "loading") for (const ce of t.cells) for (const g of ce.groups) for (const q of g.things) if (/^(tree|palm)_/.test(q.key)) {
    const d = Math.hypot(q.x - c.x, q.y - c.y, q.z - c.z), e = q.sort.entry, f = e.far, a = pr(q.x, q.y + q.sy * (f ? f[6] - f[9] : 0), q.z), b = pr(q.x, q.y + q.sy * (f ? f[6] + f[9] : e.height), q.z), sc = 0.5 * innerHeight * Math.abs(1 / Math.tan(s.activeCamera.fov / 2)) / d;
    if (a && b && b[0] > 0 && b[0] < innerWidth && a[1] > 0 && b[1] < innerHeight) o.push([q.key, +d.toFixed(1), Math.round(b[0]), Math.round(b[1]), Math.round(a[1]), Math.round((f ? f[8] : 2) * q.s * sc), +(Math.atan2(q.x - c.x, q.z - c.z)).toFixed(3)]); }
  return o; });
await p.goto(`${url}?${process.env.Q ?? "noubo"}&people=0&notraffic&hud=0&girl=0&x=${X}&z=${Z}&y=${Y}&yaw=0&pitch=-2&t=${times[0][1]}`, { waitUntil: "commit" });
await p.waitForTimeout(1500); await p.waitForFunction(() => window.__ready === true, null, { timeout: 90000 }).catch(() => console.log("not ready"));
await p.waitForFunction((n) => { const P = window.__game.props; let k = 0; for (const s of P.sorts?.values?.() ?? []) if (/^tree_/.test(s.key ?? "") && s.state === "waiting") k++; return [...P.kinds.values()].filter((q) => q.tree).length >= Math.min(20, n * 0.6) && !k; }, N, { timeout: 20000 }).catch(() => console.log("forms late"));
await p.waitForTimeout(3000); console.log("there", T(), await p.evaluate(() => [...window.__game.props.kinds.values()].filter((q) => q.tree).length));
const round = async (b, tag) => {
  for (const [t, h] of times) {
    await p.evaluate((s) => window.__goto(s), `people=0&hud=0&girl=0&x=${X}&z=${Z}&y=${Y}&yaw=0&pitch=-2&t=${h}`); await p.waitForTimeout(1200);
    for (const [i, f] of forms.entries()) {
      if (f === "none" && b) continue;                           // the same for all rounds
      await force(f);
      for (const y of YAWS) { await turn(y); if (f === "l1" || !i) writeFileSync(`${out}/${t}${y}${tag}.json`, JSON.stringify(await trees())); await p.screenshot({ path: `${out}/${t}${y}${f === "none" ? "" : tag}_${f.includes(":") ? "s" + i : f}.png` }); }
      console.log(tag, t, f, T());
    }
  }
};
if (!process.env.LOOKS) await round(0, "");
else for (const [n, b] of process.env.LOOKS.split(",").map(Number).entries()) {
  // away, so that the trees of the round before are forgotten, then back to others
  await p.evaluate((s) => window.__goto(s), `people=0&hud=0&girl=0&x=2300&z=2300&y=${Y}&yaw=0&pitch=-2&t=${times[0][1]}`); await p.waitForTimeout(2500);
  for (const k of Object.keys(rows)) delete rows[k];
  const looks = await p.evaluate(() => Object.keys(window.__game.props.manifest.kinds).filter((k) => /^(tree|palm)_/.test(k) && window.__game.props.manifest.kinds[k].far).sort()), want = {};
  for (let i = 0; i < 64 && b * 64 + i < looks.length; i++) {
    const key = looks[((b * 64 + i) * 101) % looks.length], a = (((i % 32) + 0.5 * (1 + (i >> 5))) / 32) * 2 * Math.PI, x = X + R * Math.sin(a), z = Z + R * Math.cos(a), ti = Math.floor(x / 256), tj = Math.floor(z / 256), lx = +(x - ti * 256).toFixed(2), lz = +(z - tj * 256).toFixed(2);
    want[`${Math.round((lx + ti * 256) * 10)}_${Math.round((lz + tj * 256) * 10)}`] = key;
    ((rows[`${ti}_${tj}`] ??= {})[key.split(".")[0]] ??= []).push([lx, Y - (i < 32 ? 2 : 30), lz, (i * 2.4) % 6.28, 1.0, 0]);
  }
  await p.evaluate((want) => { window.__game.props.tree = (kind, x, z) => ({ key: want[`${Math.round(x * 10)}_${Math.round(z * 10)}`] ?? `${kind}.v0`, scale: 1 }); }, want);
  await p.evaluate((s) => window.__goto(s), `people=0&hud=0&girl=0&x=${X}&z=${Z}&y=${Y}&yaw=0&pitch=-2&t=${times[0][1]}`);
  await force("l1"); await p.waitForFunction((w) => { const P = window.__game.props; return w.every((k) => P.kinds.get(k)?.tree); }, Object.values(want), { timeout: 9000 }).catch(() => p.evaluate((w) => w.filter((k) => !window.__game.props.kinds.get(k)?.tree), Object.values(want)).then((l) => console.log("late", l.join(" "))));
  await force("far"); await p.waitForTimeout(2500); console.log("round", b, Object.keys(want).length, T());
  await round(n, `b${b}`);
}
await b.close(); console.log("end", T());
