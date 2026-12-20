// The sound in the real game: does it begin with the first click, what do her feet and the coupe set off, what does the page's own thread spend on it, with or without a just-in-time compiler.
//   tools/gpu.sh node tools/sound/ingame.mjs <repo> <url> [jit]
import { createRequire } from "node:module";
const [repo, url, jit] = process.argv.slice(2);
if (!process.env.GPU_JOB) process.exit(2);
const { chromium } = createRequire(repo + "/package.json")("playwright-core");
const b = await chromium.launch({ channel: "chromium", headless: true, args: ["--use-angle=vulkan", "--enable-angle-features=preferDeviceLocalMemoryHostVisible", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu", ...(jit ? [] : ["--js-flags=--jitless"])] });
try {
  const p = await b.newPage({ viewport: { width: 1280, height: 720 } }), wait = (ms) => p.waitForTimeout(ms);
  p.on("pageerror", (e) => console.log("[pageerror]", String(e.stack ?? e.message).slice(0, 400)));
  p.on("console", (m) => { if (m.type() !== "log" && !/404|GPU stall/.test(m.text())) console.log(`[${m.type()}]`, m.text().slice(0, 300)); });
  await p.goto(url, { waitUntil: "commit" });
  await p.waitForFunction(() => window.__street > 0 && window.__game?.player?.walker, null, { timeout: 200000 });
  const state = () => p.evaluate(() => { const s = window.__game.sound, m = s.mix; return m ? `${s.ctx.state} at ${s.ctx.currentTime.toFixed(1)} s, ${s.ctx.sampleRate} Hz, latency ${(s.ctx.baseLatency * 1000).toFixed(0)}+${(s.ctx.outputLatency * 1000).toFixed(0)} ms, steps ${!!m.feet}, coupe ${!!m.coupe}, town ${!!m.town}, ${s.trouble}` : "nothing yet"; });
  console.log("before a click:", await state());
  await p.mouse.click(640, 360); const t = Date.now();
  await p.waitForFunction(() => window.__game.sound.trouble || window.__game.sound.mix?.whole, null, { timeout: 90000 }).catch(() => console.log("not all came"));
  console.log("after the click:", await state(), `, all there after ${((Date.now() - t) / 1000).toFixed(1)} s`);
  await p.evaluate(() => {
    const G = window.__game, s = G.sound, m = s.mix, a = s.ctx.createAnalyser(), x = new Float32Array(a.fftSize = 8192), frame = s.frame.bind(s), W = (window.__s = { n: 0, ms: 0, most: 0, steps: [], loud: [], over: 0 });
    m.desk.out.connect(a);
    s.frame = (dt, there) => { const t = performance.now(); frame(dt, there); const d = performance.now() - t; W.n++; W.ms += d; if (d > W.most) W.most = d; if (d > 1) W.over++; };
    const step = m.feet.piece.bind(m.feet); m.feet.piece = (name, gain, ...r) => { if (name !== "cloth") W.steps.push(`${s.ctx.currentTime.toFixed(2)} ${name} ${gain.toFixed(2)}`); step(name, gain, ...r); };
    W.cars = 0; W.came = ""; W.others = {}; W.far = 0;
    const pass = m.others?.pieces, play = pass?.play.bind(pass); if (pass) pass.play = (shots, name, gain, rate, pan, wait) => { W.others[name] = (W.others[name] ?? 0) + 1; W.wait = Math.max(W.wait ?? 0, wait); play(shots, name, gain, rate, pan, wait); };
    setInterval(() => { W.cars = Math.max(W.cars, m.cars?.count ?? 0); for (const w of [m.town, m.cars]) if (w?.last) { W.came += w.last + ", "; w.last = ""; } }, 200);
    setInterval(() => { a.getFloatTimeDomainData(x); let q = 0, k = 0; for (const v of x) { q += v * v; k = Math.max(k, Math.abs(v)); } W.loud.push(`${(10 * Math.log10(q / x.length + 1e-12)).toFixed(0)}/${(20 * Math.log10(k + 1e-9)).toFixed(0)}`); }, 1000);
  });
  const part = async (name, keys, ms) => {
    await p.evaluate(() => { const W = window.__s; W.n = W.ms = W.most = W.over = 0; W.steps = []; W.loud = []; W.cars = 0; W.came = ""; W.others = {}; });
    for (const k of keys) await p.keyboard.down(k); await wait(ms); for (const k of keys) await p.keyboard.up(k);
    const r = await p.evaluate(() => ({ ...window.__s, people: window.__game.crowd?.people ?? 0, gear: window.__game.sound.gear, v: window.__game.drive.car.speed }));
    console.log(`${name}: ${r.n} frames, ${(r.ms / r.n).toFixed(3)} ms a frame, worst ${r.most.toFixed(1)}, over 1 ms ${r.over}; rms/peak each second ${r.loud.join(" ")}; cars heard at once ${r.cars}; steps of others ${Object.entries(r.others).map((e) => e.join(" ")).join(", ") || "none"} of ${r.people} people; came ${r.came || "nothing"}${r.gear ? `; gear ${r.gear}, ${(r.v * 3.6).toFixed(0)} km/h` : ""}${r.steps.length ? `\n   ${r.steps.length} steps: ${r.steps.slice(0, 14).join(", ")}` : ""}`);
  };
  await part("standing", [], 3000); await part("walking", ["KeyW"], 5000); await part("running", ["ShiftLeft", "KeyW"], 5000);
  await p.keyboard.press("KeyF"); await part("getting in", [], 4000); await part("driving", ["KeyW"], 7000); await part("rolling", [], 3000); await part("braking", ["KeyS"], 2000);
  await p.keyboard.press("KeyM"); await wait(700); console.log("M:", await state()); await p.keyboard.press("KeyM"); await wait(500); console.log("M again:", await state());
  console.log("here:", await p.evaluate(() => { const t = window.__game.sound.mix.town; return t?.map ? Object.entries({ close: 0, towers: 1, near: 2, roar: 3, green: 4, high: 5, wires: 6, cable: 7, bars: 8, bay: 9, peak: 10 }).map(([k, i]) => `${k} ${t.here[i].toFixed(2)}`).join(", ") : ""; }), "samples", await p.evaluate(() => { let n = 0; for (const s of window.__game.sound.mix.bank.all.values()) n += s.buffer.length * s.buffer.numberOfChannels; return `${(n * 4 / 1e6).toFixed(0)} MB unpacked`; }));
  console.log("remembered:", await p.evaluate(() => localStorage.getItem("sf.muted")));
} finally { await b.close(); }
