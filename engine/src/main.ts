/** The page of the new engine: loads one scene, lets one walk through it, and gathers light while one stands still. */
import { openCard, Renderer, usual, type View } from "./renderer";
import { loadScene } from "./scene";
import { Live } from "./live";
import { Movers } from "./movers";
import { fetchPacked } from "./packed";
import { mark } from "./mark";
import { opening } from "./opening";
import { sight } from "./sight";
import { spent, timed } from "./gauge";
import { coupe } from "./moves/coupe";
import { road } from "./road";
import { Sound } from "./sound";

const q = new URLSearchParams(location.search), $ = (id: string) => document.getElementById(id)!;
const num = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);
const ORIGIN = [830, 0, 2135];
declare global { interface Window { __engine?: unknown; __failed?: string } }

function bar(share: number, what: string) { ($("fill") as HTMLElement).style.width = `${Math.round(share * 100)}%`; $("what").textContent = `${what} ${Math.round(share * 100)} %`; }

async function main() {
  const { device, adapter } = await openCard(); const errors: string[] = [];
  device.addEventListener("uncapturederror", (e) => { const m = (e as GPUUncapturedErrorEvent).error.message; if (errors.length < 8) { errors.push(m); console.error("card:", m.slice(0, 1200)); } });
  void device.lost.then((i) => { console.error("card lost:", i.message); $("what").textContent = `The graphics card stopped: ${i.message}. Reload the page.`; $("load").hidden = false; });
  const named = q.get("scene"), base = named ? (named.includes("/") ? named : `scene/${named}`) : import.meta.env.PROD ? "columbus" : "scene/columbus", t0 = performance.now();
  // the programs are compiled while the city comes over the line
  const families = await fetch(`${base}/families.json`).then((r) => (r.ok ? (r.json() as Promise<string[]>) : Promise.reject())).catch(async () => ((await (await fetchPacked(`${base}/scene.json`)).json()) as { families: string[] }).families), r = new Renderer(device, families); let ready = false; let share = 0;
  const live = new Live(r), programs = Promise.all([r.start(() => undefined), live.start()]).then(() => { ready = true; }), scene = await loadScene(device, base, (s, w) => { share = s; bar(s * 0.97, w); }); r.place(scene); void share;
  if (!ready) bar(0.98, "programs"); await programs;
  const canvas = $("view") as HTMLCanvasElement, ctx = canvas.getContext("webgpu")!, still = q.has("still");
  const size = () => { const w = q.has("w") ? num("w", 1600) : Math.round((innerWidth * devicePixelRatio) / 8) * 8, h = q.has("h") ? num("h", 900) : Math.round(innerHeight * devicePixelRatio); canvas.width = w; canvas.height = h; ctx.configure({ device, format: "rgba8unorm", usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT }); r.resize(w, h); };
  size(); addEventListener("resize", size);
  const v: View = { ...usual, x: num("x", 797) - ORIGIN[0], z: num("z", 2193) - ORIGIN[2], y: num("y", 12), yaw: num("yaw", 135), pitch: num("pitch", 2), fov: num("fov", 47), hour: num("t", 17), cloud: num("cloud", 0.15), kind: num("kind", 2), wet: num("wet", 0), ev: num("ev", 0), focus: num("focus", 14), lens: num("lens", 0), bounces: num("bounces", 6), mist: num("mist", 0.35) };
  const movers = new Movers(r); await movers.start(base, () => v.hour); live.movers = movers; live.share = num("share", 0.667); live.thrift = num("thrift", 1);
  console.log(`ready after ${((performance.now() - t0) / 1000).toFixed(1)} s: ${(scene.json.tris / 1e6).toFixed(2)} M triangles, ${(scene.bytes / 1e6).toFixed(0)} MB, ${adapter.info.vendor} ${adapter.info.architecture}`);
  const floor = new Float32Array(await (await fetch(`${base}/ground.bin`)).arrayBuffer());
  /** height of the ground, scene coordinates */
  const ground = (x: number, z: number) => {
    const a = Math.min(511.99, Math.max(0, x / 2 + 256)), b = Math.min(511.99, Math.max(0, z / 2 + 256)), i = Math.floor(a), k = Math.floor(b) * 513 + i, u = a - i, w = b - Math.floor(b);
    return (floor[k] * (1 - u) + floor[k + 1] * u) * (1 - w) + (floor[k + 513] * (1 - u) + floor[k + 514] * u) * w;
  };
  coupe.ground = ground;
  let eye = num("eye", 1.7); if (!q.has("y")) v.y = ground(v.x, v.z) + eye;
  const picture = async (type: string) => { r.develop(); const g = await r.grab(), c = new OffscreenCanvas(g.w, g.h); c.getContext("2d")!.putImageData(new ImageData(g.data, g.w, g.h), 0, 0); const b = new Uint8Array(await (await c.convertToBlob({ type, quality: 0.95 })).arrayBuffer()); let s = ""; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode(...b.subarray(i, i + 32768)); return { data: btoa(s), meter: g.meter, errors }; };
  const stream = scene.stream;
  const api = {
    sight: async (rounds: number) => { r.look(v); await stream!.settle([0, v.y, 0]); return sight(r, new Float32Array(await (await fetch(`${base}/eyes.bin`)).arrayBuffer()), stream!.block, rounds); },
    stream, coupe, opening: async (rounds: number, stray?: number, light?: number, round?: number) => { r.look(v); await stream!.settle([v.x, v.y, v.z]); for (let k = 0; k < 900 && !(k > 60 && scene.pictures!.calm); k++) { live.draw(); await device.queue.onSubmittedWorkDone(); } return opening(r, stream!, v, rounds, stray, light, round); },
    /** what is on the screen just now */ now: async () => { const g = await r.grab(), c = new OffscreenCanvas(g.w, g.h); c.getContext("2d")!.putImageData(new ImageData(g.data, g.w, g.h), 0, 0); const b = new Uint8Array(await (await c.convertToBlob({ type: "image/jpeg", quality: 0.93 })).arrayBuffer()); let s = ""; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode(...b.subarray(i, i + 32768)); return btoa(s); },
    v, r, errors, live, movers, mark: async (rounds: number) => { r.look(v); return mark(r, new Float32Array(await (await fetch(`${base}/eyes.bin`)).arrayBuffer()), rounds); },
    /** The live picture after `frames` frames; `move` is added to the view in each of them. */
    async liveShot(change: Partial<View> & { h?: number; part?: number; share?: number; cut?: number }, frames: number, move: Partial<View> = {}, type = "image/jpeg") {
      const { h, part, share, cut, ...rest } = change; live.cut = cut ?? 0; Object.assign(v, rest); if (change.y === undefined && (h !== undefined || change.x !== undefined)) v.y = ground(v.x, v.z) + (h ?? 1.7); r.part = part ?? 0; if (share) live.share = share; live.forget(); live.times = {}; await stream?.settle([v.x, v.y, v.z]); if (scene.pictures) { r.look(v); for (let k = 0; k < 900 && !(k > 60 && scene.pictures.calm); k++) { live.draw(); await device.queue.onSubmittedWorkDone(); } live.forget(); } const t = performance.now();
      for (let k = 0; k < frames; k++) { movers.step(1 / 60, [v.x, v.y, v.z]); const w = v as unknown as Record<string, number>; if (k) for (const [m, x] of Object.entries(move)) w[m] += x as number; r.look(v); live.draw(k > 4); if (k % 12 === 9) r.develop(); if (k % 2) await device.queue.onSubmittedWorkDone(); } await device.queue.onSubmittedWorkDone(); await new Promise((s) => setTimeout(s, 50)); return { ...(await picture(type)), ms: (performance.now() - t) / frames, times: live.times };
    },
    /** One frame of a ride for a film: the coupe follows `path` (scene x, z) at `speed` (m/s), seen from `view`. */
    async ride(path: [number, number][], speed: number, view: "behind" | "bonnet" | "inside", dt: number, keep = true, set: Partial<View> = {}) {
      const c = coupe.car, h = coupe.hands; Object.assign(v, set); if (c && h) {
        coupe.driving = true; h.read = () => undefined; h.view = view; const p = c.pose, ahead = 5 + Math.max(0, p.speed) * 0.55; let k = 0, best = 1e9; path.forEach((q, i) => { const d = Math.hypot(q[0] - p.x, q[1] - p.z); if (d < best) { best = d; k = i; } }); while (k < path.length - 1 && Math.hypot(path[k][0] - p.x, path[k][1] - p.z) < ahead) k++;
        let turn = Math.atan2(path[k][0] - p.x, path[k][1] - p.z) - p.yaw; turn = Math.atan2(Math.sin(turn), Math.cos(turn)); const want = speed * Math.max(0.35, 1 - Math.abs(turn) * 1.1), over = p.speed - want; h.steer += Math.max(-4 * dt, Math.min(4 * dt, Math.max(-1, Math.min(1, turn * 1.7)) - h.steer)); h.gas = over < 0 ? Math.min(0.7, -over * 0.5 + 0.12) : 0; h.brake = over > 0.8 ? Math.min(0.6, over * 0.2) : 0; h.hand = 0;
      }
      movers.step(dt, [v.x, v.y, v.z]); if (coupe.car && coupe.driving) { const s = coupe.car.camera(view, dt); v.x = s.x; v.y = s.y; v.z = s.z; v.yaw = s.yaw; v.pitch = s.pitch; v.fov = s.fov; } stream?.update([v.x, v.y, v.z], 60e6, v.yaw); r.look(v); live.draw(); if (!keep) return ""; r.develop(); await device.queue.onSubmittedWorkDone(); return (await picture("image/jpeg")).data;
    },
    /** One frame of the live picture as it follows on the last, for films. */
    async frame(change: Partial<View> & { h?: number }, dt: number, warm = 0, keep = true) {
      const { h, ...rest } = change; Object.assign(v, rest); if (h !== undefined) v.y = ground(v.x, v.z) + h; r.look(v); if (warm) await stream?.settle([v.x, v.y, v.z]); else stream?.update([v.x, v.y, v.z]); for (let k = 0; k <= warm; k++) { movers.step(dt, [v.x, v.y, v.z]); live.draw(); if (k % 12 === 9) r.develop(); if (k % 4 === 3) await device.queue.onSubmittedWorkDone(); } return keep ? (await picture("image/jpeg")).data : "";
    },
    async shot(change: Partial<View> & { h?: number }, passes: number, type = "image/jpeg") {
      const { h, ...rest } = change; Object.assign(v, rest); if (change.y === undefined && (h !== undefined || change.x !== undefined)) v.y = ground(v.x, v.z) + (h ?? 1.7); r.look(v); await r.reference(); await stream?.settle([v.x, v.y, v.z]); movers.step(0, [v.x, v.y, v.z]); if (scene.pictures) for (let k = 0; k < 900 && !(k > 60 && scene.pictures.calm); k++) { live.draw(); await device.queue.onSubmittedWorkDone(); } r.passes = 0; const t = performance.now(); for (let k = 0; k < passes; k++) { r.pass(); if (k % 4 === 3) await device.queue.onSubmittedWorkDone(); } await device.queue.onSubmittedWorkDone(); const ms = (performance.now() - t) / passes;
      return { ...(await picture(type)), ms };
    },
  };
  window.__engine = api; $("load").hidden = true;
  if (still) return;
  // walk: W A S D, E and Q up and down, drag to look, wheel for the hour
  const keys = new Set<string>(); addEventListener("keydown", (e) => { keys.add(e.code); }); addEventListener("keyup", (e) => keys.delete(e.code)); addEventListener("blur", () => keys.clear());
  canvas.addEventListener("pointermove", (e) => { if (e.buttons) { v.yaw += e.movementX * 0.12; v.pitch = Math.max(-85, Math.min(85, v.pitch - e.movementY * 0.12)); } }); canvas.addEventListener("pointerdown", (e) => canvas.setPointerCapture(e.pointerId));
  canvas.addEventListener("wheel", (e) => { v.hour = (v.hour + e.deltaY * 0.002 + 24) % 24; e.preventDefault(); }, { passive: false });
  const coming = () => { const n = stream!.left().all; return n > 1e5 ? `, ${(n / 1e6).toFixed(0)} MB still to come` : ""; };
  let told = 0, waited = 0, drawn = 0, drawnAt = performance.now(), last = performance.now(), busy = 0, reference = false, hour = v.hour, ms = 16; addEventListener("keydown", (e) => { if (e.code === "KeyR") void r.reference().then(() => { reference = !reference; }); if (/^Digit[0-7]$/.test(e.code)) r.part = Number(e.code[5]); });
  // as many pixels are traced as the card can do in time: watched for a while, changed seldom, for each change starts the picture's memory anew
  const target = num("ms", 11), fixed = q.has("share"); let since = 0; if (!fixed) live.share = 0.5;
  /** what a frame costs the card, as it measures itself or, where it can't, as long as one waits for it */
  const cost = () => live.times.all ?? (live.frame > 20 ? waited / Math.max(1, busy + 1) : 0);
  /** fewer pixels, and with them fewer rays for the light from everywhere */
  const thrifty = () => { if (!q.has("thrift")) live.thrift = live.share > 0.57 ? 1 : live.share > 0.37 ? 2 : 4; }; thrifty();
  const suit = () => {
    const t = cost(); if (fixed || reference || !t || ++since < (t > target * 2 ? 25 : 90)) return; const now = live.share; if (t < target * 1.2 && t > target * 0.65) { since = 0; return; }
    const next = Math.max(0.25, Math.min(0.8, Math.round(now * Math.sqrt(target / t) * 20) / 20)); since = 0; if (Math.abs(next - now) > 0.04) { live.share = next; live.times = {}; } thrifty();
  };
  // F: into the coupe and out of it
  // M: sound, off until somebody wants it
  const sound = new Sound(); addEventListener("keydown", (e) => { if (e.code === "KeyM" && !e.repeat) { sound.on = !sound.on; note = sound.on ? "sound on" : "sound off"; setTimeout(() => { note = ""; }, 1500); } });
  let note = ""; const usualFov = v.fov, enter = () => { const car = coupe.car; if (!car || (!coupe.driving && !movers.here("coupe"))) { note = "the coupe is still on its way"; setTimeout(() => { note = ""; }, 4000); return; } coupe.driving = !coupe.driving; if (!coupe.driving) { const p = car.pose; v.x = p.x - Math.cos(p.yaw) * 1.9; v.z = p.z + Math.sin(p.yaw) * 1.9; eye = 1.7; v.yaw = (p.yaw * 180) / Math.PI; v.pitch = 0; v.fov = usualFov; } keys.clear(); };
  addEventListener("keydown", (e) => { if (e.code === "KeyF" && !e.repeat) enter(); });
  const frame = () => {
    requestAnimationFrame(frame); if (busy > (cost() > 14 ? 0 : 1)) return; busy++; drawn++; const now = performance.now(), dt = Math.min(0.1, (now - last) / 1000); last = now;
    if (!coupe.driving) {
      const f = (keys.has("KeyW") ? 1 : 0) - (keys.has("KeyS") ? 1 : 0), s = (keys.has("KeyD") ? 1 : 0) - (keys.has("KeyA") ? 1 : 0), up = (keys.has("KeyE") ? 1 : 0) - (keys.has("KeyQ") ? 1 : 0), k = dt * (keys.has("ShiftLeft") ? 25 : 4), a = (v.yaw * Math.PI) / 180;
      v.x += (Math.sin(a) * f + Math.cos(a) * s) * k; v.z += (Math.cos(a) * f - Math.sin(a) * s) * k; eye = Math.max(0.3, eye + up * k); v.y = ground(v.x, v.z) + eye;
    }
    if (!reference) { timed("move", () => movers.step(dt, [v.x, v.y, v.z])); if (coupe.driving) { const c = coupe.car!.camera(coupe.hands!.view, dt); v.x = c.x; v.y = c.y; v.z = c.z; v.yaw = c.yaw; v.pitch = c.pitch; v.fov = c.fov; } }
    timed("stream", () => stream?.update([v.x, v.y, v.z], stream.gentle, v.yaw)); timed("look", () => r.look(v)); if (reference) r.pass(); else { timed("sky", () => r.skyTick(dt)); timed("draw", () => live.draw(true)); suit(); } timed("develop", () => r.develop(ctx.getCurrentTexture())); const sent = performance.now(); void device.queue.onSubmittedWorkDone().then(() => { busy--; waited = performance.now() - sent; }); ms = ms * 0.95 + dt * 50; hour = v.hour;
    if (sound.on) timed("sound", () => sound.step(dt, [v.x, v.y, v.z], v.yaw, coupe.driving ? coupe.car : null, road, { hour: v.hour, mist: v.mist, rain: v.wet, wind: 3 }));
    if (++told % 6) return; const clockText = `${Math.floor(hour)}:${String(Math.floor((hour % 1) * 60)).padStart(2, "0")}`, how = reference ? `reference, ${r.passes} paths a pixel` : `${(1000 / ms).toFixed(0)} pictures a second, card ${(live.times.all ?? 0).toFixed(1)} ms, ${live.w} x ${live.h} traced${stream ? `, ${(stream.drawn.triangles / 1e6).toFixed(1)} M triangles${coming()}` : ""}`;
    $("info").textContent = note ? note : coupe.driving ? `${Math.abs(coupe.car!.pose.speed * 2.23694).toFixed(0)} mph  ·  W S gas and brake, A D steer, Space hand brake, C camera, L lamps, Q E blinkers, F get out, M sound  ·  ${how}  ·  ${clockText}` : `${how}  ·  ${clockText}  ·  W A S D walk, Shift fast, drag to look, wheel for the hour, F into the red coupe, M sound, R for the reference`;
  };
  r.play(); if (scene.pictures) scene.pictures.hurry = false; frame();
  // tells the server how it runs here: numbers only. Frames that came late are listed with what was done in them, and a very late one is told at once
  const paces: number[] = [], slow: Record<string, number>[] = []; let lastT = performance.now(), cried = 0;
  const tick = () => { const now = performance.now(), ms = now - lastT; lastT = now; requestAnimationFrame(tick); if (document.hidden) return; paces.push(ms); if (ms > 45) { slow.push({ ms: Math.round(ms), card: Math.round(waited), ...Object.fromEntries(Object.entries(spent).filter(([, t]) => t > 1).map(([k, t]) => [k, Math.round(t)])), left: Math.round(stream ? stream.left().all / 1e6 : 0), pics: scene.pictures?.left ?? 0 }); if (ms > 400 && now - cried > 4000) { cried = now; pace("engine-slow"); } } for (const k in spent) delete spent[k]; }; tick();
  const tell = (what: string, more: object) => { void fetch("/report", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ what, ...more }), keepalive: true }).catch(() => undefined); };
  const L = adapter.limits; tell("engine-start", { loaded: Math.round(performance.now() - t0), card: `${adapter.info.vendor} ${adapter.info.architecture}`, size: [canvas.width, canvas.height], limits: { sampled: L.maxSampledTexturesPerShaderStage, storage: L.maxStorageBuffersPerShaderStage, binding: L.maxStorageBufferBindingSize, buffer: L.maxBufferSize }, features: [...adapter.features].join(" "), errors });
  // how fast this browser runs plain script: some do without a compiler
  let x = 0; const t1 = performance.now(); for (let i = 0; i < 1e6; i++) x = (x * 31 + i) % 1000003; const script = Math.round((performance.now() - t1) * 10) / 10 + (x < 0 ? 1 : 0);
  function pace(what: string) { if (!paces.length) return; const p = paces.splice(0).sort((a, b) => a - b), q = (x: number) => Math.round(p[Math.floor((p.length - 1) * x)] * 10) / 10; const t = performance.now(), fps = Math.round((drawn * 10000) / Math.max(1, t - drawnAt)) / 10; drawn = 0; drawnAt = t; tell(what, { fps, left: [Math.round((stream?.left().all ?? 0) / 1e6), scene.pictures?.left ?? 0], n: p.length, median: q(0.5), p95: q(0.95), worst: q(1), slow: slow.splice(0).sort((a, b) => b.ms - a.ms).slice(0, 8), rates: stream?.gauge.rates, script, card: Object.fromEntries(Object.entries(live.times).map(([k, v]) => [k, Math.round(v * 100) / 100])), traced: [live.w, live.h], size: [canvas.width, canvas.height], hour: v.hour, at: [Math.round(v.x + ORIGIN[0]), Math.round(v.z + ORIGIN[2]), Math.round(v.yaw), coupe.driving ? 1 : 0], errors }); }
  setInterval(() => pace("engine-pace"), 10000); addEventListener("pagehide", () => pace("engine-pace"));
}
main().catch((e: Error) => { console.error(e.message); void fetch("/report", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ what: "engine-failed", why: e.message.slice(0, 1500) }) }).catch(() => undefined); window.__failed = e.message; $("load").hidden = false; $("what").textContent = e.message; });
