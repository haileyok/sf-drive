/** The page of the new engine: loads one scene, lets one walk through it, and gathers light while one stands still. */
import { Glow } from "./glow";
import { openCard, Renderer, usual, type View } from "./renderer";
import { loadScene } from "./scene";
import { Live } from "./live";
import { Movers } from "./movers";
import { MOST } from "./figures";
import { Her, NEAR } from "./her";
import { START } from "./start";
import { fetchPacked } from "./packed";
import { mark } from "./mark";
import { bench } from "./bench";
import { opening } from "./opening";
import { sight } from "./sight";
import { spent, timed } from "./gauge";
import { coupe } from "./moves/coupe";
import { road } from "./road";
import { Sound } from "./sound";
import { where } from "./where";
import { Menu, eyeFor, startPlace, type Place } from "./places";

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
  const live = new Live(r), programs = Promise.all([r.start(() => undefined), live.start()]).then(() => { ready = true; }), scene = await loadScene(device, base, (s, w) => { share = s; bar(s * 0.97, w); }); await Promise.race([r.made, programs]); r.place(scene); void share;
  if (!ready) bar(0.98, "programs"); await programs; if (q.has("still") || q.has("means")) await live.full; void (q.has("means") ? live.findMeans(true) : live.full.then(() => live.findMeans())).catch((e: Error) => console.error("the materials' colours:", e.message));
  const canvas = $("view") as HTMLCanvasElement, ctx = canvas.getContext("webgpu")!, still = q.has("still");
  const size = () => { /* more than 4K the browser enlarges: there the card's time is better spent on traced pixels */ const f = Math.min(1, Math.sqrt(num("pixels", 6e6) / Math.max(1, innerWidth * innerHeight * devicePixelRatio ** 2))) * devicePixelRatio, w = q.has("w") ? num("w", 1600) : Math.round((innerWidth * f) / 8) * 8, h = q.has("h") ? num("h", 900) : Math.round(innerHeight * f); canvas.width = w; canvas.height = h; ctx.configure({ device, format: "rgba8unorm", usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT }); r.resize(w, h); };
  size(); addEventListener("resize", size);
  const v: View = { ...usual, x: num("x", START.x) - ORIGIN[0], z: num("z", START.z) - ORIGIN[2], y: num("y", 12), yaw: num("yaw", START.yaw), pitch: num("pitch", 2), fov: num("fov", 47), hour: num("t", 8.1), cloud: num("cloud", 0.3), kind: num("kind", -1), wet: num("wet", 0), ev: num("ev", 0), focus: num("focus", 14), lens: num("lens", 0), bounces: num("bounces", 6), mist: num("mist", 0.15) };
  // the ground and walls of the tiles round one, for her and the coupe (where.ts), if the scene has them; `?at=` (places.ts) says where the coupe waits
  const tiles = await where.start(base); if (tiles) where.update(v.x, v.z); const spot = startPlace()?.car; if (spot) coupe.wait(spot[0] - ORIGIN[0], spot[1] - ORIGIN[2], (spot[2] * Math.PI) / 180);
  if (!q.has("noglow")) { live.glow = new Glow(r); const lit = () => void live.glow!.start(base).catch((e: Error) => console.error("the far lamps:", e.message)), t1 = performance.now(), look = () => { const l = scene.stream?.left(); /* 2.4 MB nobody sees by day: after the street, unless it is dark */ if (still || !l || r.dark > 0.05 || (l.near + l.fine < 1e6 && performance.now() - t1 > 6000)) lit(); else setTimeout(look, 1000); }; setTimeout(look, still ? 0 : 1500); } const movers = new Movers(r); await movers.start(base, () => v.hour); live.movers = movers; live.share = num("share", 0.667); live.thrift = num("thrift", 1); live.whole = !q.has("splat");
  console.log(`ready after ${((performance.now() - t0) / 1000).toFixed(1)} s: ${(scene.json.tris / 1e6).toFixed(2)} M triangles, ${(scene.bytes / 1e6).toFixed(0)} MB, ${adapter.info.vendor} ${adapter.info.architecture}`);
  const floor = new Float32Array(await (await fetch(`${base}/ground.bin`)).arrayBuffer());
  /** height of the ground, scene coordinates: the tiles' where they are there, else the scene's round the block, else the last found */
  let lastGround = 0; const ground = (x: number, z: number) => {
    if (tiles) { const h = where.height(x, z); if (h === h) return (lastGround = h); if (Math.abs(x) > 510 || Math.abs(z) > 510) return lastGround; }
    const a = Math.min(511.99, Math.max(0, x / 2 + 256)), b = Math.min(511.99, Math.max(0, z / 2 + 256)), i = Math.floor(a), k = Math.floor(b) * 513 + i, u = a - i, w = b - Math.floor(b);
    return (floor[k] * (1 - u) + floor[k + 1] * u) * (1 - w) + (floor[k + 513] * (1 - u) + floor[k + 514] * u) * w;
  };
  coupe.ground = ground; if (tiles) { r.tunnel = (x, y, z) => where.tunnel(x, y, z); r.bore = () => where.axis(); }
  // her whom one plays, if the city has her: she stands before the first view
  if (q.has("still")) await movers.arriving;
  const her = movers.folk?.people.some((p) => p.name === "her") && coupe.solid && coupe.floor ? new Her(coupe.floor, coupe.solid, movers.folk as unknown as ConstructorParameters<typeof Her>[2]) : null, walk = { ahead: 0, side: 0, run: false };
  if (her) {
    const a = (v.yaw * Math.PI) / 180; her.place(v.x + Math.sin(a) * 3 + Math.cos(a) * 0.6, v.z + Math.cos(a) * 3 - Math.sin(a) * 0.6, a);
    movers.guest = (put, dt) => {
      const R = road.her; R.on = !coupe.driving; if (coupe.driving) return; if (!where.open(her.x, her.z)) { her.put(put, MOST - 1); return; } /* she waits for the ground under her */ const S = coupe.solid!, c = coupe.car, k = S.carCount;                      // the parked coupe stands in her way like any car
      if (c && k < S.cars.length / 8) { const p = c.pose, L = c.layout, s = Math.sin(p.yaw), q = Math.cos(p.yaw), o = k * 8; /* (it stays among them for her camera; coupe.ts sets them anew in the next step) */ S.cars[o] = p.x + s * L.centre; S.cars[o + 1] = p.z + q * L.centre; S.cars[o + 2] = L.size[2]; S.cars[o + 3] = L.size[0]; S.cars[o + 4] = q; S.cars[o + 5] = s; S.cars[o + 6] = 0; S.cars[o + 7] = 0; S.carY[k] = p.y; S.carCount = k + 1; }
      her.step(dt, walk); her.put(put, MOST - 1); R.x = her.x; R.y = her.y; R.z = her.z; R.hx = Math.sin(her.yaw); R.hz = Math.cos(her.yaw); R.v = her.speed; R.vx = R.hx * her.speed; R.vz = R.hz * her.speed;
    };
  }
  if (tiles && (q.has("x") || Math.abs(v.x) > 500 || Math.abs(v.z) > 500)) await where.settle(v.x, v.z);      // elsewhere than round the first view nobody knows how high the ground is before its tile has come
  // an address with a spot of its own may name one in a house: then the nearest one in the street
  if (her && tiles && q.has("x") && !q.has("still") && !q.has("y")) { const c = her.free(v.x, v.z, 80, (x, z) => { const k = where.kind(x, z), g = her.height(x, z); return k >= 1 && k <= 3 && coupe.solid!.query(x, z, 0, 1, 0.9, 0.9, g + 0.2, g + 2, 1) === 0; }); if (c && Math.hypot(c[0] - v.x, c[1] - v.z) > 0.5) { v.x = c[0]; v.z = c[1]; } const a = (v.yaw * Math.PI) / 180, h = her.free(v.x + Math.sin(a) * 3 + Math.cos(a) * 0.6, v.z + Math.cos(a) * 3 - Math.sin(a) * 0.6, 20); if (h) her.place(h[0], h[1], a); }
  let eye = num("eye", 1.7); if (!q.has("y")) v.y = ground(v.x, v.z) + eye;
  const picture = async (type: string) => { r.develop(); const g = await r.grab(), c = new OffscreenCanvas(g.w, g.h); c.getContext("2d")!.putImageData(new ImageData(g.data, g.w, g.h), 0, 0); const b = new Uint8Array(await (await c.convertToBlob({ type, quality: 0.95 })).arrayBuffer()); let s = ""; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode(...b.subarray(i, i + 32768)); return { data: btoa(s), meter: g.meter, errors }; };
  const stream = scene.stream;
  const api = {
    /** the colour of every material on the whole (wgsl/means.wgsl), for tools/matmeans.mjs */ matmeans: async () => { const n = scene.json.materials.length, size = n * 128, b = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), e = device.createCommandEncoder(); e.copyBufferToBuffer(scene.words, scene.at.mats * 16, b, 0, size); device.queue.submit([e.finish()]); await b.mapAsync(GPUMapMode.READ); const u = new Uint32Array(b.getMappedRange()); return Array.from({ length: n }, (_, k) => u[k * 32 + 19]); },
    sight: async (at: [number, number], eyes: string, rounds: number) => { const b = Uint8Array.from(atob(eyes), (c) => c.charCodeAt(0)); v.x = at[0]; v.z = at[1]; r.look(v); await stream!.settle([at[0], v.y, at[1]]); return sight(r, new Float32Array(b.buffer), [at[0] - 128, at[1] - 128, at[0] + 128, at[1] + 128], rounds); },
    stream, coupe, opening: async (rounds: number, stray?: number, light?: number, round?: number) => { r.look(v); await stream!.settle([v.x, v.y, v.z]); for (let k = 0, t0 = performance.now(); performance.now() - t0 < 40000 && !(k > 60 && scene.pictures!.calm); k++) { live.draw(); await device.queue.onSubmittedWorkDone(); } return opening(r, stream!, v, rounds, stray, light, round); },
    /** what is on the screen just now */ now: async () => { const g = await r.grab(), c = new OffscreenCanvas(g.w, g.h); c.getContext("2d")!.putImageData(new ImageData(g.data, g.w, g.h), 0, 0); const b = new Uint8Array(await (await c.convertToBlob({ type: "image/jpeg", quality: 0.93 })).arrayBuffer()); let s = ""; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode(...b.subarray(i, i + 32768)); return btoa(s); },
    v, r, errors, live, movers, her, walk, where, mark: async (rounds: number) => { r.look(v); return mark(r, new Float32Array(await (await fetch(`${base}/eyes.bin`)).arrayBuffer()), rounds); },
    /** The live picture after `frames` frames; `move` is added to the view in each of them. */
    async liveShot(change: Partial<View> & { h?: number; part?: number; share?: number; cut?: number }, frames: number, move: Partial<View> = {}, type = "image/jpeg") {
      const { h, part, share, cut, ...rest } = change; live.cut = cut ?? 0; Object.assign(v, rest); if (change.y === undefined && (h !== undefined || change.x !== undefined)) v.y = ground(v.x, v.z) + (h ?? 1.7); r.part = part ?? 0; if (share) live.share = share; live.forget(); live.times = {}; await stream?.settle([v.x, v.y, v.z]); if (scene.pictures) { r.look(v); for (let k = 0, t0 = performance.now(); performance.now() - t0 < 40000 && !(k > 60 && scene.pictures.calm); k++) { live.draw(); await device.queue.onSubmittedWorkDone(); } live.forget(); } const t = performance.now();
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
      const { h, ...rest } = change; Object.assign(v, rest); if (change.y === undefined && (h !== undefined || change.x !== undefined)) v.y = ground(v.x, v.z) + (h ?? 1.7); r.look(v); await r.reference(); await stream?.settle([v.x, v.y, v.z]); movers.step(0, [v.x, v.y, v.z]); if (scene.pictures) for (let k = 0, t0 = performance.now(); performance.now() - t0 < 40000 && !(k > 60 && scene.pictures.calm); k++) { live.draw(); await device.queue.onSubmittedWorkDone(); } r.passes = 0; const t = performance.now(); for (let k = 0; k < passes; k++) { r.pass(); if (k % 4 === 3) await device.queue.onSubmittedWorkDone(); } await device.queue.onSubmittedWorkDone(); const ms = (performance.now() - t) / passes;
      return { ...(await picture(type)), ms };
    },
  };
  window.__engine = api; $("load").hidden = true;
  if (still) return;
  // on foot: W A S D and the mouse (a click takes it, Esc gives it back), Shift runs. V: the camera by itself, then W A S D, E and Q up and down, drag to look. Wheel for the hour
  let free = !her, begun = false, blend = 1, ahead = 0, side = 0; const from: number[] = [], held = () => { from.splice(0, 6, v.x, v.y, v.z, v.yaw, v.pitch, v.fov); blend = 0; }, onFoot = () => !!her && !free && !coupe.driving;
  /** The view goes over from where it was to `c` in a good half second. */
  const over = (c: { x: number; y: number; z: number; yaw: number; pitch: number; fov: number }, dt: number) => {
    blend = Math.min(1, blend + dt / 0.6); const t = blend * blend * (3 - 2 * blend), m = (a: number, b: number) => a + (b - a) * t; if (blend >= 1) { v.x = c.x; v.y = c.y; v.z = c.z; v.yaw = c.yaw; v.pitch = c.pitch; v.fov = c.fov; return; }
    v.x = m(from[0], c.x); v.y = m(from[1], c.y); v.z = m(from[2], c.z); v.yaw = from[3] + (((c.yaw - from[3] + 540) % 360 + 360) % 360 - 180) * t; v.pitch = m(from[4], c.pitch); v.fov = m(from[5], c.fov);
  };
  const begin = () => { if (!begun && onFoot()) { begun = true; held(); } };
  addEventListener("keydown", (e) => { if (e.code === "KeyV" && !e.repeat && her && !coupe.driving) { free = !free; if (free) { eye = Math.max(0.3, v.y - ground(v.x, v.z)); v.fov = usualFov; document.exitPointerLock(); } else { begun = true; held(); } keys.clear(); } });
  const keys = new Set<string>(); addEventListener("keydown", (e) => { keys.add(e.code); }); addEventListener("keyup", (e) => keys.delete(e.code)); addEventListener("blur", () => keys.clear());
  canvas.addEventListener("pointermove", (e) => { if (onFoot()) { if (document.pointerLockElement === canvas || e.buttons) { begin(); her!.look(e.movementX * 0.0024, -e.movementY * 0.0024); } return; } if (e.buttons && !coupe.driving) { v.yaw += e.movementX * 0.12; v.pitch = Math.max(-85, Math.min(85, v.pitch - e.movementY * 0.12)); } }); canvas.addEventListener("pointerdown", (e) => { if (onFoot() && e.pointerType === "mouse") void Promise.resolve(canvas.requestPointerLock()).catch(() => canvas.setPointerCapture(e.pointerId)); else canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("wheel", (e) => { v.hour = (v.hour + e.deltaY * 0.002 + 24) % 24; e.preventDefault(); }, { passive: false });
  // The day goes on by itself, an hour a minute, the dead of night twice as fast; P stops it, [ and ] go an hour back and on. An address with an hour in it (?t=) stands still, for pictures.
  let note = ""; let runs = !q.has("t") || q.has("clock"), hourWas = v.hour;
  addEventListener("keydown", (e) => { if (e.code === "KeyP" && !e.repeat) { runs = !runs; note = runs ? "the day goes on" : "the clock stands still"; setTimeout(() => { note = ""; }, 1500); } if (e.code === "BracketLeft" || e.code === "BracketRight") v.hour = (v.hour + (e.code === "BracketLeft" ? 23 : 1)) % 24; });
  /** Moves the clock; after a leap the light that is remembered is that of another hour and goes. */
  const clock = (dt: number) => { if (runs) v.hour = (v.hour + (dt / 60) * (v.hour > 23 || v.hour < 4.5 ? 2 : 1)) % 24; const leap = Math.abs(((v.hour - hourWas + 36) % 24) - 12); if (leap > 0.02 + dt * 0.1) lept += leap; else if (lept && lept < 0.3) lept = 0; if (lept >= 0.3) { live.forget(); lept = 0; } hourWas = v.hour; }; let lept = 0;
  const coming = () => { const n = stream!.left().all; return n > 1e5 ? `, ${(n / 1e6).toFixed(0)} MB still to come${stream!.rate ? ` at ${(stream!.rate / 1e6).toFixed(1)} MB a second` : ""}` : ""; };
  let told = 0, waited = 0, drawn = 0, drawnAt = performance.now(), last = performance.now(), busy = 0, reference = false, hour = v.hour, ms = 16; addEventListener("keydown", (e) => { if (e.code === "KeyR") void r.reference().then(() => { reference = !reference; }); if (/^Digit[0-7]$/.test(e.code)) r.part = Number(e.code[5]); });
  // Pictures come evenly, some sixty a second, whatever the screen does (every second time one of 120 hertz is drawn); as many pixels are traced as the card can do in that time, but never fewer than FLOOR of
  // the finished width. Edges and grain don't depend on it (every pixel is drawn, and the light comes as vectors); what gets softer is what is mirrored. Below that rather fewer pictures, evenly again. Watched for a while, changed seldom: each change starts the memory anew.
  const FLOOR = 0.25, fixed = q.has("share"); let since = 0, beat = 16.7, slower = 0, settled = 0; const beats: number[] = []; if (!fixed) live.share = 0.3;
  /** how many times of the screen one picture stands, and how long that is */
  const every = () => Math.max(1, Math.round(16.7 / beat)) + slower, span = () => every() * beat, goal = () => num("ms", span() * 0.8);
  /** what a frame costs the card, as it measures itself or, where it can't, as long as one waits for it */
  const cost = () => live.times.all ?? (live.frame > 20 ? waited / Math.max(1, busy + 1) : 0);
  /** fewer pixels, and with them fewer rays for the light from everywhere */
  const thrifty = () => { if (!q.has("thrift")) live.thrift = live.share > 0.57 ? 1 : 2; }; thrifty();
  let benching = false; const suit = () => {
    const t = cost(), g = goal(), now = live.share; if (benching || fixed || reference || !t || ++since < (t > g * 1.6 ? 25 : t > g || settled < 3 ? 70 : 240)) return; since = 0;
    // about half of what the smallest picture costs doesn't depend on how many pixels it has
    const least = t / (0.5 + 0.5 * (now / FLOOR) ** 2); if (now < FLOOR + 0.01 && t > span() * 0.95 && span() < 32) { slower++; live.times = {}; return; } if (slower && least < (span() - beat) * 0.75) { slower--; live.times = {}; return; }
    if (t < g * 1.1 && t > g * 0.8) { settled++; return; } const next = Math.max(FLOOR, Math.min(0.8, Math.round(FLOOR * Math.sqrt(Math.max(1, (g / least - 0.5) / 0.5)) * 40) / 40)); if (Math.abs(next - now) > 0.02) { live.share = next; live.times = {}; thrifty(); } else settled++;
  };
  // F: into the coupe and out of it
  // M: sound, off until somebody wants it
  const sound = new Sound(); addEventListener("keydown", (e) => { if (e.code === "KeyM" && !e.repeat) { sound.on = !sound.on; note = sound.on ? "sound on" : "sound off"; setTimeout(() => { note = ""; }, 1500); } });
  let padY = false; const usualFov = v.fov, enter = () => { const car = coupe.car; if (!car || (!coupe.driving && !movers.here("coupe"))) { note = "the coupe is still on its way"; setTimeout(() => { note = ""; }, 4000); return; } coupe.driving = !coupe.driving; held(); if (coupe.driving) document.exitPointerLock(); else if (her && !free) { const p = car.pose, s = Math.sin(p.yaw), c = Math.cos(p.yaw); begun = true; /* out by the driver's door, by the other one if a wall or a car is there, else where there is room */ const door = (k: number): [number, number] => [p.x - c * k - s * 0.2, p.z + s * k - c * 0.2], [hx, hz] = her.free(...door(1.55), 0.3) ?? her.free(...door(-1.55), 0.3) ?? her.free(...door(1.55), 30) ?? door(1.55); her.place(hx, hz, p.yaw, p.y + 0.5); } else { const p = car.pose; v.x = p.x - Math.cos(p.yaw) * 1.9; v.z = p.z + Math.sin(p.yaw) * 1.9; eye = 1.7; v.yaw = (p.yaw * 180) / Math.PI; v.pitch = 0; v.fov = usualFov; } keys.clear(); };
  addEventListener("keydown", (e) => { if (e.code === "KeyF" && !e.repeat) enter(); });
  // T: the list of known places (places.ts); one goes there on foot, the coupe waits in a lane near by. Until the tiles there have come, they are what is asked for
  let going: { x: number; z: number } | null = null;
  const go = async (p: Place) => {
    const x = p.x - ORIGIN[0], z = p.z - ORIGIN[2], e = eyeFor(p); going = { x, z }; coupe.driving = false; keys.clear(); note = `to ${p.title}`;
    where.update(x, z); await where.settle(x, z); going = null;
    const c = p.car ? { x: p.car[0] - ORIGIN[0], z: p.car[1] - ORIGIN[2], yaw: (p.car[2] * Math.PI) / 180 } : coupe.home; if (c) coupe.wait(c.x, c.z, c.yaw);
    v.x = e.x - ORIGIN[0]; v.z = e.z - ORIGIN[2]; v.yaw = p.yaw; v.pitch = 2; v.fov = usualFov; eye = 1.7; v.y = ground(v.x, v.z) + eye; blend = 1;
    if (her) { her.place(x, z, (p.yaw * Math.PI) / 180); free = false; begun = true; }
    const u = new URL(location.href); for (const k of ["x", "y", "z", "yaw", "pitch"]) u.searchParams.delete(k); u.searchParams.set("at", p.key); history.replaceState(null, "", u);
    setTimeout(() => { note = ""; }, 1500);
  };
  new Menu((p) => void go(p));
  /** where the one who plays is, and how fast: the coupe, her, or the camera by itself */
  const player = (): [number, number, number, number] => { const c = coupe.car; if (going) return [going.x, going.z, 0, 0]; if (coupe.driving && c) return [c.pose.x, c.pose.z, c.vx, c.vz]; if (onFoot()) return [her!.x, her!.z, her!.vx, her!.vz]; return [v.x, v.z, 0, 0]; };
  let ticked = performance.now(); const frame = (now: number) => {
    requestAnimationFrame(frame); const gap = now - ticked; ticked = now; if (gap > 3 && gap < 40) { beats.push(gap); if (beats.length === 60) { beat = beats.sort((a, b) => a - b)[25]; beats.length = 0; } }
    if (now - last < (every() - 0.5) * beat || busy > (cost() > span() ? 0 : 1)) return; busy++; drawn++; const dt = Math.min(0.1, Math.max(0.001, (now - last) / 1000)); last = now;
    if (onFoot()) {
      ahead = (keys.has("KeyW") || keys.has("ArrowUp") ? 1 : 0) - (keys.has("KeyS") || keys.has("ArrowDown") ? 1 : 0); side = (keys.has("KeyD") || keys.has("ArrowRight") ? 1 : 0) - (keys.has("KeyA") || keys.has("ArrowLeft") ? 1 : 0); walk.run = keys.has("ShiftLeft") || keys.has("ShiftRight");
      for (const p of navigator.getGamepads?.() ?? []) { if (!p?.connected || p.mapping !== "standard") continue; const near = (x: number) => (Math.abs(x) < 0.12 ? 0 : x); if (near(p.axes[0]) || near(p.axes[1])) { side = near(p.axes[0]); ahead = -near(p.axes[1]); walk.run = (p.buttons[7]?.value ?? 0) > 0.3 || p.buttons[0]?.pressed; } if (near(p.axes[2]) || near(p.axes[3])) { begin(); her!.look(near(p.axes[2]) * dt * 2.6, -near(p.axes[3]) * dt * 1.8); } const y = !!p.buttons[3]?.pressed; if (y && !padY) enter(); padY = y; break; }
      if (ahead || side) begin(); walk.ahead = ahead; walk.side = side;
    } else if (!coupe.driving) {
      const f = (keys.has("KeyW") ? 1 : 0) - (keys.has("KeyS") ? 1 : 0), s = (keys.has("KeyD") ? 1 : 0) - (keys.has("KeyA") ? 1 : 0), up = (keys.has("KeyE") ? 1 : 0) - (keys.has("KeyQ") ? 1 : 0), k = dt * (keys.has("ShiftLeft") ? 25 : 4), a = (v.yaw * Math.PI) / 180;
      v.x += (Math.sin(a) * f + Math.cos(a) * s) * k; v.z += (Math.cos(a) * f - Math.sin(a) * s) * k; eye = Math.max(0.3, eye + up * k); v.y = ground(v.x, v.z) + eye;
    }
    if (!reference) clock(dt);
    if (tiles) { const [px, pz, pvx, pvz] = player(); where.update(px, pz, pvx, pvz); }
    if (!reference) { road.view.dx = Math.sin((v.yaw * Math.PI) / 180); road.view.dz = Math.cos((v.yaw * Math.PI) / 180); timed("move", () => movers.step(dt, [v.x, v.y, v.z])); if (coupe.driving) over(coupe.car!.camera(coupe.hands!.view, dt), dt); else if (onFoot() && begun) over(her!.camera(dt), dt); }
    live.near = coupe.driving ? coupe.car!.shot.near ?? 0.05 : onFoot() ? (begun ? her!.shot.near ?? NEAR : NEAR) : 0.05;
    if (stream) { stream.lines = canvas.height; const P = scene.pictures; if (P && drawn % 30 === 0) { const l = stream.left(); P.cap = !stream.slow ? 4096 : l.near + l.fine > 1e6 ? 512 : l.all > 2e7 ? 1024 : 4096; P.many = !stream.slow ? 10 : l.near > 2e5 ? 1 : 3; } }
    if (stream) { const v_ = coupe.driving ? Math.abs(coupe.car!.pose.speed) : 0, haste = 1 + Math.max(0, v_ - 5) / (stream.slow || stream.rate < 2e7 ? 7 : 20); stream.haste += (haste - stream.haste) * 0.05; stream.high = drawn % 20 ? stream.high : v.y - ground(v.x, v.z) > 9; }
    if (stream) stream.spare = Math.min(3.5, span() * 0.72 - cost());      // a card with time to spare takes in more
    timed("stream", () => stream?.update([v.x, v.y, v.z], stream.gentle, v.yaw)); timed("look", () => r.look(v)); if (reference) r.pass(); else { timed("sky", () => r.skyTick(dt)); timed("draw", () => live.draw(true)); suit(); } r.shutter = Math.min(0.34, 1 / 200 / dt); timed("develop", () => r.develop(ctx.getCurrentTexture())); const sent = performance.now(); void device.queue.onSubmittedWorkDone().then(() => { busy--; waited = performance.now() - sent; }); ms = ms * 0.95 + dt * 50; hour = v.hour;
    if (sound.on) timed("sound", () => sound.step(dt, [v.x, v.y, v.z], v.yaw, coupe.driving ? coupe.car : null, road, { hour: v.hour, mist: v.mist, rain: v.wet, wind: 3, foot: onFoot() ? her!.foot : 0 }));
    if (++told % 6) return; const clockText = `${Math.floor(hour)}:${String(Math.floor((hour % 1) * 60)).padStart(2, "0")}`, how = reference ? `reference, ${r.passes} paths a pixel` : `${(1000 / ms).toFixed(0)} pictures a second, card ${(live.times.all ?? 0).toFixed(1)} ms, ${live.w} x ${live.h} traced${stream ? `, ${(stream.drawn.triangles / 1e6).toFixed(1)} M triangles${coming()}` : ""}`;
    /* a street ahead still on its way: the coupe slows for it (coupe.ts short()), she stops at its edge */ const held = tiles && (coupe.driving ? coupe.held : onFoot() && [[6, 0], [-6, 0], [0, 6], [0, -6]].some(([a, b]) => where.loading(her!.x + a, her!.z + b))) ? "the street ahead is still loading  ·  " : "";
    $("info").textContent = note ? note : held + (coupe.driving ? `${Math.abs(coupe.car!.pose.speed * 2.23694).toFixed(0)} mph  ·  W S gas and brake, A D steer, Space hand brake, C camera, L lamps, Q E blinkers, F get out, M sound  ·  ${how}  ·  ${clockText}` : `${how}  ·  ${clockText}  ·  ${onFoot() ? "W A S D walk, Shift runs, click and move the mouse to look, V camera by itself" : `W A S D walk, Shift fast, drag to look${her ? ", V back to her" : ""}`}, wheel for the hour, P stops the clock, F into the red coupe, M sound, R for the reference`);
  };
  r.play(); if (scene.pictures) scene.pictures.hurry = false; requestAnimationFrame(frame);
  // tells the server how it runs here: numbers only. Frames that came late are listed with what was done in them, and a very late one is told at once
  const paces: number[] = [], slow: Record<string, number>[] = []; let lastT = performance.now(), cried = 0;
  const tick = () => { const now = performance.now(), ms = now - lastT; lastT = now; requestAnimationFrame(tick); if (document.hidden) return; paces.push(ms); if (ms > 45) { slow.push({ ms: Math.round(ms), card: Math.round(waited), ...Object.fromEntries(Object.entries(spent).filter(([, t]) => t > 1).map(([k, t]) => [k, Math.round(t)])), left: Math.round(stream ? stream.left().all / 1e6 : 0), pics: scene.pictures?.left ?? 0 }); if (ms > 400 && now - cried > 4000) { cried = now; pace("engine-slow"); } } for (const k in spent) delete spent[k]; }; tick();
  const tell = (what: string, more: object) => { void fetch("/report", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ what, ...more }), keepalive: true }).catch(() => undefined); };
  if (q.has("bench")) void (async () => { const say = (t: string) => { note = t; }; say("waiting until the city is there"); while (stream && (stream.left().all > 1e5 || !stream.drawn.units)) await new Promise((g) => setTimeout(g, 500)); await new Promise((g) => setTimeout(g, 3000)); benching = true; await bench(r, live, say, (w, d) => tell(w, d)).catch((e: Error) => { say(`measuring failed: ${e.message}`); tell("engine-bench", { failed: e.message }); }); benching = false; setTimeout(() => { note = ""; }, 8000); })();
  const L = adapter.limits; tell("engine-start", { loaded: Math.round(performance.now() - t0), card: `${adapter.info.vendor} ${adapter.info.architecture}`, size: [canvas.width, canvas.height], limits: { sampled: L.maxSampledTexturesPerShaderStage, storage: L.maxStorageBuffersPerShaderStage, binding: L.maxStorageBufferBindingSize, buffer: L.maxBufferSize }, features: [...adapter.features].join(" "), trouble: (movers.trouble) || live.trouble, errors });
  // how fast this browser runs plain script: some do without a compiler
  let x = 0; const t1 = performance.now(); for (let i = 0; i < 1e6; i++) x = (x * 31 + i) % 1000003; const script = Math.round((performance.now() - t1) * 10) / 10 + (x < 0 ? 1 : 0);
  function pace(what: string) { if (!paces.length) return; const p = paces.splice(0).sort((a, b) => a - b), q = (x: number) => Math.round(p[Math.floor((p.length - 1) * x)] * 10) / 10; const t = performance.now(), fps = Math.round((drawn * 10000) / Math.max(1, t - drawnAt)) / 10; drawn = 0; drawnAt = t; tell(what, { fps, left: [Math.round((stream?.left().all ?? 0) / 1e6), scene.pictures?.left ?? 0], n: p.length, median: q(0.5), p95: q(0.95), worst: q(1), slow: slow.splice(0).sort((a, b) => b.ms - a.ms).slice(0, 8), rates: stream?.gauge.rates, script, card: Object.fromEntries(Object.entries(live.times).map(([k, v]) => [k, Math.round(v * 100) / 100])), traced: [live.w, live.h], drawn: live.whole && live.raster.on, beat: Math.round(beat * 10) / 10, every: every(), line: Math.round((stream?.rate ?? 0) / 1e4) / 100, backlog: Math.round((stream?.backlog ?? 0) / 1e5) / 10, since: Math.round(performance.now() / 1000), people: movers.figures?.now[0] ?? movers.trouble, size: [canvas.width, canvas.height], hour: v.hour, at: [Math.round(v.x + ORIGIN[0]), Math.round(v.z + ORIGIN[2]), Math.round(v.yaw), coupe.driving ? 1 : onFoot() ? 2 : 0], errors }); }
  setInterval(() => pace("engine-pace"), 10000); addEventListener("pagehide", () => pace("engine-pace"));
}
main().catch((e: Error) => { console.error(e.message); void fetch("/report", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ what: "engine-failed", why: e.message.slice(0, 1500) }) }).catch(() => undefined); window.__failed = e.message; $("load").hidden = false; $("what").textContent = e.message; });
