/** The page of the new engine: loads one scene, lets one walk through it, and gathers light while one stands still. */
import { openCard, Renderer, usual, type View } from "./renderer";
import { loadScene } from "./scene";

const q = new URLSearchParams(location.search), $ = (id: string) => document.getElementById(id)!;
const num = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);
const ORIGIN = [830, 0, 2135];
declare global { interface Window { __engine?: unknown; __failed?: string } }

function bar(share: number, what: string) { ($("fill") as HTMLElement).style.width = `${Math.round(share * 100)}%`; $("what").textContent = `${what} ${Math.round(share * 100)} %`; }

async function main() {
  const { device, adapter } = await openCard(); const errors: string[] = [];
  device.addEventListener("uncapturederror", (e) => { const m = (e as GPUUncapturedErrorEvent).error.message; if (errors.length < 8) { errors.push(m); console.error("card:", m.slice(0, 1200)); } });
  void device.lost.then((i) => { console.error("card lost:", i.message); $("what").textContent = `The graphics card stopped: ${i.message}. Reload the page.`; $("load").hidden = false; });
  const t0 = performance.now(), scene = await loadScene(device, `scene/${q.get("scene") ?? "columbus"}`, (s, w) => bar(s * 0.97, w));
  const r = new Renderer(device, scene); await r.start((w) => bar(0.98, w));
  const canvas = $("view") as HTMLCanvasElement, ctx = canvas.getContext("webgpu")!, share = num("share", 1);
  const size = () => { const w = q.has("w") ? num("w", 1600) : Math.round((innerWidth * devicePixelRatio * share) / 8) * 8, h = q.has("h") ? num("h", 900) : Math.round(innerHeight * devicePixelRatio * share); canvas.width = w; canvas.height = h; ctx.configure({ device, format: "rgba8unorm", usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT }); r.resize(w, h); };
  size(); addEventListener("resize", size);
  const v: View = { ...usual, x: num("x", 797) - ORIGIN[0], z: num("z", 2193) - ORIGIN[2], y: num("y", 12), yaw: num("yaw", 135), pitch: num("pitch", 2), fov: num("fov", 47), hour: num("t", 17), cloud: num("cloud", 0.35), wet: num("wet", 0), ev: num("ev", 0), focus: num("focus", 14), lens: num("lens", 0), bounces: num("bounces", 6) };
  console.log(`ready after ${((performance.now() - t0) / 1000).toFixed(1)} s: ${(scene.json.tris / 1e6).toFixed(2)} M triangles, ${(scene.bytes / 1e6).toFixed(0)} MB, ${adapter.info.vendor} ${adapter.info.architecture}`);
  const floor = new Float32Array(await (await fetch(`scene/${q.get("scene") ?? "columbus"}/ground.bin`)).arrayBuffer());
  /** height of the ground, scene coordinates */
  const ground = (x: number, z: number) => { const a = Math.min(511.99, Math.max(0, x / 2 + 256)), b = Math.min(511.99, Math.max(0, z / 2 + 256)), i = Math.floor(a), k = Math.floor(b), u = a - i, w = b - k, g = (m: number, n: number) => floor[n * 513 + m]; return (g(i, k) * (1 - u) + g(i + 1, k) * u) * (1 - w) + (g(i, k + 1) * (1 - u) + g(i + 1, k + 1) * u) * w; };
  let eye = num("h", 1.7); if (!q.has("y")) v.y = ground(v.x, v.z) + eye;
  const api = {
    v, r, errors,
    async shot(change: Partial<View> & { h?: number }, passes: number, type = "image/jpeg") {
      const { h, ...rest } = change; Object.assign(v, rest); if (h !== undefined) v.y = ground(v.x, v.z) + h; r.look(v); const t = performance.now(); for (let k = 0; k < passes; k++) { r.pass(); if (k % 4 === 3) await device.queue.onSubmittedWorkDone(); } await device.queue.onSubmittedWorkDone(); const ms = (performance.now() - t) / passes;
      r.develop(); const g = await r.grab(), c = new OffscreenCanvas(g.w, g.h); c.getContext("2d")!.putImageData(new ImageData(g.data, g.w, g.h), 0, 0); const b = new Uint8Array(await (await c.convertToBlob({ type, quality: 0.95 })).arrayBuffer()); let s = ""; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode(...b.subarray(i, i + 32768)); return { data: btoa(s), ms, meter: g.meter, errors };
    },
  };
  window.__engine = api; $("load").hidden = true;
  if (q.has("still")) return;
  // walk: W A S D, E and Q up and down, drag to look, wheel for the hour
  const keys = new Set<string>(); addEventListener("keydown", (e) => { keys.add(e.code); }); addEventListener("keyup", (e) => keys.delete(e.code)); addEventListener("blur", () => keys.clear());
  canvas.addEventListener("pointermove", (e) => { if (e.buttons) { v.yaw += e.movementX * 0.12; v.pitch = Math.max(-85, Math.min(85, v.pitch - e.movementY * 0.12)); } }); canvas.addEventListener("pointerdown", (e) => canvas.setPointerCapture(e.pointerId));
  canvas.addEventListener("wheel", (e) => { v.hour = (v.hour + e.deltaY * 0.002 + 24) % 24; e.preventDefault(); }, { passive: false });
  let last = performance.now(), busy = false;
  const frame = () => {
    requestAnimationFrame(frame); const now = performance.now(), dt = Math.min(0.1, (now - last) / 1000); last = now;
    const f = (keys.has("KeyW") ? 1 : 0) - (keys.has("KeyS") ? 1 : 0), s = (keys.has("KeyD") ? 1 : 0) - (keys.has("KeyA") ? 1 : 0), up = (keys.has("KeyE") ? 1 : 0) - (keys.has("KeyQ") ? 1 : 0), k = dt * (keys.has("ShiftLeft") ? 25 : 4), a = (v.yaw * Math.PI) / 180;
    v.x += (Math.sin(a) * f + Math.cos(a) * s) * k; v.z += (Math.cos(a) * f - Math.sin(a) * s) * k; eye = Math.max(0.3, eye + up * k); v.y = ground(v.x, v.z) + eye;
    if (busy) return; busy = true; r.look(v); r.pass(); r.develop(ctx.getCurrentTexture()); void device.queue.onSubmittedWorkDone().then(() => { busy = false; }); $("info").textContent = `${r.passes} paths a pixel  ·  ${Math.floor(v.hour)}:${String(Math.floor((v.hour % 1) * 60)).padStart(2, "0")}`;
  };
  frame();
}
main().catch((e: Error) => { console.error(e.message); window.__failed = e.message; $("load").hidden = false; $("what").textContent = e.message; });
