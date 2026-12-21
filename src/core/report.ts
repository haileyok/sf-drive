import type { Engine } from "@babylonjs/core/Engines/engine";
import type { Scene } from "@babylonjs/core/scene";
import { troubles } from "./progress";
import { sent } from "./turns";
import { view } from "./view";

/**
 * Tells the server the page came from (tools/serve.mjs, /report) which programs this graphics card refuses and how long frames take, because neither can be
 * seen from here on another computer. It sends the card, the browser's limits and times; not where in the city one is.
 */
interface Failure { log: string; near: string; flags: string }

const failures: Failure[] = [];
const page = Math.random().toString(36).slice(2, 10);
/** Milliseconds for two million simple sums, the third time round: about 2 where the browser compiles what runs often, 20 and more where it doesn't (its just-in-time compiler switched off). */
function sums(): number {
  let t = 0, x = 0;
  for (let k = 0; k < 3; k++) { const a = performance.now(); for (let i = 0; i < 2e6; i++) x = (x + i * 7) | 0; t = performance.now() - a; }
  return x === 1 ? 0 : +t.toFixed(1);
}

let head: Record<string, unknown> | null = null, left = 90, wait = 0;

function send(what: string, more: Record<string, unknown>): void {
  if (left-- <= 0 || !head) return;
  navigator.sendBeacon?.("report", JSON.stringify({ what, page, s: Math.round(performance.now() / 1000), ...more }));
}

/** Notes the first reason why a program doesn't compile. Babylon then tries simpler forms of it and keeps only the last one's error, which often means nothing. */
function note(gl: WebGL2RenderingContext, log: string | null, source: string | null): void {
  if (!log || failures.length >= 12) return;
  const at = Number(/ERROR: \d+:(\d+)/.exec(log)?.[1] ?? 0), lines = (source ?? "").split("\n");
  failures.push({
    log: log.slice(0, 1500), near: at ? lines.slice(Math.max(0, at - 3), at + 2).map((l) => l.slice(0, 300)).join("\n") : "",
    flags: lines.filter((l) => /^#define [A-Z_0-9]+( \S{0,12})?$/.test(l)).map((l) => l.slice(8)).join(" ").slice(0, 1500),
  });
  clearTimeout(wait);
  wait = window.setTimeout(() => send("programs", { head, failures, troubles: troubles.slice(0, 8), limits: limits(gl) }), 2500);
}

const limits = (gl: WebGL2RenderingContext) => Object.fromEntries((["MAX_TEXTURE_IMAGE_UNITS", "MAX_VARYING_VECTORS", "MAX_FRAGMENT_UNIFORM_VECTORS", "MAX_VERTEX_UNIFORM_VECTORS", "MAX_UNIFORM_BUFFER_BINDINGS", "MAX_ARRAY_TEXTURE_LAYERS", "MAX_TEXTURE_SIZE"] as const).map((k) => [k, gl.getParameter(gl[k])]));

/**
 * What a frame asked of the card that may hold it up: programs drawn with for the first time (Metal and Direct3D finish them only then), megabytes sent, pictures
 * made smaller, room taken for new pictures; and how long the page's own thread was busy with something else. Counted all the time, sent for the slowest frames.
 */
const asked = { fresh: [] as string[], mb: 0, mips: 0, room: 0 };
/** Long tasks of the page's own thread: when each began and how long it took. The browser tells of them a while later. */
let tasks: [number, number][] = [];
/** The same for each script that a long frame ran: who called it (`FrameRequestCallback`, `Worker.onmessage`, `IMG.onload`). */
let scripts: [number, number, string][] = [];
interface Slow { s: number; end: number; ms: number; work: number; fresh?: string[]; mb?: number; mips?: number; room?: number; busy?: number }
let slow: Slow[] = [], before = { ...asked };

function nameOf(gl: WebGL2RenderingContext, p: WebGLProgram): string {
  const text = (gl.getAttachedShaders(p) ?? []).map((s) => gl.getShaderSource(s) ?? "").join("\n"), after = (key: string) => { const i = text.indexOf(key); return i < 0 ? "" : text.slice(i + key.length, i + key.length + 40).split(/\s/)[0]; };
  return [after("#define SHADER_NAME ").replace("fragment:", "").replace("vertex:", ""), after("#define SF"), text.includes("#define THIN_INSTANCES") ? "many" : "", text.includes("SM_FLOAT") || text.includes("#define SHADOWDEPTH") ? "shade" : ""].filter(Boolean).join(" ");
}

function watchCard(gl: WebGL2RenderingContext): void {
  const known = new WeakSet<WebGLProgram>(), G = gl as unknown as Record<string, (...a: unknown[]) => unknown>, use = gl.useProgram.bind(gl);
  gl.useProgram = (p) => { if (p && !known.has(p)) { known.add(p); asked.fresh.push(nameOf(gl, p)); } use(p); };
  const wrap = (name: string, before: (a: unknown[]) => void) => { const f = G[name].bind(gl); G[name] = (...a) => { before(a); return f(...a); }; };
  const count = (n: number) => { asked.mb += n / 1e6; sent.mb += n / 1e6; };
  // a picture that goes up strip by strip counts with the strip's rows, not each time as a whole
  const bytes = (n: string, a: unknown[]) => { for (const v of a) { if (ArrayBuffer.isView(v)) return v.byteLength; const o = v as { width?: number; height?: number } | null; if (o && typeof o === "object" && o.width) { const k = n === "texSubImage2D" && a.length > 7 ? 4 : n === "texSubImage3D" ? 5 : 0; return k ? (a[k] as number) * (a[k + 1] as number) * 4 : o.width * (o.height ?? 1) * 4; } } return 0; };
  for (const n of ["texImage2D", "texSubImage2D", "texImage3D", "texSubImage3D", "compressedTexImage2D", "compressedTexSubImage2D", "compressedTexSubImage3D"]) wrap(n, (a) => count(bytes(n, a)));
  wrap("bufferData", (a) => { if (ArrayBuffer.isView(a[1])) count(a[1].byteLength); });
  wrap("generateMipmap", () => { asked.mips++; });
  wrap("texStorage2D", (a) => { asked.room += (a[3] as number) * (a[4] as number) * 4 / 1e6; });
  wrap("texStorage3D", (a) => { asked.room += (a[3] as number) * (a[4] as number) * (a[5] as number) * 4 / 1e6; });
  try { new PerformanceObserver((l) => { for (const e of l.getEntries()) tasks.push([e.startTime, e.duration]); }).observe({ type: "longtask" }); } catch { /* not every browser counts them */ }
  try { new PerformanceObserver((l) => { for (const e of l.getEntries()) for (const q of (e as unknown as { scripts?: { startTime: number; duration: number; invoker: string }[] }).scripts ?? []) if (q.duration > 15) scripts.push([q.startTime, q.duration, q.invoker.replace(/https?:\S*\//, "")]); }).observe({ type: "long-animation-frame" }); } catch { /* nor these */ }
}

/** Remembers the slowest frames with what this one and the one before had asked for: the card answers late. */
function weigh(ms: number, work: number): void {
  const now = { ...asked };
  asked.fresh = []; asked.mb = asked.mips = asked.room = 0;
  if (ms > 50 && (slow.length < 6 || ms > slow[slow.length - 1].ms)) {
    const both = (k: "mb" | "mips" | "room") => Math.round(now[k] + before[k]) || undefined, fresh = [...before.fresh, ...now.fresh];
    slow.push({ s: +(performance.now() / 1000).toFixed(1), end: performance.now(), ms: Math.round(ms), work: Math.round(work), fresh: fresh.length ? [`${fresh.length}`, ...new Set(fresh)].slice(0, 9) : undefined, mb: both("mb"), mips: both("mips"), room: both("room") });
    slow = slow.sort((a, b) => b.ms - a.ms).slice(0, 6);
  }
  before = now;
}

export function watchPrograms(engine: Engine, card: string): void {
  const gl = engine._gl as WebGL2RenderingContext, shader = gl.getShaderInfoLog.bind(gl), program = gl.getProgramInfoLog.bind(gl);
  head = { card, browser: navigator.userAgent, cores: navigator.hardwareConcurrency, dpr: devicePixelRatio, page: [innerWidth, innerHeight], ubo: engine.supportsUniformBuffers, wasm: typeof WebAssembly === "object", sums: sums() };
  watchCard(gl);
  gl.getShaderInfoLog = (s) => { const log = shader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) note(gl, log, gl.getShaderSource(s)); return log; };
  gl.getProgramInfoLog = (p) => { const log = program(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS) && (gl.getAttachedShaders(p) ?? []).every((s) => gl.getShaderParameter(s, gl.COMPILE_STATUS))) note(gl, log, null); return log; };
}

const counts = new Map<string, number>();
let told = 0;
/** Something is missing in the picture: whoever looks at the page is told once, the server how often. */
export function trouble(what: string): void {
  const n = (counts.get(what) ?? 0) + 1;
  counts.set(what, n);
  if (n === 1) { troubles.push(what); console.error(what); }
  clearTimeout(told);
  told = window.setTimeout(() => send("trouble", { list: Object.fromEntries(counts) }), 3000);
}

/** `what`: "street" when the loading screen goes away, "all" when nothing is on its way any more. Seconds since the page was opened, megabytes that came. */
export function loaded(what: "street" | "all", mb: number): void {
  const n = performance.getEntriesByType("navigation")[0] as PerformanceNavigationTiming | undefined;
  send("loaded", { which: what, mb: Math.round(mb), wasm: head?.wasm, sums: head?.sums, page_ms: n ? Math.round(n.responseEnd) : 0 });
}

/**
 * How long the card itself takes for a frame, every fiftieth one, where the browser tells (EXT_disjoint_timer_query_webgl2): it says whether the card or this program holds up
 * the pictures. The answer is fetched some frames later, when it is there.
 */
interface Timer { TIME_ELAPSED_EXT: number }
let timer: Timer | null | undefined, running: WebGLQuery | null = null, frame = 0;
const pending: WebGLQuery[] = [], cards: number[] = [];
function time(gl: WebGL2RenderingContext): void {
  if (timer === undefined) timer = gl.getExtension("EXT_disjoint_timer_query_webgl2") as Timer | null;
  if (!timer) return;
  if (running) { gl.endQuery(timer.TIME_ELAPSED_EXT); pending.push(running); running = null; }
  if (++frame % 50 === 0 && pending.length < 3 && (running = gl.createQuery())) gl.beginQuery(timer.TIME_ELAPSED_EXT, running);
  if (frame % 50 === 25 && pending.length && gl.getQueryParameter(pending[0], gl.QUERY_RESULT_AVAILABLE)) {
    const q = pending.shift()!, ms = (gl.getQueryParameter(q, gl.QUERY_RESULT) as number) / 1e6;
    if (ms > 0 && ms < 1000) cards.push(ms);
    gl.deleteQuery(q);
  }
}

/**
 * Not every browser tells what a frame costs the card. But all of them tell when it has finished one: every 50th frame, how long after our own work that is, in milliseconds.
 * More than the time between two frames means that the card is behind, and that part of "our own" time is waiting for room in its line.
 */
const lags: number[] = [];
let ended = 0;
export function frameEnd(gl: WebGL2RenderingContext): void {
  if (++ended % 50 || document.hidden) return;
  const s = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0), t = performance.now();
  if (!s) return;
  gl.flush();
  const look = () => {
    const ms = performance.now() - t;
    if (ms < 400 && gl.getSyncParameter(s, gl.SYNC_STATUS) !== gl.SIGNALED) { setTimeout(look, 1); return; }
    gl.deleteSync(s);
    lags.push(ms);
  };
  setTimeout(look, 1);
}

/** milliseconds spent since the last report in each part of a frame, and since when the part that runs now does */
let laps: Record<string, number> = {}, since0 = 0;
/** A frame begins. */
export const lapStart = (): void => { since0 = performance.now(); };
/** What has been done since the last call belongs to `part`. The clock may be coarse: over a thousand frames that evens out. */
export function lap(part: string): void {
  const now = performance.now();
  laps[part] = (laps[part] ?? 0) + now - since0;
  since0 = now;
}
/** The same inside scene.render(). */
export function lapScene(s: Scene): void {
  s.onBeforeActiveMeshesEvaluationObservable.add(() => lap("before"));
  s.onAfterActiveMeshesEvaluationObservable.add(() => lap("sight"));
  s.onBeforeRenderTargetsRenderObservable.add(() => lap("before"));
  s.onAfterRenderTargetsRenderObservable.add(() => lap("shadows"));
  s.onBeforeDrawPhaseObservable.add(() => lap("before"));
  s.onAfterDrawPhaseObservable.add(() => lap("draw"));
}

const times: number[] = [], works: number[] = [];
let since = 0, fast = 0, first = true, drawn = 0;
const draws = (e: Engine) => (e as unknown as { _drawCalls: { current: number } })._drawCalls.current;            // since the start, nobody resets it
/** `ms`: the last frame, `work`: how much of it our own program took; `calm`: the street is there and nothing hides it; `speed`: of the eye in m/s */
export function pace(ms: number, work: number, calm: boolean, speed: number, engine: Engine, more: () => Record<string, unknown>): void {
  if (!calm || document.hidden) { times.length = works.length = 0; since = 0; laps = {}; tasks.length = scripts.length = 0; asked.fresh = []; asked.mb = asked.mips = asked.room = 0; return; }
  if (!times.length) drawn = draws(engine);
  time(engine._gl as WebGL2RenderingContext);
  times.push(ms); works.push(work);
  weigh(ms, work);
  fast = Math.max(fast, speed);
  since += ms;
  if (since < 20000) return;
  const s = [...times].sort((a, b) => a - b), w = [...works].sort((a, b) => a - b), c = cards.splice(0).sort((a, b) => a - b), l = lags.splice(0).sort((a, b) => a - b), q = (f: number) => +s[Math.min(s.length - 1, Math.floor(s.length * f))].toFixed(1);
  send("pace", { ...(first ? { head, limits: limits(engine._gl as WebGL2RenderingContext), parallel: !!engine.getCaps().parallelShaderCompile } : {}), n: s.length, median: q(0.5), p95: q(0.95), p99: q(0.99), worst: q(1), work: +w[w.length >> 1].toFixed(1), work95: +w[Math.floor(w.length * 0.95)].toFixed(1), ...(c.length ? { gpu: +c[c.length >> 1].toFixed(1), gpu95: +c[Math.floor(c.length * 0.95)].toFixed(1) } : {}), ...(l.length ? { lag: +l[l.length >> 1].toFixed(1), lag95: +l[Math.floor(l.length * 0.95)].toFixed(1) } : {}), draws: Math.round((draws(engine) - drawn) / s.length), fast: Math.round(fast), size: [engine.getRenderWidth(), engine.getRenderHeight()], share: +view.share.toFixed(2), troubles: troubles.length, parts: Object.fromEntries(Object.entries(laps).map(([k, v]) => [k, +(v / s.length).toFixed(2)])), ...more() });
  const busy = (f: Slow) => Math.round(tasks.reduce((n, [t, d]) => n + Math.max(0, Math.min(f.end, t + d) - Math.max(f.end - f.ms, t)), 0)) || undefined;
  const who = (f: Slow) => scripts.filter(([t, d]) => t < f.end && t + d > f.end - f.ms).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([, d, n]) => `${n} ${Math.round(d)}`);
  if (slow.length) send("slow", { frames: slow.map((f) => ({ ...f, end: undefined, busy: busy(f), who: who(f) })) });
  tasks = []; scripts = [];
  slow = [];
  first = false;
  times.length = works.length = 0; since = 0; fast = 0; laps = {};
}
