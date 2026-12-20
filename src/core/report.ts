import type { Engine } from "@babylonjs/core/Engines/engine";
import { troubles } from "./progress";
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

let head: Record<string, unknown> | null = null, left = 60, wait = 0;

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

export function watchPrograms(engine: Engine, card: string): void {
  const gl = engine._gl as WebGL2RenderingContext, shader = gl.getShaderInfoLog.bind(gl), program = gl.getProgramInfoLog.bind(gl);
  head = { card, browser: navigator.userAgent, cores: navigator.hardwareConcurrency, dpr: devicePixelRatio, page: [innerWidth, innerHeight], ubo: engine.supportsUniformBuffers, wasm: typeof WebAssembly === "object", sums: sums() };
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

const times: number[] = [], works: number[] = [];
let since = 0, fast = 0, first = true, drawn = 0;
const draws = (e: Engine) => (e as unknown as { _drawCalls: { current: number } })._drawCalls.current;            // since the start, nobody resets it
/** `ms`: the last frame, `work`: how much of it our own program took; `calm`: the street is there and nothing hides it; `speed`: of the eye in m/s */
export function pace(ms: number, work: number, calm: boolean, speed: number, engine: Engine, more: () => Record<string, unknown>): void {
  if (!calm || document.hidden) { times.length = works.length = 0; since = 0; return; }
  if (!times.length) drawn = draws(engine);
  times.push(ms); works.push(work);
  fast = Math.max(fast, speed);
  since += ms;
  if (since < 20000) return;
  const s = [...times].sort((a, b) => a - b), w = [...works].sort((a, b) => a - b), q = (f: number) => +s[Math.min(s.length - 1, Math.floor(s.length * f))].toFixed(1);
  send("pace", { ...(first ? { head, limits: limits(engine._gl as WebGL2RenderingContext), parallel: !!engine.getCaps().parallelShaderCompile } : {}), n: s.length, median: q(0.5), p95: q(0.95), p99: q(0.99), worst: q(1), work: +w[w.length >> 1].toFixed(1), work95: +w[Math.floor(w.length * 0.95)].toFixed(1), draws: Math.round((draws(engine) - drawn) / s.length), fast: Math.round(fast), size: [engine.getRenderWidth(), engine.getRenderHeight()], share: +view.share.toFixed(2), troubles: troubles.length, ...more() });
  first = false;
  times.length = works.length = 0; since = 0; fast = 0;
}
