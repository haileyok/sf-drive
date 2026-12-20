import type { Engine } from "@babylonjs/core/Engines/engine";
import { starts } from "./again";

export interface Quality { tex: number; shadow: number; card: string; /** pixels per frame to start with, at most */ pixels: number }

/** How much detail this graphics card gets, unless the address says otherwise (?tex=1024&shadow=2048). */
export function quality(engine: Engine, q: URLSearchParams): Quality {
  const gl = engine._gl, info = gl.getExtension("WEBGL_debug_renderer_info");
  const card = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
  const big = /apple m\d+ (max|ultra)/i.test(card), weak = starts() > 1, light = weak || !big && /intel|iris|apple|mali|adreno|vega \d|radeon\(tm\) graphics|radeon graphics|mobile/i.test(card);
  return { tex: Number(q.get("tex") ?? (light ? 1024 : 2048)), shadow: Number(q.get("shadow") ?? (light || big ? 2048 : 4096)), card, pixels: light ? 1.8e6 : big ? 2.6e6 : 3.7e6 };
}

/** Each step draws pixels this much larger. */
const STEPS = [1, 1.18, 1.4, 1.65, 2];

/** A screen with small pixels asks for two or three times as many as one can tell apart, so there's a limit from the start. Draws fewer pixels when frames take too long, and more again when there's time. Gives up when fewer pixels don't help. */
export class Pace {
  private level = 0;
  private readonly times: number[] = [];
  private before = 0;
  private rest = 60;
  private worst = 9;

  constructor(private readonly engine: Engine, private readonly on: boolean, private readonly most: number) {
    this.apply();
    addEventListener("resize", () => this.apply());
  }

  private apply(): void {
    const dense = 1 / (window.devicePixelRatio || 1), area = innerWidth * innerHeight;
    const s = Math.max(dense, Math.sqrt(area / this.most)) * STEPS[this.level];
    if (Math.abs(s - this.engine.getHardwareScalingLevel()) > 1e-3) this.engine.setHardwareScalingLevel(s);
  }

  /** `ms`: how long the last frame took; `calm`: nothing is being loaded, so the time says something. */
  frame(ms: number, calm: boolean): void {
    if (!this.on || !calm) { this.times.length = 0; return; }
    if (this.rest-- > 0) return;
    this.times.push(ms);
    if (this.times.length < 50) return;
    const m = this.times.sort((a, b) => a - b)[25];
    this.times.length = 0;
    this.rest = 8;
    if (this.before && m > this.before * 0.93) { // the processor is what's slow
      this.before = 0;
      this.level--;
      this.worst = this.level;
      this.rest = 1500;
      return this.apply();
    }
    this.before = 0;
    // aims at sixty frames per second
    if (m > 21 && this.level < Math.min(STEPS.length - 1, this.worst)) { this.before = m; this.level++; this.apply(); }
    else if (this.level > 0 && m * (STEPS[this.level] / STEPS[this.level - 1]) ** 2 < 15.5) { this.level--; this.rest = 120; this.apply(); }
  }
}
