import type { Engine } from "@babylonjs/core/Engines/engine";
import { starts } from "./again";
import { behind } from "./lag";

export interface Quality {
  tex: number; shadow: number; card: string;
  /** pixels of the finished picture, at most */
  pixels: number;
  /** pixels the scene itself is drawn with, at most; the picture is put together from several frames (post.ts) */
  scene: number;
}

/** How much detail this graphics card gets, unless the address says otherwise (?tex=1024&shadow=2048). */
export function quality(engine: Engine, q: URLSearchParams): Quality {
  const gl = engine._gl, info = gl.getExtension("WEBGL_debug_renderer_info");
  const card = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
  const big = /apple m\d+ (max|ultra)/i.test(card), weak = starts() > 1, light = weak || !big && /intel|iris|apple|mali|adreno|vega \d|radeon\(tm\) graphics|radeon graphics|mobile/i.test(card);
  return { tex: Number(q.get("tex") ?? (light ? 1024 : 2048)), shadow: Number(q.get("shadow") ?? (light || big ? 2048 : 4096)), card, pixels: light ? 2.4e6 : big ? 4.5e6 : 6e6, scene: light ? 1.2e6 : big ? 1.9e6 : 3.7e6 };
}

/** Each step draws the scene with pixels this much larger. */
const STEPS = [1, 1.15, 1.32, 1.52, 1.75];
/** And the finished picture: smoothing it over time, its glare and its last touches cost a card as much as all the houses, however few pixels the scene has. */
const PICTURE = [1, 1, 1.1, 1.2, 1.3];

/**
 * A screen with small pixels asks for more of them than one can tell apart, so the picture has a limit, and the scene is drawn with fewer still.
 * When frames take too long the scene gets fewer pixels, from the third step on the picture too, and more again when there's time. When fewer pixels don't help
 * (the processor is what's slow, ours or that of the browser's own process that talks to the card), it takes them back and waits, longer each time, before it tries again.
 */
export class Pace {
  private level = 0;
  private readonly times: number[] = [];
  private readonly works: number[] = [];
  /** a try is on: what a frame took before it, and the step it began from */
  private before = 0;
  private from = 0;
  private rest = 60;
  /** frames until the next try after one that was in vain */
  private patience = 1500;
  /** what draws the picture, once it's there */
  private post: { share: number } | null = null;
  /** the scene's share of the picture's width and height at the start */
  first = 1;

  /** `fixed`: the scene's share stays at this. */
  constructor(private readonly engine: Engine, private readonly on: boolean, private readonly most: number, private readonly scene: number, private readonly fixed = 0) {
    this.apply();
    addEventListener("resize", () => this.apply());
  }

  use(post: { share: number }): void {
    this.post = post;
    this.apply();
  }

  private apply(): void {
    const dense = 1 / (window.devicePixelRatio || 1), area = innerWidth * innerHeight;
    const s = Math.max(dense, Math.sqrt(area / this.most)) * PICTURE[this.level];
    if (Math.abs(s - this.engine.getHardwareScalingLevel()) > 1e-3) this.engine.setHardwareScalingLevel(s);
    const full = Math.min(1, Math.sqrt(this.scene / (area / (s * s))));
    if (this.post) this.post.share = this.fixed || Math.max(0.4, full / STEPS[this.level]);
    else this.first = this.fixed || full;
  }

  /** `ms`: how long the last frame took; `work`: how much of it our own program; `calm`: nothing is being loaded, so the time says something. */
  frame(ms: number, work: number, calm: boolean): void {
    if (!this.on || !calm) { this.times.length = this.works.length = 0; return; }
    if (this.rest-- > 0) return;
    this.times.push(ms);
    this.works.push(work);
    if (this.times.length < 50) return;
    const up = (a: number, b: number) => a - b, m = this.times.sort(up)[25], own = this.works.sort(up)[25];
    this.times.length = this.works.length = 0;
    this.rest = 8;
    // A card that is more than a frame behind keeps our own program waiting in the middle of its work: that isn't ours, and fewer pixels do help.
    const late = behind() > m * 1.1;
    if (m > 17 && own > m * 0.75 && !late) { // our own program fills the frame: fewer pixels wouldn't help, they'd only look worse
      this.before = 0;
      if (this.level > 0) { this.level--; this.rest = 120; this.apply(); }
      return;
    }
    if (this.before && m > this.before * 0.93) {
      // one step is little beside all that doesn't depend on the pixels: a card that is behind gets another before it's given up
      if (late && this.level === this.from + 1 && this.level < STEPS.length - 1) { this.level++; return this.apply(); }
      this.before = 0;
      this.level = this.from;
      this.rest = this.patience;
      this.patience = Math.min(this.patience * 2, 24000);
      return this.apply();
    }
    if (this.before) this.patience = 1500;
    this.before = 0;
    // aims at sixty frames per second
    if (m > (late ? 18.5 : 21) && this.level < STEPS.length - 1) { this.before = m; this.from = this.level++; this.apply(); }
    else if (this.level > 0 && m * (STEPS[this.level] / STEPS[this.level - 1]) ** 2 < 15.5) { this.level--; this.rest = 120; this.apply(); }
  }
}
