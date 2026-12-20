import type { Walker } from "../player/walker";
import type { Bank } from "./bank";
import { clamp, db, ease, Shots, type Desk } from "./desk";
import type { Ear } from "./coupe";

const RUNS = 2.35;
const GROUND = ["concrete", "asphalt", "concrete", "concrete", "grass", "soil", "wet", "concrete", "concrete"] as const;

/** Her steps: one for each time a foot of hers comes down (walker.ts), of the ground it comes down on. */
export class Feet {
  private readonly shots: Shots;
  private readonly down = [0, 0];
  /** what was played last of each kind, so that nothing comes twice within a few steps */
  private readonly recent = new Map<string, number[]>();
  private strides = 0;

  constructor(desk: Desk, private readonly bank: Bank, private readonly surface: (x: number, z: number) => number, private readonly height: (x: number, z: number) => number, private readonly wet: () => number, private readonly chance: () => number = Math.random) {
    this.shots = new Shots(desk.ctx, desk.feet, 10);
  }

  /** every frame */
  frame(w: Walker | null, on: boolean, ear: Ear): void {
    if (!w) return;
    for (let k = 0; k < 2; k++) {
      const s = w.feet[k].state as number, was = this.down[k];
      this.down[k] = s;
      if (s === 0 && was !== 0 && on) this.step(w, k, was === 2, ear);
    }
  }

  private step(w: Walker, k: number, small: boolean, ear: Ear): void {
    const f = w.feet[k], v = w.speed, runs = v > RUNS, over = f.y - this.height(f.x, f.z);
    // stairs and porches aren't in the map of heights: she stands above it, and they are of wood
    const kind = over > 0.09 && over < 6 ? "wood" : GROUND[this.surface(f.x, f.z)] ?? "concrete";
    const dx = f.x - ear.x, dz = f.z - ear.z, far = Math.max(0.8, Math.hypot(dx, dz)), pan = clamp(((dx * Math.cos(ear.yaw) - dz * Math.sin(ear.yaw)) / far) * 0.6, -0.6, 0.6);
    const near = clamp(3.4 / far, 0.12, 1.5), force = small ? 0.38 : runs ? db(1.5) * (0.72 + 0.28 * ease(v, 2.6, 4.4)) : db(1) * (0.55 + 0.45 * ease(v, 0.5, 1.7)), rate = (runs ? 1 : 0.97) * (0.94 + 0.12 * this.chance()), gain = near * force * (0.85 + 0.3 * this.chance());
    const damp = ease(this.wet(), 0.15, 0.7);
    if (kind === "wet") this.piece("wet", gain * 1.6, rate * 0.8, pan);
    else {
      this.piece(`${kind}_${runs ? "run" : "walk"}`, gain, rate, pan);
      if (damp > 0.02 && kind !== "wood") this.piece("wet", gain * damp * (kind === "grass" ? 0.5 : 0.62), 0.92 + 0.16 * this.chance(), pan);
    }
    if (!small && (runs || ++this.strides & 1)) this.piece("cloth", near * (runs ? 0.45 : 0.22) * (0.7 + 0.6 * this.chance()), 0.9 + 0.2 * this.chance(), pan * 0.5, runs ? 0.02 : 0.1);
  }

  private piece(name: string, gain: number, rate: number, pan: number, wait = 0): void {
    const s = this.bank.get(name), n = s.cuts.length, last = this.recent.get(name) ?? this.recent.set(name, [-1, -1, -1, -1]).get(name)!;
    let i = Math.floor(this.chance() * n);
    while (last.includes(i)) i = (i + 1) % n;
    last[0] = last[1]; last[1] = last[2]; last[2] = last[3]; last[3] = i;
    this.shots.play(s.buffer, gain, rate, pan, wait, s.cuts[i][0], s.cuts[i][1]);
  }
}
