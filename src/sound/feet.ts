import type { Walker } from "../player/walker";
import type { Bank } from "./bank";
import { clamp, db, ease, mix, Shots, type Desk } from "./desk";
import type { Ear } from "./coupe";

const RUNS = 2.35;
const GROUND = ["concrete", "asphalt", "concrete", "concrete", "grass", "soil", "wet", "concrete", "concrete"] as const;

const ALWAYS = ["concrete_walk", "concrete_run", "asphalt_walk", "asphalt_run", "wood_walk", "wood_run", "cloth", "hard_walk"] as const, AROUND = [0, 0.7, 1, 0.7, 0, -0.7, -1, -0.7] as const;

/** Pieces of a strip of steps, by chance, nothing twice within a few steps. */
class Pieces {
  private readonly recent = new Map<string, number[]>();
  constructor(private readonly bank: Bank, private readonly chance: () => number) {}
  play(shots: Shots, name: string, gain: number, rate: number, pan: number, wait = 0): void {
    if (!this.bank.has(name)) return;
    const s = this.bank.get(name), n = s.cuts.length, last = this.recent.get(name) ?? this.recent.set(name, [-1, -1, -1, -1]).get(name)!;
    let i = Math.floor(this.chance() * n);
    while (last.includes(i)) i = (i + 1) % n;
    last[0] = last[1]; last[1] = last[2]; last[2] = last[3]; last[3] = i;
    shots.play(s.buffer, gain, rate, pan, wait, s.cuts[i][0], s.cuts[i][1]);
  }
}

/** Her steps: one for each time a foot of hers comes down (walker.ts), of the ground it comes down on. */
export class Feet {
  private readonly shots: Shots; private readonly pieces: Pieces;
  private readonly down = [0, 0];
  private strides = 0;

  constructor(desk: Desk, private readonly bank: Bank, private readonly surface: (x: number, z: number) => number, private readonly height: (x: number, z: number) => number, private readonly wet: () => number, private readonly chance: () => number = Math.random) {
    this.shots = new Shots(desk.ctx, desk.feet, 10); this.pieces = new Pieces(bank, chance);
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

  /** Once a second while she walks: the strips of the grounds around her are awake before she sets a foot on them; those of paving and stairs always. */
  keep(ear: Ear): void {
    for (const s of ALWAYS) this.bank.has(s);
    for (let i = 0; i < 8; i++) { const g = GROUND[this.surface(ear.x + 6 * AROUND[i], ear.z + 6 * AROUND[(i + 6) % 8])]; if (g === "grass" || g === "soil") { this.bank.has(`${g}_walk`); this.bank.has(`${g}_run`); } else if (g === "wet") this.bank.has(g); }
    if (this.wet() > 0.1) this.bank.has("wet");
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

  private piece(name: string, gain: number, rate: number, pan: number, wait = 0): void { this.pieces.play(this.shots, name, gain, rate, pan, wait); }
}

/** what the crowd tells the ear (crowd.ts): numbers of TREAD for each foot that comes down within its step */
export interface Treads { readonly treads: Float32Array; readonly treading: number; readonly trod: number; readonly since: number; readonly shoes: readonly (string | undefined)[] }

const TREAD = 7, HEARD = 18, HARD = /boot|chelsea|dress|loafer/;

/** The steps of whoever goes by: the few nearest feet of each tenth of a second, however many people there are. Everybody has a pace, a weight and shoes of their own. */
export class Passers {
  private readonly near: Shots; private readonly far: Shots; private readonly pieces: Pieces;
  private trod = -1;

  constructor(desk: Desk, private readonly bank: Bank, private readonly surface: (x: number, z: number) => number, private readonly wet: () => number, private readonly chance: () => number = Math.random) {
    // from some metres off nothing is left of the grit and the rubber
    const dull = desk.ctx.createBiquadFilter(); dull.type = "lowpass"; dull.frequency.value = 2600; dull.Q.value = 0.3; dull.connect(desk.others);
    this.near = new Shots(desk.ctx, desk.others, 8); this.far = new Shots(desk.ctx, dull, 8); this.pieces = new Pieces(bank, chance);
  }

  /** every frame; `on`: somebody is out there to hear them */
  frame(c: Treads, on: boolean, ear: Ear): void {
    if (c.trod === this.trod) return;
    this.trod = c.trod;
    if (!on) return;
    const t = c.treads, damp = ease(this.wet(), 0.15, 0.7);
    for (let i = 0; i < c.treading; i++) {
      const o = i * TREAD, x = t[o], z = t[o + 2], dx = x - ear.x, dz = z - ear.z, flat = Math.max(0.5, Math.hypot(dx, dz)), v = t[o + 4], id = t[o + 5], own = (id * 0.618034) % 1, other = (id * 0.754878) % 1, wait = Math.max(0, t[o + 3] - c.since);
      const edge = ease(HEARD - flat, 0, 6);
      if (edge <= 0) continue;
      const runs = v > 2.6, ground = GROUND[this.surface(x, z)] ?? "concrete", paved = ground === "concrete" || ground === "asphalt", kind = c.shoes[t[o + 6]], hard = paved && !runs && this.bank.has("hard_walk") && (kind ? HARD.test(kind) : own < 0.25);
      const gain = db(-5) * edge * (3.4 / Math.max(2.4, flat)) * mix(0.7, 1.25, other) * (0.55 + 0.45 * ease(v, 0.4, 1.6)) * (runs ? 1.3 : 1) * (0.8 + 0.4 * this.chance()), rate = mix(0.86, 1.14, own) * (0.97 + 0.06 * this.chance());
      const pan = clamp(((dx * Math.cos(ear.yaw) - dz * Math.sin(ear.yaw)) / flat) * 0.85 * Math.min(1, flat / 2.5), -0.85, 0.85), shots = flat < 7 ? this.near : this.far;
      if (ground === "wet") this.pieces.play(shots, "wet", gain * 1.4, rate * 0.85, pan, wait);
      else {
        this.pieces.play(shots, hard ? "hard_walk" : `${ground}_${runs ? "run" : "walk"}`, gain * (hard ? 0.72 : 1), rate, pan, wait);
        if (damp > 0.05 && flat < 9) this.pieces.play(shots, "wet", gain * damp * 0.6, rate, pan, wait);
      }
    }
  }
}
