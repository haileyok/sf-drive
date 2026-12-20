import type { Props } from "./props";

/** public/data/signals.json, see docs/ARCHITECTURE.md */
interface Plan {
  id: string | number; x: number; z: number; cycle: number; offset: number;
  phases: { green: number; yellow: number; allred: number; approaches: (string | number)[]; walk?: number; clear?: number }[];
}
interface Head {
  group: string | number; x: number; y: number; z: number; heading: number; kind: string; variant?: number; plan?: string | number;
}

export type Light = "red" | "yellow" | "green";
interface Group { id: string; plan: Plan; phases: number[]; glow: Float32Array; ped: boolean }
/** Seconds of the green in which the hand flashes. */
const CLEAR = 11;

/** Runs every traffic light in the city from fixed plans, so that any car or person can ask for a colour at any time. */
export class Signals {
  private groups = new Map<string, Group>();
  /** the plans with the heads that follow them, and what all of those showed last */
  private readonly plans: { plan: Plan; groups: Group[]; shows: number }[] = [];
  private last = -1;
  /** Wall-clock seconds of the plans; runs on while the day is paused. */
  time = 0;
  ready = false;
  count = 0;

  constructor(private readonly props: Props) {}

  async init(): Promise<void> {
    const r = await fetch("data/signals.json");
    if (!r.ok || !r.headers.get("content-type")?.includes("json")) return;
    const d = (await r.json()) as { intersections?: Plan[]; plans?: Plan[]; heads: Head[] };
    for (const p of d.intersections ?? d.plans ?? []) {
      const all = { plan: p, groups: [] as Group[], shows: -1 };
      p.phases.forEach((ph, i) => {
        for (const a of ph.approaches) {
          const id = String(a), g = this.groups.get(id);
          if (g) g.phases.push(i);
          else { const n: Group = { id, plan: p, phases: [i], glow: new Float32Array(3), ped: false }; this.groups.set(id, n); all.groups.push(n); }
        }
      });
      this.plans.push(all);
    }
    let lost = 0;
    for (const h of d.heads) {
      const g = this.groups.get(String(h.group));
      if (!g) { lost++; continue; }
      g.ped = h.kind === "signal_head_ped";
      this.props.addFixed(h.kind, h.variant ?? 0, h.x, h.y, h.z, h.heading, g.glow);
      this.count++;
    }
    if (lost) console.warn(`${lost} signal heads belong to no phase`);
    this.ready = true;
  }

  /** Colour of a head group, and seconds until it changes to red (for countdowns). */
  state(group: string | number): { light: Light; left: number } {
    const g = this.groups.get(String(group));
    if (!g) return { light: "green", left: 99 };
    const { plan } = g;
    let t = (((this.time + plan.offset) % plan.cycle) + plan.cycle) % plan.cycle;
    for (let i = 0; i < plan.phases.length; i++) {
      const p = plan.phases[i];
      const len = p.green + p.yellow + p.allred;
      if (t < len) {
        if (!g.phases.includes(i)) return { light: "red", left: 0 };
        if (t < p.green) return { light: "green", left: p.green - t };
        return t < p.green + p.yellow ? { light: "yellow", left: 0 } : { light: "red", left: 0 };
      }
      t -= len;
    }
    return { light: "red", left: 0 };
  }

  update(dt: number): void {
    if (!this.ready) return;
    this.time += dt;
    // four looks a second are plenty, and flashing hands need them
    const tick = Math.floor(this.time * 4);
    if (tick === this.last) return;
    this.last = tick;
    const blink = Math.floor(this.time * 2) % 2;
    let changed = false;
    for (const all of this.plans) {
      const { plan } = all;
      let t = (((this.time + plan.offset) % plan.cycle) + plan.cycle) % plan.cycle, shows = 0;
      for (const p of plan.phases) {
        if (t < p.green) { shows += t >= p.green - CLEAR ? 1 + blink : 0; break; }                // what the hands show changes in the middle of the green
        if (t < p.green + p.yellow) { shows += 3; break; }
        if (t < p.green + p.yellow + p.allred) { shows += 4; break; }
        t -= p.green + p.yellow + p.allred;
        shows += 8;
      }
      if (shows === all.shows) continue;
      all.shows = shows;
      for (const g of all.groups) {
        const s = this.state(g.id), G = g.glow;
        // walk for the first part of the green, then a flashing hand with a countdown
        const r = g.ped ? (s.light !== "green" ? 1 : s.left > CLEAR ? 0 : blink) : s.light === "red" ? 1 : 0, y = g.ped ? (s.light === "green" && s.left > CLEAR ? 1 : 0) : s.light === "yellow" ? 1 : 0;
        const e = g.ped ? (s.light === "green" && s.left <= CLEAR ? 1 : 0) : s.light === "green" ? 1 : 0;
        if (G[0] !== r || G[1] !== y || G[2] !== e) { G[0] = r; G[1] = y; G[2] = e; changed = true; }
      }
    }
    if (changed) this.props.touch();
  }
}
