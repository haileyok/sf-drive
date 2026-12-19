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

/** Runs every traffic light in the city from fixed plans, so that any car or person can ask for a colour at any time. */
export class Signals {
  private groups = new Map<string, { plan: Plan; phases: number[]; glow: Float32Array; ped: boolean }>();
  private last = "";
  /** Wall-clock seconds of the plans; runs on while the day is paused. */
  time = 0;
  ready = false;
  count = 0;

  constructor(private readonly props: Props) {}

  async init(): Promise<void> {
    const r = await fetch("data/signals.json");
    if (!r.ok || !r.headers.get("content-type")?.includes("json")) return;
    const d = (await r.json()) as { intersections?: Plan[]; plans?: Plan[]; heads: Head[] };
    for (const p of d.intersections ?? d.plans ?? [])
      p.phases.forEach((ph, i) => {
        for (const a of ph.approaches) {
          const g = this.groups.get(String(a));
          if (g) g.phases.push(i);
          else this.groups.set(String(a), { plan: p, phases: [i], glow: new Float32Array(3), ped: false });
        }
      });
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
    const tick = String(Math.floor(this.time * 4));
    if (tick === this.last) return;
    this.last = tick;
    const blink = Math.floor(this.time * 2) % 2;
    let changed = false;
    for (const [id, g] of this.groups) {
      const s = this.state(id);
      let a: [number, number, number];
      if (g.ped) {
        // walk for the first part of the green, then a flashing hand with a countdown
        const clear = 11;
        a = s.light !== "green" ? [1, 0, 0] : s.left > clear ? [0, 1, 0] : [blink, 0, 1];
      } else a = [s.light === "red" ? 1 : 0, s.light === "yellow" ? 1 : 0, s.light === "green" ? 1 : 0];
      for (let i = 0; i < 3; i++) if (g.glow[i] !== a[i]) { g.glow[i] = a[i]; changed = true; }
    }
    if (changed) this.props.touch();
  }
}
