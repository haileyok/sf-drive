import type { Bank } from "./bank";
import { clamp, db, ease, Knob, type Desk } from "./desk";
import { Is } from "./map";

/** One kind of walls: a convolution that only runs while something of it is heard. */
class Walls {
  private readonly from: GainNode; private readonly fold: ConvolverNode; private readonly knob: Knob;
  private on = false; private quiet = 0;
  constructor(private readonly desk: Desk, bank: Bank, name: string) {
    const c = desk.ctx, s = bank.get(name), out = c.createGain();
    this.from = c.createGain(); this.fold = c.createConvolver(); this.fold.normalize = false; this.fold.buffer = s.buffer; this.from.gain.value = s.gain;
    this.from.connect(this.fold).connect(out).connect(desk.returns); this.knob = new Knob(out.gain, 0, 0.6);
  }
  set(v: number, dt: number): void {
    this.knob.to(v < 0.004 ? 0 : v, this.desk.ctx.currentTime);
    this.quiet = v < 0.004 ? this.quiet + dt : 0;
    if (!this.on && this.quiet === 0) { this.on = true; this.desk.room.connect(this.from); } else if (this.on && this.quiet > 4) { this.on = false; this.desk.room.disconnect(this.from); }
  }
}

/** What comes back from the walls: between towers long and with an echo that runs to and fro, between houses short, in a park hardly anything. */
export class Room {
  private readonly towers: Walls; private readonly street: Walls; private readonly open: Walls;
  constructor(desk: Desk, bank: Bank) {
    this.towers = new Walls(desk, bank, "ir_towers"); this.street = new Walls(desk, bank, "ir_street"); this.open = new Walls(desk, bank, "ir_open");
    // how much of each bus the walls get: what is near drowns its echo, what is far comes by way of them
    for (const [bus, gain] of [[desk.coupe, db(-9)], [desk.feet, db(-11)], [desk.others, db(-6)], [desk.cars, db(-5)], [desk.town, db(-7)]] as const) { const g = desk.ctx.createGain(); g.gain.value = gain; bus.connect(g).connect(desk.room); }
  }
  tick(dt: number, here: Float32Array, up: number): void {
    const low = 1 - ease(up, 10, 60), close = ease(here[Is.close], 0.12, 0.62) * low, tall = ease(here[Is.towers], 0.22, 0.7);
    this.towers.set(close * tall * db(-1), dt); this.street.set(close * (1 - tall) * db(-3), dt); this.open.set(clamp(1 - close, 0, 1) * low * db(-13), dt);
  }
}
